from __future__ import annotations

import json
import math
from pathlib import Path

from ..benchmarks.spec import resolve_callable
from .inference import infer


def evaluate(checkpoint, benchmarks, config, runtime, directory, *, inference=infer):
    """Score each request once and return one mean per task."""
    if not benchmarks:
        raise ValueError("Missing benchmarks")
    requests = []
    for benchmark in benchmarks:
        builder = resolve_callable(benchmark.spec["message_builder"])
        params = benchmark.spec["params"]
        for record in benchmark.data:
            requests.append(
                {"benchmark": benchmark.name, "id": record["id"], "input": builder(record, params)}
            )
    predictions = inference(checkpoint, requests, config, runtime, directory)
    keys = [(p["benchmark"], p["id"]) for p in predictions]
    expected = {(r["benchmark"], r["id"]) for r in requests}
    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise ValueError("Missing, duplicate or unexpected prediction ID")
    by_id = {key: row["prediction"] for key, row in zip(keys, predictions)}
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    scores, summaries = ({}, {})
    for benchmark in benchmarks:
        scorer = resolve_callable(benchmark.spec["scorer"])
        rows = []
        for record in benchmark.data:
            prediction = by_id[benchmark.name, record["id"]]
            scored = scorer(prediction, record, benchmark.spec["params"])

            if not isinstance(scored, dict):
                scored = {"score": scored}
            score = scored["score"]
            if type(score) not in (float, int) or not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError("Expected a finite score in [0, 1]")
            rows.append(dict(id=record["id"], prediction=prediction, score=score))
        score = sum((row["score"] for row in rows)) / len(rows)
        scores[benchmark.name] = score

        summaries[benchmark.name] = dict(score=score, count=len(rows), role=benchmark.role)
        (root / f"task-{benchmark.name}.json").write_text(
            json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    (root / "aggregate.json").write_text(
        json.dumps(dict(mean=sum(scores.values()) / len(scores), tasks=len(scores)), indent=2),
        encoding="utf8",
    )
    (root / "summary.json").write_text(
        json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return (scores, str(root / "summary.json"))
