from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def summarize_observations(directory, recipe_id):
    """Combine per-rank losses using token counts."""
    totals = defaultdict(lambda: [0.0, 0])
    for path in sorted(Path(directory).glob("rank-*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            value = totals[row["sample_id"], row["epochs"]]
            value[0] += row["loss_sum"]
            value[1] += row["tokens"]
    history = defaultdict(list)
    for (sample_id, epoch), (total, tokens) in sorted(totals.items()):
        if tokens:
            history[sample_id].append(dict(recipe_id=recipe_id, epochs=epoch, loss=total / tokens))
    return dict(history)


def sample_feedback(sample, snapshot):
    return snapshot.get(sample.sample_id)


class TrainingFeedback:
    def __init__(self, stage):
        self.metric = "loss" if stage == "sft" else "reward"
        self.observations = {}

    def add(self, name, observations):
        if name in self.observations or not observations:
            raise ValueError("Expected fresh observations")
        values = {sid: history[-1][self.metric] for sid, history in observations.items()}
        if not all(np.isfinite(v) for v in values.values()):
            raise ValueError("Invalid feedback")
        self.observations[name] = values

    def snapshot(self, parent):
        """Copy the selected parent observations for a single proposal round."""
        return dict(self.observations[parent]) if parent else {}

    def prompt_summary(self, parent):
        values = list(self.snapshot(parent).values())
        return dict(
            metric=self.metric,
            observed=len(values),
            mean=float(np.mean(values)) if values else None,
        )
