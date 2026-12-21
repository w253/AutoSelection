from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
from recipe_sandbox.scoring.sparse_features import SparseFeatureCache, compute_mona_score_arrays

from .metric_inputs import MetricConversation, training_metric_conversation
from .sae_artifacts import load_sae_artifact_contract
from .vlm_runtime import LanguageMetricRuntime, SaeFeatureRuntime, SequenceTooLongError

logger = logging.getLogger(__name__)


def metric_phase(phase):
    logger.info("Metrics phase: %s", phase)


def progress_records(records, phase, device):
    logger.info("%s: %d samples on %s", phase, len(records), device)
    return records


def compute_shard(
    records,
    main,
    config,
    training,
    *,
    sae_factory=SaeFeatureRuntime,
    language_factory=LanguageMetricRuntime,
):
    """Encode a partition of the pool and its assigned task prototypes."""
    artifact = load_sae_artifact_contract(config["sae_path"])
    d_sae = (
        artifact.configuration.get("num_latents")
        or artifact.configuration["d_in"] * artifact.configuration["expansion_factor"]
    )
    sparse, rejected, targets = ({}, {}, {})
    logger.info("Metrics: loading VLM and SAE on %s", config["device"])

    sae_options = {"max_length": config["sae_max_length"]} if "sae_max_length" in config else {}
    runtime = sae_factory(
        model_path=config["base_model"],
        artifact=artifact,
        device=config["device"],
        dtype=training["torch_dtype"],
        token_batch_size=config["sae_token_batch_size"],
        sample_top_k=config["sample_top_k"],
        **sae_options,
    )
    try:
        for record in progress_records(records.values(), "SAE training pool", config["device"]):
            sample_id = record["id"]
            try:
                feature = runtime.encode(training_metric_conversation(record))
                sparse[sample_id] = {
                    "indices": list(feature.indices),
                    "values": list(feature.values),
                }
            except SequenceTooLongError as error:
                rejected[sample_id] = {"phase": "sae", "length": error.length, "limit": error.limit}
        logger.info(
            "Metrics: SAE pool complete; retained=%d rejected=%d", len(sparse), len(rejected)
        )

        for benchmark in main:
            if not benchmark.prototype:
                raise ValueError(f"Missing prototypes for {benchmark.name}")
            target = np.zeros(d_sae, dtype=np.float32)
            for record in progress_records(
                benchmark.prototype, f"MONA prototype {benchmark.name}", config["device"]
            ):
                prompt = (
                    "\n".join(("<image>" for _ in record["images"])) + "\n\n" + record["text_input"]
                )
                conversation = MetricConversation(
                    record["id"],
                    ({"role": "user", "content": prompt},),
                    tuple(record["images"]),
                    (),
                )
                feature = runtime.encode(conversation)
                np.add.at(target, list(feature.indices), feature.values)
            targets[benchmark.name] = target / len(benchmark.prototype)
    finally:
        logger.info("Metrics: releasing SAE runtime")
        runtime.close()
    logger.info("Metrics: loading language metric model on %s", config["device"])

    runtime = language_factory(
        model_path=training["model_path"],
        stage_config=training,
        device=config["device"],
        varentropy_token_chunk_size=config["varentropy_token_chunk_size"],
    )
    rows = []
    language_records = [record for sample_id, record in records.items() if sample_id in sparse]

    try:
        for record in progress_records(language_records, "IFD/Varentropy", config["device"]):
            sample_id = record["id"]
            try:
                result = runtime.compute(training_metric_conversation(record))
            except SequenceTooLongError as error:
                rejected[sample_id] = {
                    "phase": "language",
                    "length": error.length,
                    "limit": error.limit,
                }
                continue
            if result.answer_only_nll.mean <= 0:
                raise ValueError(f"Nonpositive answer NLL: {sample_id}")
            rows.append(
                {
                    "id": sample_id,
                    "extra": {
                        "sae_topk": sparse[sample_id],
                        "ifd": {"score": result.conditional_nll.mean / result.answer_only_nll.mean},
                        "varentropy": {"score": result.varentropy.mean},
                    },
                }
            )
    finally:
        logger.info(
            "Metrics: releasing language runtime; valid_rows=%d rejected_total=%d",
            len(rows),
            len(rejected),
        )
        runtime.close()

    return dict(
        rows=rows,
        rejected=rejected,
        targets={name: target.tolist() for name, target in targets.items()},
    )


def prepare_metrics(pool, main, config, training, directory):
    """Attach fresh scores to eligible samples while preserving order."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    artifact = load_sae_artifact_contract(config["sae_path"])
    d_sae = (
        artifact.configuration.get("num_latents")
        or artifact.configuration["d_in"] * artifact.configuration["expansion_factor"]
    )
    if len(config["devices"]) > 1:
        from .parallel_metrics import compute_parallel

        result = compute_parallel(pool.records, main, config, training)
    else:
        result = compute_shard(pool.records, main, config, training)
    (directory / "rejected.json").write_text(json.dumps(result["rejected"]), encoding="utf8")
    rows = result["rows"]
    pool.retain(row["id"] for row in rows)
    if not rows or [r["id"] for r in rows] != list(pool.records):
        raise ValueError("Empty or misaligned feature rows")
    for sample, row in zip(pool.samples, rows, strict=True):
        sample.metadata.extra.update(row["extra"])
    targets = {k: np.asarray(v, dtype=np.float32) for k, v in result["targets"].items()}
    if targets:
        scores = compute_mona_score_arrays(pool.samples, targets)
        for i, sample in enumerate(pool.samples):
            sample.metadata.extra["mona_scores"] = {k: float(v[i]) for k, v in scores.items()}
    return SparseFeatureCache.from_samples(pool.samples, d_sae=d_sae)
