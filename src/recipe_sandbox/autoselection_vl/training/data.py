import json
from pathlib import Path

from ..data.answer import answer
from .config import TRAINING_STAGES


def training_record(record, stage, *, text_only=False):
    """Convert one record into the selected training format."""
    if stage not in TRAINING_STAGES:
        raise ValueError("Unsupported training stage")
    sid = record["id"]
    turns = record["messages"]
    if (
        not sid
        or not turns
        or any(
            m.get("role") not in {"system", "user", "assistant"}
            or not isinstance(m.get("content"), str)
            or not m["content"].strip()
            for m in turns
        )
    ):
        raise ValueError(f"Invalid conversation: {sid}")
    if not any(m["role"] == "user" for m in turns):
        raise ValueError(f"Missing prompt: {sid}")
    images = record.get("images", [])
    if not isinstance(images, list) or sum(m["content"].count("<image>") for m in turns) != len(
        images
    ):
        raise ValueError(f"Mismatched image placeholders: {sid}")
    result = dict(id=sid, messages=turns, images=images)
    if stage == "sft":
        if turns[-1]["role"] != "assistant" or not answer(record):
            raise ValueError(f"Missing supervision: {sid}")
    else:
        if (
            turns[-1]["role"] != "user"
            or not isinstance(record.get("solution"), str)
            or not record["solution"].strip()
        ):
            raise ValueError(f"Expected GRPO prompt and solution: {sid}")
        result["solution"] = record["solution"]
        if "verifier_type" in record:
            result["verifier_type"] = record["verifier_type"]
        if "choice_options" in record:
            result["choice_options"] = json.dumps(record["choice_options"], ensure_ascii=False)
    return result


def training_jsonl(records, stage, **opts):
    return "".join(
        json.dumps(training_record(row, stage, **opts), ensure_ascii=False) + "\n"
        for row in records
    )


def read_training_jsonl(path, stage, **opts):
    with Path(path).open(encoding="utf8") as f:
        return training_jsonl((json.loads(line) for line in f if line.strip()), stage, **opts)
