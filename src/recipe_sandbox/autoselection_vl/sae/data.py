from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from PIL import Image


def read_records(source: Path) -> list[dict[str, Any]]:
    with source.open("r", encoding="utf-8") as stream:
        records = json.load(stream)
    if not isinstance(records, list) or any((not isinstance(record, dict) for record in records)):
        raise ValueError("source JSON must be an array of objects")
    return records


def image_path(root: Path, relative: str) -> Path:
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
        raise ValueError("image must be a nonempty relative path")
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("image escapes image_root")
    return path


def messages(record: dict[str, Any], include_answers: bool) -> list[dict[str, str]]:
    turns = record.get("conversations")
    if not isinstance(turns, list) or not turns:
        raise ValueError("missing conversations")
    result = []
    placeholders = 0
    for index, turn in enumerate(turns):
        if not isinstance(turn, dict):
            raise ValueError("conversation entry must be an object")
        role = turn.get("from")
        text = turn.get("value")
        if role != ("human" if index % 2 == 0 else "gpt"):
            raise ValueError("expected alternating human/gpt turns")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("empty conversation text")
        placeholders += text.count("<image>")
        if role == "human" or include_answers:
            result.append({"role": "user" if role == "human" else "assistant", "text": text})
    if placeholders != 1 or "<image>" not in result[0]["text"]:
        raise ValueError("this single-image dataset requires one first-turn <image>")
    if include_answers and (not any((turn["role"] == "assistant" for turn in result))):
        raise ValueError("include_answers requires a GPT answer")
    return result


def prepare_dataset(
    source, root, destination, seed, validation_size, train_sample_size, include_answers
):
    """Keep validation images out of the SAE training partition."""
    records = read_records(source)
    names = set()
    groups = {}
    for index, row in enumerate(records):
        sample_id = row["id"]
        if not isinstance(sample_id, str) or not sample_id.strip() or sample_id in names:
            raise ValueError("Invalid or duplicate SAE sample ID")
        names.add(sample_id)
        messages(row, include_answers)
        path = image_path(root, row["image"])
        if path not in groups:
            with Image.open(path) as image:
                image.verify()
        groups.setdefault(path, []).append(index)
    rng = random.Random(seed)
    paths = list(groups)
    rng.shuffle(paths)
    if validation_size >= len(paths):
        raise ValueError("Insufficient distinct images for a disjoint split")
    validation = [rng.choice(groups[path]) for path in paths[:validation_size]]
    train = [i for path in paths[validation_size:] for i in groups[path]]
    if train_sample_size is not None:
        train = rng.sample(train, train_sample_size)
    destination.mkdir()
    stat = source.stat()
    info = dict(source=str(source), source_size=stat.st_size, source_mtime_ns=stat.st_mtime_ns)
    (destination / "dataset_info.json").write_text(json.dumps(info), encoding="utf8")
    (destination / "split.json").write_text(
        json.dumps(dict(train=train, validation=validation)), encoding="utf8"
    )


def load_dataset(source: Path, directory: Path) -> tuple[list[dict], list[dict]]:
    info = json.loads((directory / "dataset_info.json").read_text(encoding="utf-8"))
    stat = source.stat()
    if (
        str(source) != info["source"]
        or stat.st_size != info["source_size"]
        or stat.st_mtime_ns != info["source_mtime_ns"]
    ):
        raise ValueError("source JSON changed after preparing the split")
    records = read_records(source)
    split = json.loads((directory / "split.json").read_text(encoding="utf-8"))
    return (
        [records[index] for index in split["train"]],
        [records[index] for index in split["validation"]],
    )
