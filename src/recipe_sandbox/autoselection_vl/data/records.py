import json
from pathlib import Path

from ..config import repository_path, selection


def rows(path):
    """Read JSON arrays or newline-delimited records in source order."""
    with path.open(encoding="utf-8-sig") as stream:
        if path.suffix == ".json":
            items = json.load(stream)
            if not isinstance(items, list):
                raise ValueError(f"Expected an array in {path}")
        else:
            items = (json.loads(line) for line in stream if line.strip())
        for row in items:
            if (
                not isinstance(row, dict)
                or not isinstance(row.get("id"), str)
                or not row["id"].strip()
            ):
                raise ValueError(f"Missing sample ID in {path}")
            images = row.get("images", [])
            if not isinstance(images, list):
                raise ValueError("Expected a list of images")
            row["images"] = [str((path.parent / i).resolve()) for i in images]
            for image in row["images"]:
                if not Path(image).is_file():
                    raise FileNotFoundError(image)
            yield row


def load_records(config):
    selection(config, "all", "limit")
    sources = config.get("sources")
    if not isinstance(sources, list) or not sources:
        raise ValueError("Provide data.sources")
    count = 0
    for location in sources:
        for row in rows(repository_path(location)):
            yield str(location), row
            count += 1
            if count == config.get("limit"):
                return
    if not count or config.get("limit") is not None:
        raise ValueError("Insufficient input records")
