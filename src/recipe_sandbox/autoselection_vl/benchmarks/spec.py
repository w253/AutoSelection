import re
from dataclasses import dataclass
from importlib import import_module

from ..config import fields, repository_path
from ..data.records import rows


def resolve_callable(reference):
    if callable(reference):
        return reference
    module, name = reference.split(":", 1)
    fn = getattr(import_module(module), name)
    if not callable(fn):
        raise TypeError(reference)
    return fn


@dataclass(frozen=True)
class Benchmark:
    name: str
    role: str
    spec: dict
    data: tuple
    prototype: tuple


def load_benchmarks(config, role=None):
    """Load disjoint evaluation and prototype partitions."""
    groups = {"main": [], "ood": []}
    names = set()
    seen = set()
    paths = set()
    for group in groups:
        if role and role != group:
            continue
        for spec in config.get(group, []):
            fields(spec, "name eval scorer message_builder")
            if spec.keys() - {"name", "eval", "scorer", "message_builder", "prototype", "params"}:
                raise ValueError("Unknown benchmark fields")
            name = spec["name"]
            if not re.fullmatch(r"[A-Za-z0-9_-]+", name) or name.casefold() in names:
                raise ValueError("Invalid or repeated task name")
            names.add(name.casefold())
            if group == "ood" and spec.get("prototype"):
                raise ValueError("OOD cannot have prototypes")
            for entry in ("scorer", "message_builder"):
                resolve_callable(spec[entry])
            parts = {}
            for key in ("eval", "prototype"):
                parts[key] = ()
                if not spec.get(key):
                    continue
                path = repository_path(spec[key])
                if path in paths:
                    raise ValueError("Overlapping partitions")
                paths.add(path)
                records = tuple(rows(path))
                if not records:
                    raise ValueError(f"Empty partition: {path}")
                for row in records:
                    if row["id"] in seen:
                        raise ValueError("Repeated benchmark ID: " + row["id"])
                    seen.add(row["id"])
                parts[key] = records
            groups[group].append(
                Benchmark(name, group, {"params": {}, **spec}, parts["eval"], parts["prototype"])
            )
    if not groups[role or "main"]:
        raise ValueError("Missing evaluation tasks")
    return groups["main"], groups["ood"]
