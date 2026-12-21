from pathlib import Path

import yaml

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]


def repository_path(value):
    return (REPOSITORY_ROOT / Path(value)).resolve()


def load_yaml(path):
    with repository_path(path).open(encoding="utf-8") as stream:
        value = yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise ValueError("Expected a YAML mapping")
    return value


def require(config, key, source):
    if config.get(key) in (None, "", [], {}):
        raise ValueError(f"Missing {source}.{key}")
    return config[key]


def checked(mapping, template, label="config"):
    """Reject unrecognized options before loading any backend."""
    if not isinstance(mapping, dict):
        raise ValueError(f"Expected a mapping at {label}")
    extra = mapping.keys() - template.keys()
    if extra:
        raise ValueError(f"Unknown fields in {label}: {sorted(extra)}")
    result = {}
    for k, item in template.items():
        val = mapping.get(k, {} if isinstance(item, dict) else item)
        result[k] = checked(val, item, label + "." + k) if isinstance(item, dict) else val
    return result


def template(name):
    if name not in {"sft", "grpo", "sae", "run"}:
        raise ValueError("Unsupported configuration")
    return load_yaml(Path(__file__).parent / "configs" / (name + ".yaml"))


def fields(data, keys):
    missing = []
    for key in keys.split():
        item = data
        for part in key.split("."):
            item = item.get(part) if isinstance(item, dict) else None
        if item in (None, "", [], {}):
            missing.append(key)
    if missing:
        raise ValueError("Missing fields: " + ", ".join(missing))


def positive(data, keys):
    for k in keys.split():
        v = data.get(k)
        if type(v) is not int or v <= 0:
            raise ValueError(f"{k} must be a positive integer")


def check_runtime(runtime):
    fields(runtime, "devices device_type")
    devices = runtime["devices"]
    if (
        runtime["device_type"] not in ("npu", "cuda", "cpu")
        or not isinstance(devices, list)
        or any(type(d) is not int or d < 0 for d in devices)
        or len(set(devices)) != len(devices)
    ):
        raise ValueError("Expected an explicit device type and distinct device indices")


def selection(data, flag, limit):
    """Require an explicit choice between all records and a positive limit."""
    all_rows = data.get(flag)
    n = data.get(limit)
    if all_rows is True and n is None:
        return
    if (all_rows is False or all_rows is None) and type(n) is int and n > 0:
        return
    raise ValueError(f"Specify a positive {limit} or set {flag} to true")


def new_output(path):
    out = repository_path(path)
    out.mkdir(parents=True, exist_ok=False)
    return out
