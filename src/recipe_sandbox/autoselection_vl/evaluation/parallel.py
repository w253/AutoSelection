from collections import defaultdict


def device_groups(requested, devices, model):
    """Partition explicit devices into equal tensor-parallel groups."""
    if (
        type(requested) is not int
        or requested <= 0
        or not devices
        or len(devices) % requested
        or len(set(devices)) != len(devices)
    ):
        raise ValueError("Invalid tensor parallel groups")
    for section in [model.get("text_config", model), model.get("vision_config", {})]:
        for name in ("num_attention_heads", "hidden_size", "num_heads"):
            if name in section and section[name] % requested:
                raise ValueError(f"Incompatible parallelism for {name}")
    return [devices[i : i + requested] for i in range(0, len(devices), requested)]


def split_requests(requests, groups):
    shards = [[] for _ in groups]
    counts = defaultdict(int)
    owners = [index for index, group in enumerate(groups) for _ in group]
    for request in requests:
        owner = owners[counts[request["benchmark"]] % len(owners)]
        shards[owner].append(request)
        counts[request["benchmark"]] += 1
    return [(group, shard) for group, shard in zip(groups, shards) if shard]


def merge_predictions(requests, plans, parts):
    merged = {}
    for (_, assigned), rows in zip(plans, parts, strict=True):
        expected = {(r["benchmark"], r["id"]) for r in assigned}
        keys = [(r["benchmark"], r["id"]) for r in rows]
        if not (len(keys) == len(set(keys)) and set(keys) == expected):
            raise ValueError("Invalid shard records")
        if merged.keys() & expected:
            raise ValueError("Duplicate requests")
        merged.update(zip(keys, rows))
    if not (len(merged) == len(requests)):
        raise ValueError("Incomplete predictions")
    return [merged[r["benchmark"], r["id"]] for r in requests]
