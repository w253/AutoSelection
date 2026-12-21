from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from types import SimpleNamespace


def shard_jobs(records, main, config, training, devices):
    devices = devices[: len(records)]
    if not devices:
        raise ValueError("Missing devices")
    items = list(records.items())
    return [
        dict(
            records=dict(items[index :: len(devices)]),
            main=[dict(name=b.name, prototype=b.prototype) for b in main[index :: len(devices)]],
            config={**config, "device": device},
            training=training,
        )
        for index, device in enumerate(devices)
    ]


def merge_results(records, main, results):
    """Reject overlapping shards and restore the original sample order."""
    rows, rejected, targets = ({}, {}, {})
    for result in results:
        for row in result["rows"]:
            if row["id"] in rows:
                raise ValueError("Repeated ID")
            rows[row["id"]] = row
        if rejected.keys() & result["rejected"].keys():
            raise ValueError("Repeated rejection")
        rejected.update(result["rejected"])
        if targets.keys() & result["targets"].keys():
            raise ValueError("Repeated prototype")
        targets.update(result["targets"])
    if not (not rows.keys() & rejected.keys() and rows.keys() | rejected.keys() == records.keys()):
        raise ValueError("Mismatched records")
    if not (targets.keys() == {b.name for b in main}):
        raise ValueError("Mismatched prototypes")
    return dict(
        rows=[rows[key] for key in records if key in rows], rejected=rejected, targets=targets
    )


def worker(job):
    from .cache_adapter import compute_shard

    job["main"] = [SimpleNamespace(**x) for x in job["main"]]
    return compute_shard(**job)


def compute_parallel(records, main, config, training):
    """Run one independent feature job per active device."""
    jobs = shard_jobs(records, main, config, training, config["devices"])
    with ProcessPoolExecutor(max_workers=len(jobs), mp_context=get_context("spawn")) as executor:
        return merge_results(records, main, executor.map(worker, jobs))
