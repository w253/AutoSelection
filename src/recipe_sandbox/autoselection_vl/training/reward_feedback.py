import json
import math
import os
from collections import defaultdict
from pathlib import Path


def record_rewards(sample_ids, rewards):
    directory = os.environ.get("AUTOSELECTION_VL_REWARD_FEEDBACK_DIR")
    if not directory:
        return
    if not isinstance(sample_ids, (list, tuple)) or len(sample_ids) != len(rewards):
        raise ValueError("GRPO reward feedback requires one dataset channel ID per completion")
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    rows = []
    for sample_id, reward in zip(sample_ids, rewards):
        if not isinstance(sample_id, str) or not sample_id:
            raise ValueError("Missing dataset sample ID in GRPO reward")
        rows.append(json.dumps([sample_id, reward], ensure_ascii=False, allow_nan=False))
    rank = os.environ.get("RANK", "0")
    with (path / f"rank-{rank}.jsonl").open("a", encoding="utf-8") as stream:
        stream.write("\n".join(rows) + "\n")


def summarize_rewards(directory, recipe_id, selected_ids, ranks):
    """Average observed rewards per selected sample."""
    observed = defaultdict(lambda: [0.0, 0])
    for rank in range(ranks):
        with (directory / f"rank-{rank}.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                sample_id, reward = json.loads(line)
                if sample_id not in selected_ids or not math.isfinite(reward):
                    raise ValueError(f"Unexpected GRPO observation: {sample_id!r}, {reward!r}")
                total = observed[sample_id]
                total[0] += reward
                total[1] += 1
    if not observed:
        raise ValueError("No GRPO rewards recorded for this candidate")
    return {
        sid: [dict(recipe_id=recipe_id, reward=total / count, completions=count)]
        for sid, (total, count) in observed.items()
    }
