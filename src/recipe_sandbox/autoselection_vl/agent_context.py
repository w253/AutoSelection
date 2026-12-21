import json
from pathlib import Path

import numpy as np


def prompts():
    return json.loads(Path(__file__).with_name("agent_prompts.json").read_text(encoding="utf8"))


def describe(recipe):
    return [{"operator": s.resolved_operator_name, "params": dict(s.params)} for s in recipe.steps]


def distribution(values):
    valid = [v for v in values if v is not None]
    result = {"missing": len(values) - len(valid), "count": len(valid)}
    if valid:
        result.update(
            minimum=float(min(valid)),
            maximum=float(max(valid)),
            mean=float(np.mean(valid)),
            median=float(np.median(valid)),
            std=float(np.std(valid)),
        )
    return result


def tool(name, description, **properties):
    params = dict(
        type="object", properties=properties, required=list(properties), additionalProperties=False
    )
    return {
        "type": "function",
        "function": dict(name=name, description=description, parameters=params),
    }
