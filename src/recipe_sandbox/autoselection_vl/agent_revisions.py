FIELDS = {
    "report_round": {"type": "integer", "minimum": 1},
    "item": {"type": "integer", "minimum": 1},
    "explanation": {"type": "string"},
    "evaluation": {"type": "integer", "minimum": 1},
    "reason": {"type": "string"},
}
REVISION_TOOL = {
    "type": "function",
    "function": {
        "name": "revise_explanations",
        "description": "Revise explanations using completed evaluations in this run.",
        "parameters": {
            "type": "object",
            "additionalProperties": False,
            "required": ["changes"],
            "properties": {
                "changes": {
                    "type": "array",
                    "minItems": 1,
                    "items": {
                        "type": "object",
                        "properties": FIELDS,
                        "required": list(FIELDS),
                        "additionalProperties": False,
                    },
                }
            },
        },
    },
}


def editable_items(reports):
    """Index the editable observations by round and position."""
    result = {}
    for report in reports:
        items = report.get("report", {}).get("observations")
        if isinstance(items, list):
            for index, item in enumerate(items, 1):
                if isinstance(item, dict) and "explanation" in item:
                    result[report["round"], index] = item
    return result


def apply_changes(changes, reports, evaluations):
    """Validate all evidence before updating the displayed explanations."""
    if not isinstance(changes, list) or not changes:
        raise ValueError("changes must be a nonempty array")
    items = editable_items(reports)
    seen = set()
    for change in changes:
        if not isinstance(change, dict) or change.keys() != FIELDS.keys():
            raise ValueError("Unexpected revision fields")
        if any((type(change[k]) is not int for k in ("report_round", "item", "evaluation"))):
            raise ValueError("Expected integer evidence and report references")
        target = (change["report_round"], change["item"])
        if target in seen or target not in items or change["evaluation"] not in evaluations:
            raise ValueError(
                "Invalid or duplicate report item, or unknown completed Main evaluation"
            )
        if any(
            (
                not isinstance(change[k], str) or not change[k].strip()
                for k in ("explanation", "reason")
            )
        ):
            raise ValueError("Explain the revision and its evidence")
        seen.add(target)
    for change in changes:
        item = items[change["report_round"], change["item"]]
        item["explanation"] = change["explanation"]
        item["evidence"] = {"evaluation": change["evaluation"], "reason": change["reason"]}
