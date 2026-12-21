import math
from numbers import Real


def user_rewards(callback, completions, sample_ids, **columns):
    """Validate one user-supplied reward per completion in input order."""
    ids = tuple(sample_ids)
    if len(ids) != len(completions) or not all(isinstance(s, str) and s for s in ids):
        raise ValueError("Expected a sample ID for every completion")
    values = list(callback(completions=completions, sample_ids=ids, **columns))
    if len(values) != len(ids) or not all(
        isinstance(x, Real) and not isinstance(x, bool) and math.isfinite(x) for x in values
    ):
        raise ValueError("Expected one finite numeric reward per completion")
    return [float(x) for x in values]
