import numpy as np


def midrank(values):
    """Compute empirical CDF midpoints while preserving the input order."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("reference scores must be a finite one-dimensional array")
    if not len(values):
        return values.copy()
    ordered = np.sort(values)
    return (
        np.searchsorted(ordered, values, side="left")
        + np.searchsorted(ordered, values, side="right")
    ) / (2 * len(values))
