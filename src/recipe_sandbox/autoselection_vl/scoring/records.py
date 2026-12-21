import math
from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class MeanStatistic:
    total: float
    count: int

    def __post_init__(self) -> None:
        if (
            isinstance(self.total, bool)
            or not isinstance(self.total, (int, float))
            or (not math.isfinite(float(self.total)))
            or (self.total < 0)
        ):
            raise ValueError("Expected finite nonnegative token total")
        if isinstance(self.count, bool) or not isinstance(self.count, int) or self.count <= 0:
            raise ValueError("Expected positive token count")

    @property
    def mean(self) -> float:
        return float(self.total) / self.count


@dataclass(frozen=True)
class SparseFeatureRow:
    sample_id: str
    indices: Tuple[int, ...]
    values: Tuple[float, ...]
