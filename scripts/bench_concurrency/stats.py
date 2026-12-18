"""Order statistics shared by the report and the runner."""

import math
from collections.abc import Sequence


def percentile(values: Sequence[float], q: float) -> float:
    """The q-th percentile (0..100) with linear interpolation between closest ranks; NaN for no values."""
    if not 0 <= q <= 100:  # noqa: PLR2004 - the bounds of a percentile
        raise ValueError(f"q must be between 0 and 100, got {q}")
    if not values:
        return math.nan
    ordered = sorted(values)
    rank = (len(ordered) - 1) * q / 100
    low = math.floor(rank)
    high = math.ceil(rank)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def median(values: Sequence[float]) -> float:
    """The median of the values that are not NaN; NaN when none is."""
    return percentile([v for v in values if not math.isnan(v)], 50)
