"""The rule for an embedding vector that can be stored and compared: the adapter applies it to the provider's answer,
and the store to what it is asked to write or search with, so the two cannot drift apart."""

import struct
from collections.abc import Sequence
from typing import cast

# The largest finite float32. pgvector stores each value as a float32, so a larger value cannot be stored.
FLOAT32_MAX = 3.4028234663852886e38


def vector_problem(value: object, dim: int) -> str | None:
    """Why value cannot be stored as a pgvector vector(dim) and compared by cosine distance, or None when it can.

    It must be a list or tuple of dim numbers (a bool is not one), each within float32's range; abs() <= the maximum is
    False for NaN and the infinities too. It must also not be all zeros once stored as float32: a vector with no length
    has no direction, so its cosine distance to anything is undefined (pgvector answers NaN), and a value too small for
    float32, such as 1e-50, is stored as 0.
    """
    if not isinstance(value, list | tuple):
        return "is not a list of numbers"
    items = cast("Sequence[object]", value)
    if len(items) != dim:
        return f"has {len(items)} values, not {dim}"
    numbers: list[float] = []
    for i, item in enumerate(items):
        if isinstance(item, bool) or not isinstance(item, int | float) or not abs(item) <= FLOAT32_MAX:
            return f"value {i} is not a number float32 can hold"
        numbers.append(float(item))
    if not any(struct.unpack(f"{dim}f", struct.pack(f"{dim}f", *numbers))):
        return "is all zeros once stored as float32, so it has no direction"
    return None
