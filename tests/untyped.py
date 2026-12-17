"""Decoded JSON and constructors that tests handle loosely on purpose."""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

from dure_mem.domain.models import CallerPrincipal

type JsonObject = dict[str, object]


def json_object(value: object) -> JsonObject:
    """value, which a test expects to be a decoded JSON object."""
    assert isinstance(value, dict)
    return cast(JsonObject, value)


def json_list(value: object) -> list[object]:
    """value, which a test expects to be a decoded JSON array."""
    assert isinstance(value, list)
    return cast(list[object], value)


# CallerPrincipal called the way untyped input reaches it, so a test can pass a value of the wrong type.
untyped_caller = cast(Callable[..., CallerPrincipal], CallerPrincipal)
