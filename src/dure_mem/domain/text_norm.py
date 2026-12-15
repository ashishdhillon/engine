"""Text rules that fix the bytes the engine hashes: NFC text, RFC 8785 canonical JSON and diff_hash.

NFC follows the Unicode data of the running Python. Two runtimes give the same bytes for text whose code points
both of them have assigned; a code point that only the newer one knows can come out differently.

SurrogateError is the only error here that text from a caller can cause. Every other error means that the calling
code or stored data is wrong, and it must not be reported as the caller's mistake.

Standard library only.
"""

from __future__ import annotations

import hmac
import json
import math
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from typing import cast

type JsonValue = None | bool | int | float | str | Sequence[JsonValue] | Mapping[str, JsonValue]

_DIFF_HASH_PREFIX = "hmac-sha256:"
_SHA256_BYTES = 32


class SurrogateError(ValueError):
    """The text holds an unpaired surrogate. It has no UTF-8 form, so it cannot be hashed or stored."""


def _encodable(text: str) -> str:
    try:
        _ = text.encode()
    except UnicodeEncodeError as e:
        index = e.start
    else:
        return text
    # Raised after the handler has ended: the library error keeps the whole text on itself, and an error raised
    # inside the handler would carry it along as its context even with `from None`.
    raise SurrogateError(f"unpaired surrogate at index {index}")


def nfc(text: str) -> str:
    """The NFC form of text, so a composed and a decomposed spelling of the same Hangul compare equal."""
    return unicodedata.normalize("NFC", _encodable(text))


def jcs(value: JsonValue) -> bytes:
    """The canonical JSON form of value (RFC 8785), in UTF-8.

    Two implementations that follow the RFC give the same bytes, which is what makes the result safe to hash.
    """
    return _canonical(value, _encodable).encode()


def _canonical(value: object, clean: Callable[[str], str]) -> str:
    """value as canonical JSON text. clean is applied to every string and object name before it is written.

    The parameter is object on purpose: a payload assembled from rows or parsed JSON can hold anything, and
    these cases are the only place that refuses what is not JSON.
    """
    match value:
        case None:
            return "null"
        case bool():
            return "true" if value else "false"
        case int() | float():
            return _number(value)
        case str():
            return json.dumps(clean(value), ensure_ascii=False)
        case Mapping():
            pairs = cast("Mapping[object, object]", value)
            members: dict[str, str] = {}
            for name, item in pairs.items():
                # json.dumps would turn 1 into "1"; a hashed payload must not change shape without notice.
                if not isinstance(name, str):
                    raise TypeError(f"an object name must be a string, got {type(name).__name__}")
                members[clean(name)] = _canonical(item, clean)
            if len(members) != len(pairs):
                raise ValueError("two object names are equal after normalization")
            # The RFC orders names by UTF-16 code unit, which differs from code-point order above U+FFFF.
            ordered = sorted(members, key=lambda name: name.encode("utf-16-be"))
            return "{" + ",".join(f"{json.dumps(name, ensure_ascii=False)}:{members[name]}" for name in ordered) + "}"
        case bytes() | bytearray() | memoryview():
            # These are sequences of ints, so without this case a digest would be written as an array of numbers.
            raise TypeError("bytes are not a JSON value")
        case Sequence():
            items: Sequence[object] = value
            return "[" + ",".join(_canonical(item, clean) for item in items) + "]"
        case _:
            raise TypeError(f"not a JSON value: {type(value).__name__}")


def _number(value: float) -> str:
    """A number as ECMAScript prints it, which is what the RFC requires. Every JSON number is a double there."""
    try:
        number = float(value)
    except OverflowError:
        raise ValueError("the integer is too large for an IEEE 754 double") from None
    if not math.isfinite(number):
        raise ValueError("NaN and Infinity are not JSON numbers")
    if number != value:
        # Another implementation reads the number as a double and would hash a different value.
        raise ValueError("the integer is not exactly representable as an IEEE 754 double")
    if number == 0:
        return "0"  # also for minus zero
    # repr gives the shortest digits that read back as the same double, the digits ECMAScript uses too.
    mantissa, _, exponent = repr(abs(number)).partition("e")
    whole, _, fraction = mantissa.partition(".")
    padded = whole + fraction
    digits = padded.lstrip("0")
    # The value is 0.<digits> * 10**point.
    point = len(whole) + int(exponent or "0") - (len(padded) - len(digits))
    digits = digits.rstrip("0")
    count = len(digits)
    if count <= point <= 21:
        body = digits + "0" * (point - count)
    elif 0 < point <= 21:
        body = f"{digits[:point]}.{digits[point:]}"
    elif -6 < point <= 0:
        body = "0." + "0" * -point + digits
    else:
        first, rest = digits[0], digits[1:]
        body = f"{first}{'.' + rest if rest else ''}e{'+' if point > 0 else '-'}{abs(point - 1)}"
    return body if number > 0 else "-" + body


def diff_hmac(key: bytes, payload: JsonValue) -> bytes:
    """The 32 bytes stored with a change set: HMAC-SHA256 over the canonical JSON of payload, with every string in NFC.

    The caller builds the payload and orders its arrays; this function fixes only what is the same for any payload.
    """
    if not key:
        # An empty key still gives a digest, but anyone can compute it, so it is no longer a keyed hash.
        raise ValueError("the diff HMAC key is empty")
    return hmac.new(key, _canonical(payload, nfc).encode(), "sha256").digest()


def diff_hash_text(digest: bytes) -> str:
    """The diff_hash a tool shows: the digest in lowercase hex behind its algorithm prefix."""
    if len(digest) != _SHA256_BYTES:
        # The column that stores it does not fix its length, and the text of an empty digest is the bare prefix.
        raise ValueError(f"a SHA-256 digest is {_SHA256_BYTES} bytes, got {len(digest)}")
    return _DIFF_HASH_PREFIX + digest.hex()


def diff_hash_matches(digest: bytes, presented: str) -> bool:
    """Whether the diff_hash a caller sent back names this digest.

    The comparison takes the same time wherever the two differ, so a wrong guess does not show how close it was.
    A digest of the wrong length raises: it is damaged stored data, not a caller's mistake.
    """
    # compare_digest refuses non-ASCII str, and a value that cannot be encoded cannot match either.
    return hmac.compare_digest(diff_hash_text(digest).encode(), presented.encode(errors="replace"))
