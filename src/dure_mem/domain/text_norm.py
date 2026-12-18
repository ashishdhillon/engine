"""Text rules that fix the bytes the engine hashes: NFC text, the form quotes are compared in, the content,
quote and embed-cache digests, RFC 8785 canonical JSON and diff_hash.

NFC follows the Unicode data of the running Python. The package supports one Python minor, 3.14, so every digest
is taken with Unicode 16.0. Another minor brings other Unicode data: text whose code points both versions have
assigned gives the same bytes, but a code point that only the newer one knows can come out differently. Moving to
another minor therefore changes these rules, and a digest stored before the move may no longer match.

Two errors are about the text itself: SurrogateError, and BlankQuoteError for a quote with nothing in it. The quote
gate finds no blank quote, so a quote that passed it never raises BlankQuoteError. Every other error means that the
calling code or stored data is wrong, and it must not be reported as the caller's mistake.

Standard library only.
"""

from __future__ import annotations

import hmac
import json
import math
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from types import MappingProxyType
from typing import cast

type JsonValue = bool | int | float | str | Sequence[JsonValue] | Mapping[str, JsonValue] | None

_DIFF_HASH_PREFIX = "hmac-sha256:"
_SHA256_BYTES = 32

# The 25 code points of the Unicode White_Space property, written out. str.isspace, str.split() and \s also match
# U+001C to U+001F, and a form that is hashed must not follow what the running Python happens to call a space.
_WHITE_SPACE = (*range(0x09, 0x0E), 0x20, 0x85, 0xA0, 0x1680, *range(0x2000, 0x200B), 0x2028, 0x2029, 0x202F, 0x205F, 0x3000)
_AS_SPACE = MappingProxyType(dict.fromkeys(_WHITE_SPACE, " "))

# Hashed in front of the text, so that the same bytes as a record and as a quote give two digests even where one key
# serves both. Each label ends in a zero byte, so no label is the start of another. diff_hmac hashes no label: it has
# its own key, and canonical JSON never starts with the letter these labels start with.
_CONTENT_LABEL = b"dure.content\x00"
_QUOTE_LABEL = b"dure.quote\x00"
_EMBED_LABEL = b"dure.embed\x00"


class SurrogateError(ValueError):
    """The text holds an unpaired surrogate. It has no UTF-8 form, so it cannot be hashed or stored."""


class BlankQuoteError(ValueError):
    """The quote is empty once its whitespace is folded, so it stands for no passage."""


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


def fold_whitespace(text: str) -> str:
    """text in NFC with each run of whitespace as one space and none at either end.

    A quote that quote_span found in a text is still in that text after both are folded, and it stays there when
    a run of whitespace in the text is replaced by another run. So a change of line breaks or indentation alone
    never makes a quote look lost.
    """
    return " ".join(part for part in nfc(text).translate(_AS_SPACE).split(" ") if part)


def quote_norm(quote: str) -> str:
    """The form in which quotes are compared and hashed: fold_whitespace(quote), and never empty.

    Suppression, the same-quote shortcut and the quote-loss check all use this form, so they cannot disagree.
    Markdown symbols, case and width are kept: removing a symbol would make `1~3` and `13` the same quote.
    """
    folded = fold_whitespace(quote)
    if not folded:
        # Every blank quote would get one digest, so suppressing one of them would suppress them all.
        raise BlankQuoteError("the quote is empty after normalization")
    return folded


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
            return _canonical_object(cast("Mapping[object, object]", value), clean)
        case bytes() | bytearray() | memoryview():
            # These are sequences of ints, so without this case a digest would be written as an array of numbers.
            raise TypeError("bytes are not a JSON value")
        case Sequence():
            items: Sequence[object] = value
            return "[" + ",".join(_canonical(item, clean) for item in items) + "]"
        case _:
            raise TypeError(f"not a JSON value: {type(value).__name__}")


def _canonical_object(pairs: Mapping[object, object], clean: Callable[[str], str]) -> str:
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


# ECMAScript writes a number without an exponent while its decimal point position is in this range, that is
# for magnitudes from 1e-6 up to but not including 1e21 (Number::toString).
_MAX_PLAIN_POINT = 21
_MIN_PLAIN_POINT = -6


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
    if count <= point <= _MAX_PLAIN_POINT:
        body = digits + "0" * (point - count)
    elif 0 < point <= _MAX_PLAIN_POINT:
        body = f"{digits[:point]}.{digits[point:]}"
    elif _MIN_PLAIN_POINT < point <= 0:
        body = "0." + "0" * -point + digits
    else:
        first, rest = digits[0], digits[1:]
        body = f"{first}{'.' + rest if rest else ''}e{'+' if point > 0 else '-'}{abs(point - 1)}"
    return body if number > 0 else "-" + body


def _keyed_hash(key: bytes, data: bytes) -> bytes:
    if not key:
        # An empty key still gives a digest, but anyone can compute it, so it is no longer a keyed hash.
        raise ValueError("the HMAC key is empty")
    return hmac.new(key, data, "sha256").digest()


def content_hmac(key: bytes, text: str) -> bytes:
    """The 32 bytes that stand for a record's text in the log: HMAC-SHA256 over the content label and the text's NFC
    form in UTF-8.

    A composed and a decomposed copy of one document get the same digest, so the second is a duplicate of the
    first and a tombstone for one stops the other. Whitespace is not folded: a reformatted document is new text.
    """
    return _keyed_hash(key, _CONTENT_LABEL + nfc(text).encode())


def quote_norm_hmac(key: bytes, quote: str) -> bytes:
    """The 32 bytes a quote is suppressed by: HMAC-SHA256 over the quote label and quote_norm(quote) in UTF-8."""
    return _keyed_hash(key, _QUOTE_LABEL + quote_norm(quote).encode())


def embed_text_hmac(key: bytes, text: str) -> bytes:
    """The 32 bytes embed_cache finds a vector by, so the cache never holds the text: HMAC-SHA256 over the embed label
    and the text's NFC form in UTF-8.

    The text is the one the embedder sends as an input, inside its JSON request body. Whitespace is not folded, since
    the model sees it too.
    """
    return _keyed_hash(key, _EMBED_LABEL + nfc(text).encode())


def diff_hmac(key: bytes, payload: JsonValue) -> bytes:
    """The 32 bytes stored with a change set: HMAC-SHA256 over the canonical JSON of payload, with every string in NFC.

    The caller builds the payload and orders its arrays; this function fixes only what is the same for any payload.
    """
    return _keyed_hash(key, _canonical(payload, nfc).encode())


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
