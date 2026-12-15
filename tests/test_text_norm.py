"""NFC text, RFC 8785 canonical JSON and diff_hash. Expected values are written here, not taken from the code."""

from __future__ import annotations

import struct

import pytest

from dure_mem.domain.text_norm import (
    JsonValue,
    SurrogateError,
    diff_hash_matches,
    diff_hash_text,
    diff_hmac,
    jcs,
    nfc,
)

# "한글" as separate jamo, the way some keyboards and file systems store it. Spelled by code point so that no
# editor can compose the literal.
HANGUL_DECOMPOSED = "".join(map(chr, (0x1112, 0x1161, 0x11AB, 0x1100, 0x1173, 0x11AF)))
HANGUL_COMPOSED = "한글"
LONE_SURROGATE = chr(0xD83D)


def test_nfc_composes_decomposed_hangul() -> None:
    assert nfc(HANGUL_DECOMPOSED) == HANGUL_COMPOSED


def test_nfc_leaves_composed_text_as_it_is() -> None:
    assert nfc(HANGUL_COMPOSED + " abc") == HANGUL_COMPOSED + " abc"


def test_nfc_rejects_an_unpaired_surrogate() -> None:
    with pytest.raises(SurrogateError, match="unpaired surrogate at index 3"):
        _ = nfc("abc" + LONE_SURROGATE)


def test_the_surrogate_error_is_not_chained_to_the_library_error() -> None:
    text = "private note " + LONE_SURROGATE
    with pytest.raises(UnicodeEncodeError) as library_error:
        _ = text.encode()
    # The library error does hold the text, which is why ours must not be linked to it.
    assert library_error.value.object == text

    with pytest.raises(SurrogateError) as ours:
        _ = nfc(text)
    assert ours.value.__context__ is None
    assert ours.value.__cause__ is None


# RFC 8785, section 3.2.2: the sample input after parsing, and section 3.2.4: its canonical form in hexadecimal.
RFC_SAMPLE = {
    "numbers": [333333333.33333329, 1e30, 4.50, 2e-3, 0.000000000000000000000000001],
    "string": "\N{EURO SIGN}$\x0f\nA'B\"\\\\\"/",
    "literals": [None, True, False],
}
RFC_SAMPLE_HEX = """
    7b 22 6c 69 74 65 72 61 6c 73 22 3a 5b 6e 75 6c 6c 2c 74 72
    75 65 2c 66 61 6c 73 65 5d 2c 22 6e 75 6d 62 65 72 73 22 3a
    5b 33 33 33 33 33 33 33 33 33 2e 33 33 33 33 33 33 33 2c 31
    65 2b 33 30 2c 34 2e 35 2c 30 2e 30 30 32 2c 31 65 2d 32 37
    5d 2c 22 73 74 72 69 6e 67 22 3a 22 e2 82 ac 24 5c 75 30 30
    30 66 5c 6e 41 27 42 5c 22 5c 5c 5c 5c 5c 22 2f 22 7d
"""


def test_jcs_gives_the_bytes_of_the_rfc_sample() -> None:
    assert jcs(RFC_SAMPLE) == bytes.fromhex(RFC_SAMPLE_HEX)


def test_jcs_sorts_names_by_utf16_code_unit_like_the_rfc_sample() -> None:
    # RFC 8785, section 3.2.3. In code-point order the emoji (U+1F600) would come after U+FB33.
    sample = {
        "\N{EURO SIGN}": "Euro Sign",
        "\r": "Carriage Return",
        "\N{HEBREW LETTER DALET WITH DAGESH}": "Hebrew Letter Dalet With Dagesh",
        "1": "One",
        "\N{GRINNING FACE}": "Emoji: Grinning Face",
        "\x80": "Control",
        "\N{LATIN SMALL LETTER O WITH DIAERESIS}": "Latin Small Letter O With Diaeresis",
    }
    canonical = jcs(sample).decode()
    expected_order = [
        "Carriage Return",
        "One",
        "Control",
        "Latin Small Letter O With Diaeresis",
        "Euro Sign",
        "Emoji: Grinning Face",
        "Hebrew Letter Dalet With Dagesh",
    ]
    assert sorted(expected_order, key=canonical.index) == expected_order


@pytest.mark.parametrize(
    ("ieee754", "expected"),
    [
        # RFC 8785, appendix B.
        ("0000000000000000", "0"),
        ("8000000000000000", "0"),
        ("0000000000000001", "5e-324"),
        ("8000000000000001", "-5e-324"),
        ("7fefffffffffffff", "1.7976931348623157e+308"),
        ("ffefffffffffffff", "-1.7976931348623157e+308"),
        ("4340000000000000", "9007199254740992"),
        ("c340000000000000", "-9007199254740992"),
        ("4430000000000000", "295147905179352830000"),
        ("44b52d02c7e14af5", "9.999999999999997e+22"),
        ("44b52d02c7e14af6", "1e+23"),
        ("44b52d02c7e14af7", "1.0000000000000001e+23"),
        ("444b1ae4d6e2ef4e", "999999999999999700000"),
        ("444b1ae4d6e2ef4f", "999999999999999900000"),
        ("444b1ae4d6e2ef50", "1e+21"),
        ("3eb0c6f7a0b5ed8c", "9.999999999999997e-7"),
        ("3eb0c6f7a0b5ed8d", "0.000001"),
        ("41b3de4355555553", "333333333.3333332"),
        ("41b3de4355555554", "333333333.33333325"),
        ("41b3de4355555555", "333333333.3333333"),
        ("41b3de4355555556", "333333333.3333334"),
        ("41b3de4355555557", "333333333.33333343"),
        ("becbf647612f3696", "-0.0000033333333333333333"),
        ("43143ff3c1cb0959", "1424953923781206.2"),
    ],
)
def test_jcs_prints_a_double_like_the_rfc_table(ieee754: str, expected: str) -> None:
    (number,) = struct.unpack(">d", bytes.fromhex(ieee754))
    assert jcs(number) == expected.encode()


@pytest.mark.parametrize("ieee754", ["7fffffffffffffff", "7ff0000000000000", "fff0000000000000"], ids=["nan", "inf", "-inf"])
def test_jcs_rejects_a_number_json_cannot_hold(ieee754: str) -> None:
    (number,) = struct.unpack(">d", bytes.fromhex(ieee754))
    with pytest.raises(ValueError, match="NaN and Infinity"):
        _ = jcs(number)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (0, "0"),
        (-7, "-7"),
        (9007199254740992, "9007199254740992"),
        (2**68, "295147905179352830000"),
        (100.0, "100"),
        (1e16, "10000000000000000"),
        (1.5e-7, "1.5e-7"),
        (0.001, "0.001"),
    ],
)
def test_jcs_prints_numbers_without_a_python_spelling(value: float, expected: str) -> None:
    assert jcs(value) == expected.encode()


@pytest.mark.parametrize(
    ("value", "message"),
    [(2**53 + 1, "not exactly representable"), (10**400, "too large")],
    ids=["between-doubles", "above-the-largest-double"],
)
def test_jcs_rejects_an_integer_a_double_cannot_hold(value: int, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _ = jcs(value)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (True, "true"),
        (False, "false"),
        (None, "null"),
        ([], "[]"),
        ({}, "{}"),
        ([3, 1, 2], "[3,1,2]"),
        ((3, 1, 2), "[3,1,2]"),
        ({"b": {"d": 1, "c": 2}, "a": [{"z": 1, "y": 2}]}, '{"a":[{"y":2,"z":1}],"b":{"c":2,"d":1}}'),
        ({"": 1, "aa": 2, "a": 3, "ab": 4}, '{"":1,"a":3,"aa":2,"ab":4}'),
    ],
    ids=["true", "false", "null", "empty-array", "empty-object", "array-order", "tuple", "nested", "prefix-order"],
)
def test_jcs_structures(value: JsonValue, expected: str) -> None:
    assert jcs(value) == expected.encode()


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("\x00", '"\\u0000"'),
        ("\x08", '"\\b"'),
        ("\t", '"\\t"'),
        ("\n", '"\\n"'),
        ("\x0b", '"\\u000b"'),
        ("\x0c", '"\\f"'),
        ("\r", '"\\r"'),
        ("\x1f", '"\\u001f"'),
        ('"', '"\\""'),
        ("\\", '"\\\\"'),
        ("/", '"/"'),
        ("\x7f", '"\x7f"'),
        ("\N{LINE SEPARATOR}", '"\N{LINE SEPARATOR}"'),
        ("금요일", '"금요일"'),
    ],
    ids=["nul", "b", "t", "n", "vt", "f", "r", "us", "quote", "backslash", "slash", "del", "line-sep", "hangul"],
)
def test_jcs_escapes_a_string_as_the_rfc_says(text: str, expected: str) -> None:
    assert jcs(text) == expected.encode()


def test_jcs_does_not_normalize_strings() -> None:
    assert jcs(HANGUL_DECOMPOSED) == f'"{HANGUL_DECOMPOSED}"'.encode()


@pytest.mark.parametrize(
    "value",
    ["a" + LONE_SURROGATE, {"a" + LONE_SURROGATE: 1}, ["x", {"k": LONE_SURROGATE}]],
    ids=["string", "name", "nested"],
)
def test_jcs_rejects_an_unpaired_surrogate(value: JsonValue) -> None:
    with pytest.raises(SurrogateError):
        _ = jcs(value)


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ({1: "a"}, "an object name must be a string, got int"),
        (b"\x01\x02", "bytes are not a JSON value"),
        (bytearray(b"\x01"), "bytes are not a JSON value"),
        (memoryview(b"\x01"), "bytes are not a JSON value"),
        ({"a": {1, 2}}, "not a JSON value: set"),
        (object(), "not a JSON value: object"),
    ],
    ids=["int-name", "bytes", "bytearray", "memoryview", "set", "object"],
)
def test_jcs_rejects_what_is_not_json(value: object, message: str) -> None:
    with pytest.raises(TypeError, match=message):
        _ = jcs(value)  # pyright: ignore[reportArgumentType]


KEY = b"test-diff-key"
PAYLOAD = {
    "record_id": 12,
    "base_release_id": 3,
    "scope_type": "team",
    "owner_id": "team-a",
    "previous_change_set_id": None,
    "items": [
        {
            "claim_id": 40,
            "verdict": "update",
            "claim_text": "금요일에는 배포하지 않는다",
            "quote_text": "금요일에는 배포하지 않는다",
            "conditions": [{"key": "예외", "value": "핫픽스", "quote_text": "장애 대응 핫픽스는 예외로 한다"}],
            "target_revision_id": 7,
            "target_quote_text": "목요일에는 배포하지 않는다",
        }
    ],
}
# openssl dgst -sha256 -hmac test-diff-key, over the canonical JSON of PAYLOAD written out by hand.
PAYLOAD_DIGEST = "e8523c57309271810b943eb830b712f9d36cdebf0bb6ce76491e61c61653b637"


def test_diff_hash_of_a_payload_matches_an_independent_hmac() -> None:
    assert diff_hash_text(diff_hmac(KEY, PAYLOAD)) == "hmac-sha256:" + PAYLOAD_DIGEST


def test_diff_hmac_is_the_32_bytes_behind_the_text() -> None:
    assert diff_hmac(KEY, PAYLOAD) == bytes.fromhex(PAYLOAD_DIGEST)


def test_diff_hmac_of_a_small_payload() -> None:
    # printf '%s' '{"a":1}' | openssl dgst -sha256 -hmac k
    assert diff_hmac(b"k", {"a": 1}).hex() == "c3a92ff9e274cdcce27a58c15a78ec6dcbbdbd0038a87e7a11baef2028fd8bff"


def test_diff_hmac_does_not_depend_on_the_order_names_were_added() -> None:
    assert diff_hmac(b"k", {"b": 2, "a": 1}) == diff_hmac(b"k", {"a": 1, "b": 2})


def test_diff_hmac_treats_composed_and_decomposed_text_as_the_same() -> None:
    assert diff_hmac(b"k", {"quote_text": HANGUL_DECOMPOSED}) == diff_hmac(b"k", {"quote_text": HANGUL_COMPOSED})


def test_jcs_alone_keeps_composed_and_decomposed_text_apart() -> None:
    # Shows that the equality above comes from diff_hmac's normalization and not from the inputs.
    assert jcs({"quote_text": HANGUL_DECOMPOSED}) != jcs({"quote_text": HANGUL_COMPOSED})


def test_diff_hmac_changes_with_the_key() -> None:
    assert diff_hmac(b"k", {"a": 1}) != diff_hmac(b"another key", {"a": 1})


def test_diff_hmac_changes_with_the_payload() -> None:
    assert diff_hmac(b"k", {"a": 1}) != diff_hmac(b"k", {"a": 2})


def test_diff_hmac_refuses_an_empty_key() -> None:
    with pytest.raises(ValueError, match="key is empty"):
        _ = diff_hmac(b"", {"a": 1})


def test_diff_hmac_refuses_names_that_become_equal_in_nfc() -> None:
    with pytest.raises(ValueError, match="two object names are equal"):
        _ = diff_hmac(b"k", {HANGUL_DECOMPOSED: 1, HANGUL_COMPOSED: 2})


DIGEST = bytes.fromhex("00ff" * 16)
DIGEST_TEXT = "hmac-sha256:" + "00ff" * 16


def test_diff_hash_text_is_the_prefix_and_lowercase_hex() -> None:
    assert diff_hash_text(DIGEST) == DIGEST_TEXT


def test_diff_hash_matches_the_text_of_the_same_digest() -> None:
    assert diff_hash_matches(DIGEST, DIGEST_TEXT) is True


@pytest.mark.parametrize("length", [0, 1, 31, 33], ids=["empty", "one-byte", "one-short", "one-long"])
def test_diff_hash_text_refuses_a_digest_that_is_not_32_bytes(length: int) -> None:
    with pytest.raises(ValueError, match=f"a SHA-256 digest is 32 bytes, got {length}"):
        _ = diff_hash_text(bytes(length))


@pytest.mark.parametrize(
    ("digest", "presented"),
    [(b"", "hmac-sha256:"), (bytes(1), "hmac-sha256:00"), (bytes(31), "hmac-sha256:" + "00" * 31)],
    ids=["empty", "one-byte", "one-short"],
)
def test_a_short_digest_matches_nothing_even_its_own_text(digest: bytes, presented: str) -> None:
    with pytest.raises(ValueError, match="a SHA-256 digest is 32 bytes"):
        _ = diff_hash_matches(digest, presented)


@pytest.mark.parametrize(
    "presented",
    [
        "hmac-sha256:" + "00ff" * 15 + "00fe",
        "hmac-sha256:" + "00FF" * 16,
        "00ff" * 16,
        "hmac-sha256:" + "00ff" * 15,
        DIGEST_TEXT + " ",
        "",
        "hmac-sha256:" + "가" * 64,
        "hmac-sha256:" + LONE_SURROGATE * 64,
        # Right up to the last place, so only the surrogate decides: dropping it would leave the true value.
        DIGEST_TEXT + LONE_SURROGATE,
    ],
    ids=[
        "last-digit",
        "uppercase",
        "no-prefix",
        "short",
        "trailing-space",
        "empty",
        "non-ascii",
        "surrogate",
        "trailing-surrogate",
    ],
)
def test_diff_hash_does_not_match_anything_else(presented: str) -> None:
    assert diff_hash_matches(DIGEST, presented) is False
