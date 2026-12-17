"""NFC text, the quote form, the content and quote digests, RFC 8785 canonical JSON and diff_hash.

Expected values are written here, not taken from the code.
"""

from __future__ import annotations

import struct
import sys
import unicodedata
from collections.abc import Callable

import pytest

from dure_mem.domain.gates import quote_span
from dure_mem.domain.text_norm import (
    BlankQuoteError,
    JsonValue,
    SurrogateError,
    content_hmac,
    diff_hash_matches,
    diff_hash_text,
    diff_hmac,
    embed_text_hmac,
    fold_whitespace,
    jcs,
    nfc,
    quote_norm,
    quote_norm_hmac,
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


def test_nfc_runs_on_unicode_16() -> None:
    # Once its text is deleted, a stored digest cannot be taken again, so a Python with other Unicode data must not
    # pass unnoticed.
    assert unicodedata.unidata_version == "16.0.0"


def test_nfc_orders_a_mark_that_unicode_16_assigned() -> None:
    # Unicode 16.0 assigned U+0897. Older data does not know it and leaves it in front of the mark below.
    arabic_pepet, combining_grave_below = chr(0x897), chr(0x316)
    assert nfc("a" + arabic_pepet + combining_grave_below) == "a" + combining_grave_below + arabic_pepet


def test_a_digest_over_a_unicode_16_mark_is_fixed() -> None:
    # The 19 bytes hashed are the 12 of "dure.content", a zero byte, "a", then U+0316 and U+0897 in the order
    # Unicode 16.0 puts them. Computed with openssl dgst -sha256 -hmac k, not with this code.
    assert content_hmac(b"k", "a" + chr(0x897) + chr(0x316)).hex() == (
        "bad4dc923761c1b8f7d1d4af950a2833ea0dc3c65ed70ea6e3ca9060f81a7352"
    )


# The Unicode White_Space property, listed one by one here and not as the ranges the code uses.
WHITE_SPACE = [
    0x0009, 0x000A, 0x000B, 0x000C, 0x000D, 0x0020, 0x0085, 0x00A0, 0x1680,
    0x2000, 0x2001, 0x2002, 0x2003, 0x2004, 0x2005, 0x2006, 0x2007, 0x2008, 0x2009, 0x200A,
    0x2028, 0x2029, 0x202F, 0x205F, 0x3000,
]  # fmt: skip
# Invisible or space-like, but not White_Space: the Mongolian vowel separator, zero-width characters, the word
# joiner and the byte order mark.
NOT_WHITE_SPACE = [0x180E, 0x200B, 0x200C, 0x200D, 0x2060, 0xFEFF]
SEPARATOR_CONTROLS = "".join(map(chr, (0x1C, 0x1D, 0x1E, 0x1F)))
IDEOGRAPHIC_SPACE = chr(0x3000)
NO_BREAK_SPACE = chr(0xA0)
COMBINING_ACUTE = chr(0x301)
# "금요일" as separate jamo.
FRIDAY_DECOMPOSED = "".join(map(chr, (0x1100, 0x1173, 0x11B7, 0x110B, 0x116D, 0x110B, 0x1175, 0x11AF)))


def test_the_white_space_list_has_the_25_code_points_of_the_property() -> None:
    assert len(set(WHITE_SPACE)) == 25


@pytest.mark.parametrize("code_point", WHITE_SPACE, ids=[f"U+{c:04X}" for c in WHITE_SPACE])
def test_fold_whitespace_turns_each_white_space_character_into_a_space(code_point: int) -> None:
    assert fold_whitespace("a" + chr(code_point) + "b") == "a b"


def test_fold_whitespace_folds_those_25_code_points_and_no_other() -> None:
    # Every code point but the surrogates, which are refused: one added to the set by mistake shows up here.
    folded = [
        code_point
        for code_point in range(sys.maxunicode + 1)
        if not 0xD800 <= code_point <= 0xDFFF and fold_whitespace("a" + chr(code_point) + "b") == "a b"
    ]
    assert folded == WHITE_SPACE


@pytest.mark.parametrize("code_point", NOT_WHITE_SPACE, ids=[f"U+{c:04X}" for c in NOT_WHITE_SPACE])
def test_fold_whitespace_keeps_what_is_not_white_space(code_point: int) -> None:
    text = "a" + chr(code_point) + "b"
    assert fold_whitespace(text) == text


def test_fold_whitespace_keeps_the_separator_controls_that_python_calls_spaces() -> None:
    # This is why the code cannot use str.isspace or str.split(): they would fold these four as well.
    assert SEPARATOR_CONTROLS.isspace()
    assert fold_whitespace("a" + SEPARATOR_CONTROLS + "b") == "a" + SEPARATOR_CONTROLS + "b"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("a b", "a b"),
        ("a  b", "a b"),
        ("a \t\n b", "a b"),
        ("a\r\nb", "a b"),
        ("a" + IDEOGRAPHIC_SPACE + NO_BREAK_SPACE + "b", "a b"),
        ("  a b", "a b"),
        ("a b\n", "a b"),
        ("\n\t a  b  c \n", "a b c"),
        ("", ""),
        ("   ", ""),
        ("\n\t" + IDEOGRAPHIC_SPACE, ""),
    ],
    ids=[
        "one-space",
        "two-spaces",
        "mixed-run",
        "crlf",
        "ideographic-and-no-break",
        "leading",
        "trailing",
        "both-ends-and-two-runs",
        "empty",
        "spaces-only",
        "blank-mixed",
    ],
)
def test_fold_whitespace(text: str, expected: str) -> None:
    assert fold_whitespace(text) == expected


def test_fold_whitespace_applies_nfc() -> None:
    assert fold_whitespace(HANGUL_DECOMPOSED + "  " + HANGUL_DECOMPOSED) == HANGUL_COMPOSED + " " + HANGUL_COMPOSED


def test_fold_whitespace_leaves_a_space_before_a_combining_mark() -> None:
    # Without the space the mark would join the a, and the result would no longer be NFC.
    folded = fold_whitespace("a \n" + COMBINING_ACUTE + "b")
    assert folded == "a " + COMBINING_ACUTE + "b"
    assert unicodedata.is_normalized("NFC", folded)


@pytest.mark.parametrize(
    "text",
    ["a  b", " a\tb\n", HANGUL_DECOMPOSED + IDEOGRAPHIC_SPACE + "x", "", "**a**  `b`"],
    ids=["run", "ends", "decomposed", "empty", "symbols"],
)
def test_fold_whitespace_twice_changes_nothing_more(text: str) -> None:
    once = fold_whitespace(text)
    assert fold_whitespace(once) == once


@pytest.mark.parametrize(
    "text",
    ["**금지**", "1~3일", "- 항목", "`code`", "# 제목", "> 인용", "snake_case", "A * B", "[이름](주소)", "~~취소~~"],
    ids=["bold", "tilde", "list", "code", "heading", "quote", "underscore", "star", "link", "strike"],
)
def test_fold_whitespace_keeps_markdown_symbols(text: str) -> None:
    assert fold_whitespace(text) == text


def test_fold_whitespace_rejects_an_unpaired_surrogate() -> None:
    with pytest.raises(SurrogateError, match="unpaired surrogate at index 2"):
        _ = fold_whitespace("a " + LONE_SURROGATE)


# Holds a decomposed word, so some of its pieces are cut inside a character and are not quotes of the text.
PIECES_TEXT = "  회의 결과:\n\t" + FRIDAY_DECOMPOSED + "에는  배포하지" + IDEOGRAPHIC_SPACE + "않는다.\r\n\r\n- 단, **핫픽스**는 예외 "


def test_a_quote_the_gate_found_is_still_in_the_text_after_both_are_folded() -> None:
    folded = fold_whitespace(PIECES_TEXT)
    pieces = {PIECES_TEXT[i:j] for i in range(len(PIECES_TEXT)) for j in range(i + 1, len(PIECES_TEXT) + 1)}
    found = [piece for piece in pieces if quote_span(PIECES_TEXT, piece) is not None]
    # Blank pieces and pieces cut inside the decomposed word are not found by the gate, so they are left out.
    assert 1000 < len(found) < len(pieces)
    assert [piece for piece in found if quote_norm(piece) not in folded] == []


def test_a_piece_cut_inside_a_decomposed_character_is_not_a_quote_of_the_text() -> None:
    # The first jamo alone: in NFC the text holds the whole syllable, so neither the gate nor the folded text has it.
    piece = FRIDAY_DECOMPOSED[0]
    assert piece in PIECES_TEXT
    assert quote_span(PIECES_TEXT, piece) is None
    assert fold_whitespace(piece) not in fold_whitespace(PIECES_TEXT)


def test_a_quote_is_still_in_the_folded_text_when_only_its_whitespace_changed() -> None:
    quote = "금요일에는 배포하지\n  않는다."
    before = "회의 결과:\n  " + quote
    after = "회의 결과: 금요일에는\n\n배포하지" + IDEOGRAPHIC_SPACE + "않는다."
    assert quote_span(before, quote) is not None
    # Character for character the quote is gone from the new text. Only the folded forms still match.
    assert quote_span(after, quote) is None
    assert quote_norm(quote) in fold_whitespace(after)


@pytest.mark.parametrize("control", list(SEPARATOR_CONTROLS), ids=["U+001C", "U+001D", "U+001E", "U+001F"])
def test_quote_norm_keeps_separator_controls_at_both_ends(control: str) -> None:
    # str.strip() would remove them, because Python counts them as spaces.
    quote = control + "a" + control
    assert quote_norm(quote) == quote


def test_quote_norm_is_the_folded_quote() -> None:
    assert quote_norm("  금요일에는\n\t배포하지   않는다. ") == "금요일에는 배포하지 않는다."


@pytest.mark.parametrize(
    "quote",
    ["", "   ", "\n\t", IDEOGRAPHIC_SPACE + NO_BREAK_SPACE],
    ids=["empty", "spaces", "line-break-and-tab", "ideographic-and-no-break"],
)
def test_quote_norm_refuses_a_quote_that_folds_to_nothing(quote: str) -> None:
    with pytest.raises(BlankQuoteError, match="the quote is empty after normalization"):
        _ = quote_norm(quote)


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ("1~3일", "13일"),
        ("2*3", "23"),
        ("*.py", ".py"),
        ("snake_case", "snakecase"),
        ("**금지**", "금지"),
        ("ABC", "abc"),
        (chr(0xFF21), "A"),
    ],
    ids=["tilde", "star", "glob", "underscore", "bold", "case", "full-width"],
)
def test_quotes_that_differ_in_a_symbol_case_or_width_stay_different(left: str, right: str) -> None:
    assert quote_norm(left) != quote_norm(right)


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


CONTENT_KEY = b"test-content-key"
CONTENT_TEXT = "금요일에는 배포하지 않는다.\n단, 장애 대응 핫픽스는 예외로 한다."
# openssl dgst -sha256 -hmac test-content-key over 102 bytes: the 12 of "dure.content", a zero byte and the 89 UTF-8
# bytes of CONTENT_TEXT. Not computed with this code.
CONTENT_DIGEST = "c6139d6b270834dc66571bde043c34c0712c68c73edc98520edde715a46c8932"

QUOTE_KEY = b"test-quote-key"
QUOTE = "금요일에는 배포하지 않는다."
# openssl dgst -sha256 -hmac test-quote-key over 50 bytes: the 10 of "dure.quote", a zero byte and the 39 UTF-8
# bytes of QUOTE.
QUOTE_DIGEST = "dd1a0927052e9ada85f9e8bf2f19eaeda757faa8f0d3cf084de90f4b8f0990ba"


def test_content_hmac_of_a_known_text() -> None:
    assert content_hmac(CONTENT_KEY, CONTENT_TEXT).hex() == CONTENT_DIGEST


def test_content_hmac_is_the_same_for_a_decomposed_copy() -> None:
    decomposed = CONTENT_TEXT.replace("금요일", FRIDAY_DECOMPOSED)
    assert decomposed != CONTENT_TEXT
    assert content_hmac(CONTENT_KEY, decomposed).hex() == CONTENT_DIGEST


@pytest.mark.parametrize(
    "text",
    [CONTENT_TEXT.replace("\n", " "), CONTENT_TEXT + " ", " " + CONTENT_TEXT, CONTENT_TEXT.replace("금요일", "토요일")],
    ids=["line-break-as-space", "trailing-space", "leading-space", "another-word"],
)
def test_content_hmac_changes_with_any_character(text: str) -> None:
    assert content_hmac(CONTENT_KEY, text).hex() != CONTENT_DIGEST


def test_content_hmac_changes_with_the_key() -> None:
    assert content_hmac(b"another-key", CONTENT_TEXT).hex() != CONTENT_DIGEST


def test_content_hmac_refuses_an_empty_key() -> None:
    with pytest.raises(ValueError, match="the HMAC key is empty"):
        _ = content_hmac(b"", CONTENT_TEXT)


def test_content_hmac_rejects_an_unpaired_surrogate() -> None:
    with pytest.raises(SurrogateError):
        _ = content_hmac(CONTENT_KEY, CONTENT_TEXT + LONE_SURROGATE)


@pytest.mark.parametrize(
    "quote",
    [
        QUOTE,
        "  금요일에는\n\t배포하지   않는다. ",
        "금요일에는" + IDEOGRAPHIC_SPACE + "배포하지\r\n않는다.",
        FRIDAY_DECOMPOSED + "에는 배포하지 않는다.",
    ],
    ids=["as-it-is", "runs-and-ends", "ideographic-and-crlf", "decomposed"],
)
def test_quote_norm_hmac_is_the_same_however_the_quote_is_spaced_or_composed(quote: str) -> None:
    assert quote_norm_hmac(QUOTE_KEY, quote).hex() == QUOTE_DIGEST


@pytest.mark.parametrize(
    "quote",
    ["금요일에는 배포하지 않는다", "금요일에는 **배포하지** 않는다.", "금요일에는배포하지 않는다.", "토요일에는 배포하지 않는다."],
    ids=["no-full-stop", "emphasis", "no-space", "another-word"],
)
def test_quote_norm_hmac_differs_for_another_quote(quote: str) -> None:
    assert quote_norm_hmac(QUOTE_KEY, quote).hex() != QUOTE_DIGEST


def test_quote_norm_hmac_changes_with_the_key() -> None:
    assert quote_norm_hmac(b"another-key", QUOTE).hex() != QUOTE_DIGEST


def test_quote_norm_hmac_refuses_a_blank_quote() -> None:
    with pytest.raises(BlankQuoteError, match="the quote is empty after normalization"):
        _ = quote_norm_hmac(QUOTE_KEY, " \n ")


def test_quote_norm_hmac_refuses_an_empty_key() -> None:
    with pytest.raises(ValueError, match="the HMAC key is empty"):
        _ = quote_norm_hmac(b"", QUOTE)


def test_only_the_quote_digest_folds_whitespace() -> None:
    assert quote_norm_hmac(QUOTE_KEY, "a  b") == quote_norm_hmac(QUOTE_KEY, "a b")
    assert content_hmac(QUOTE_KEY, "a  b") != content_hmac(QUOTE_KEY, "a b")


def test_a_record_and_a_quote_of_the_same_bytes_get_different_digests_under_one_key() -> None:
    # Neither NFC nor folding changes this text, so the two functions are given the same bytes to hash.
    assert nfc(QUOTE) == quote_norm(QUOTE) == QUOTE
    assert content_hmac(QUOTE_KEY, QUOTE) != quote_norm_hmac(QUOTE_KEY, QUOTE)


@pytest.mark.parametrize("text_digest", [content_hmac, quote_norm_hmac], ids=["content", "quote"])
def test_a_text_that_is_canonical_json_does_not_get_the_digest_of_that_payload(
    text_digest: Callable[[bytes, str], bytes],
) -> None:
    payload: JsonValue = {"a": 1}
    text = '{"a":1}'
    # The text is the bytes diff_hmac hashes for this payload, and both text digests take it as it is.
    assert jcs(payload) == text.encode()
    assert nfc(text) == quote_norm(text) == text
    assert text_digest(b"one-key", text) != diff_hmac(b"one-key", payload)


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


EMBED_KEY = b"test-embed-key"
EMBED_TEXT = "배포는 금요일에 하지 않는다."
# openssl dgst -sha256 -hmac test-embed-key over 51 bytes: the 10 of "dure.embed", a zero byte and the 40 UTF-8
# bytes of EMBED_TEXT.
EMBED_DIGEST = "db157888a72faf60579a0836ca10582e82fbeb1a4e6487df82e071de06079dde"


def test_embed_text_hmac_of_a_known_text() -> None:
    assert embed_text_hmac(EMBED_KEY, EMBED_TEXT).hex() == EMBED_DIGEST


def test_embed_text_hmac_is_the_same_for_a_decomposed_copy() -> None:
    assert embed_text_hmac(EMBED_KEY, unicodedata.normalize("NFD", EMBED_TEXT)).hex() == EMBED_DIGEST


def test_embed_text_hmac_keeps_whitespace_because_the_model_sees_it() -> None:
    assert embed_text_hmac(EMBED_KEY, "a  b") != embed_text_hmac(EMBED_KEY, "a b")


def test_embed_text_hmac_refuses_an_empty_key() -> None:
    with pytest.raises(ValueError, match="the HMAC key is empty"):
        _ = embed_text_hmac(b"", EMBED_TEXT)


def test_a_cached_text_and_a_record_of_the_same_bytes_get_different_digests_under_one_key() -> None:
    assert embed_text_hmac(EMBED_KEY, EMBED_TEXT) != content_hmac(EMBED_KEY, EMBED_TEXT)
