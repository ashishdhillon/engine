"""The quote gate: a candidate's quote and its condition quotes must be in the recorded text, character for character."""

from __future__ import annotations

import pytest

from dure_mem.domain.gates import conditions_quoted, quote_span

TEXT = "회의 결과: 금요일에는 배포하지 않는다. 단, 장애 대응 핫픽스는 예외로 한다."

# "금요일" as separate jamo, spelled by code point so that no editor can compose the literal.
FRIDAY_DECOMPOSED = "".join(map(chr, (0x1100, 0x1173, 0x11B7, 0x110B, 0x116D, 0x110B, 0x1175, 0x11AF)))
FRIDAY_COMPOSED = "금요일"


def test_a_quote_in_the_text_gives_its_offsets() -> None:
    assert quote_span(TEXT, "금요일에는 배포하지 않는다") == (7, 21)


def test_the_offsets_select_the_quote() -> None:
    span = quote_span(TEXT, "장애 대응 핫픽스")
    assert span is not None
    assert TEXT[span[0] : span[1]] == "장애 대응 핫픽스"


def test_a_repeated_quote_gives_its_first_place() -> None:
    assert quote_span("배포 금지. 배포 금지.", "배포 금지") == (0, 5)


@pytest.mark.parametrize(
    "quote",
    [
        "토요일에는 배포하지 않는다",
        "금요일에는  배포하지 않는다",
        "금요일에는\n배포하지 않는다",
        "금요일에는 배포하지 않는다!",
        "",
        " ",
        "\n\t",
    ],
    ids=["other-words", "extra-space", "newline-for-space", "extra-mark", "empty", "blank", "blank-controls"],
)
def test_a_quote_that_is_not_in_the_text_is_not_found(quote: str) -> None:
    assert quote_span(TEXT, quote) is None


IDEOGRAPHIC_SPACE = chr(0x3000)
NO_BREAK_SPACE = chr(0xA0)
SEPARATOR_CONTROL = chr(0x1C)


@pytest.mark.parametrize(
    "blank",
    [" ", "\n", "\t ", IDEOGRAPHIC_SPACE, NO_BREAK_SPACE + " "],
    ids=["space", "line-break", "tab-and-space", "ideographic", "no-break-and-space"],
)
def test_a_blank_quote_is_not_found_even_where_the_text_holds_it(blank: str) -> None:
    text = "배포" + blank + "금지"
    assert blank in text
    assert quote_span(text, blank) is None


def test_a_separator_control_is_not_blank() -> None:
    # Python counts it as a space, the White_Space property does not. The gate follows the property, as the
    # normalized form of a quote does, so what the gate finds always has a normalized form.
    assert SEPARATOR_CONTROL.isspace()
    assert quote_span("배포" + SEPARATOR_CONTROL + "금지", SEPARATOR_CONTROL) == (2, 3)


def test_case_is_part_of_the_quote() -> None:
    assert quote_span("Do not deploy on Friday.", "do not deploy") is None


def test_a_composed_quote_is_found_in_decomposed_text() -> None:
    # The text is 14 code points as typed and 9 in NFC; the offsets index the NFC form.
    assert quote_span(FRIDAY_DECOMPOSED + " 배포 금지", FRIDAY_COMPOSED) == (0, 3)


def test_a_decomposed_quote_is_found_in_composed_text() -> None:
    assert quote_span("다음 " + FRIDAY_COMPOSED, FRIDAY_DECOMPOSED) == (3, 6)


def test_every_condition_quote_in_the_text_passes() -> None:
    assert conditions_quoted(TEXT, ["장애 대응 핫픽스는 예외로 한다", "단,"]) is True


def test_a_claim_without_conditions_passes() -> None:
    assert conditions_quoted(TEXT, []) is True


@pytest.mark.parametrize(
    "quotes",
    [
        ["보안 패치는 예외로 한다"],
        ["장애 대응 핫픽스는 예외로 한다", "보안 패치는 예외로 한다"],
        ["장애 대응 핫픽스는 예외로 한다", ""],
    ],
    ids=["missing", "one-of-two-missing", "empty"],
)
def test_a_condition_quote_that_is_not_in_the_text_fails(quotes: list[str]) -> None:
    assert conditions_quoted(TEXT, quotes) is False


PERMIT_TEXT = "배포 허용, 삭제 금지"
# Not in PERMIT_TEXT as a quote, yet each of its characters is: read one character at a time it would pass.
OPPOSITE_QUOTE = "배포금지"


def test_the_opposite_quote_is_made_of_characters_from_the_text() -> None:
    assert all(character in PERMIT_TEXT for character in OPPOSITE_QUOTE)


def test_the_opposite_quote_fails_as_a_quote() -> None:
    assert conditions_quoted(PERMIT_TEXT, [OPPOSITE_QUOTE]) is False


@pytest.mark.parametrize("quotes", [OPPOSITE_QUOTE, ""], ids=["one-quote", "empty"])
def test_one_string_in_place_of_the_quotes_is_refused(quotes: str) -> None:
    with pytest.raises(TypeError, match="not one string"):
        _ = conditions_quoted(PERMIT_TEXT, quotes)
