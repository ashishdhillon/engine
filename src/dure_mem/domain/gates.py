"""Gates that decide without an LLM. A candidate either quotes the recorded text character for character or it does not.

Standard library only.
"""

from __future__ import annotations

from collections.abc import Iterable

from dure_mem.domain.text_norm import fold_whitespace, nfc


def quote_span(text: str, quote: str) -> tuple[int, int] | None:
    """[start, end) of the first place quote appears in text, or None when it does not appear.

    Both sides are compared in NFC and the offsets index nfc(text). Nothing else is normalized: a quote that
    differs in spacing or case is not a quote.
    """
    wanted = nfc(quote)
    # Finding an empty or blank quote proves nothing. Blank means what it means for the normalized form of a
    # quote, so every quote found here has such a form.
    if not fold_whitespace(wanted):
        return None
    start = nfc(text).find(wanted)
    return None if start < 0 else (start, start + len(wanted))


def conditions_quoted(text: str, condition_quotes: Iterable[str]) -> bool:
    """Whether every condition's quote is in text.

    A claim whose own quote is found but whose condition is not goes to a person, since the condition may be invented.
    """
    if isinstance(condition_quotes, str):
        # A str is an iterable of its characters, and single characters are nearly always somewhere in the text.
        raise TypeError("condition_quotes must be a collection of quotes, not one string")
    return all(quote_span(text, quote) is not None for quote in condition_quotes)
