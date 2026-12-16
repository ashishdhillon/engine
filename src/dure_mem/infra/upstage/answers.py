"""Turns the JSON a Solar prompt answers with into the port's values, failing on anything outside its schema."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import cast

from dure_mem.errors import LlmUnavailableError
from dure_mem.infra.upstage.prompts import RATIONALE_CODES, VERDICTS
from dure_mem.ports.llm import (
    Condition,
    ExtractedClaimDraft,
    Inconsistency,
    LlmComparisonResult,
    RationaleCode,
    Verdict,
)

# Model output quoted in an error message is cut to this length: it derives from the source text.
_QUOTE_LIMIT = 80


def content_object(content: str) -> Mapping[str, object]:
    """The answer's message content as a JSON object."""
    try:
        data: object = json.loads(content)
    except ValueError as e:
        raise LlmUnavailableError("invalid_response", f"content is not JSON: {e}") from None
    fields = _fields(data)
    if fields is None:
        raise LlmUnavailableError("invalid_response", "content is not a JSON object")
    try:
        # json.loads accepts an unpaired surrogate escape, which would fail the next request's encode.
        _ = json.dumps(fields, ensure_ascii=False).encode()
    except UnicodeEncodeError:
        raise LlmUnavailableError("invalid_response", "content has a lone surrogate") from None
    return fields


def extract_result(data: Mapping[str, object]) -> tuple[list[ExtractedClaimDraft], list[str]]:
    match _array(data.get("claims")), _array(data.get("unclaimed_sentences")):
        case list() as claims, list() as unclaimed:
            pass
        case _:
            raise LlmUnavailableError("invalid_response", "extract: no claims and unclaimed_sentences lists")
    sentences = [s for s in unclaimed if isinstance(s, str)]
    if len(sentences) != len(unclaimed):
        raise LlmUnavailableError("invalid_response", "extract: an unclaimed sentence is not a string")
    return [_claim(c) for c in claims], sentences


def _claim(item: object) -> ExtractedClaimDraft:
    fields = _fields(item)
    if fields is None:
        raise LlmUnavailableError("invalid_response", "extract: a claim has the wrong shape")
    match fields.get("claim_text"), fields.get("quote_text"), _array(fields.get("conditions")):
        case str() as claim, str() as quote, list() as conditions:
            return ExtractedClaimDraft(claim, quote, tuple(_condition(c) for c in conditions))
        case _:
            raise LlmUnavailableError("invalid_response", "extract: a claim has the wrong shape")


def _condition(item: object) -> Condition:
    fields = _fields(item)
    if fields is None:
        raise LlmUnavailableError("invalid_response", "extract: a condition has the wrong shape")
    match fields.get("key"), fields.get("value"), fields.get("quote_text"):
        case str() as key, str() as value, str() as quote:
            return Condition(key, value, quote)
        case _:
            raise LlmUnavailableError("invalid_response", "extract: a condition has the wrong shape")


def _fields(value: object) -> Mapping[str, object] | None:
    """A JSON object's fields, or None when the value is not an object. JSON object keys are always strings."""
    return cast(Mapping[str, object], value) if isinstance(value, dict) else None


def _array(value: object) -> list[object] | None:
    """A JSON array's items, or None when the value is not an array."""
    return cast(list[object], value) if isinstance(value, list) else None


def judge_result(data: Mapping[str, object], read_ids: set[int]) -> LlmComparisonResult:
    """Fail on values outside the schema; clamping them would feed auto-approval. A verdict/target mismatch is
    not a failure: it comes back as given, flagged, so a person decides instead of a timed retry that gets the same
    answer at temperature 0 and then drops the record."""
    verdict = data.get("verdict")
    target = data.get("target_revision_id")
    confidence = data.get("confidence")
    preserved = data.get("conditions_preserved")
    rationale = data.get("rationale_code")
    problems: list[str] = []
    if verdict not in VERDICTS:
        problems.append(f"verdict={_quote(verdict)}")
    if rationale not in RATIONALE_CODES:
        problems.append(f"rationale_code={_quote(rationale)}")
    if isinstance(confidence, bool) or not isinstance(confidence, int | float) or not 0.0 <= confidence <= 1.0:
        problems.append(f"confidence={_quote(confidence)}")
    if not isinstance(preserved, bool):
        problems.append(f"conditions_preserved={_quote(preserved)}")
    if target is not None and (isinstance(target, bool) or not isinstance(target, int)):
        problems.append(f"target_revision_id={_quote(target)}")
    if problems:
        raise LlmUnavailableError("invalid_response", "judge: " + ", ".join(problems))
    # The checks above have narrowed each value; the type checker cannot follow them through `problems`.
    verdict = cast(Verdict, verdict)
    target = cast(int | None, target)
    return LlmComparisonResult(
        verdict=verdict,
        target_revision_id=target,
        verbalized_confidence=float(cast(float, confidence)),
        inconsistency=_inconsistency(verdict, target, read_ids),
        conditions_preserved=cast(bool, preserved),
        rationale_code=cast(RationaleCode, rationale),
    )


def _inconsistency(verdict: Verdict, target: int | None, read_ids: set[int]) -> Inconsistency | None:
    """This adapter never returns duplicate_target."""
    match verdict, target:
        case "new", None:
            return None
        case _, None:
            return "missing_target"
        # An unread id wins even for new, so the pipeline blanks it instead of showing an id the judge was not given.
        case _, unread if unread not in read_ids:
            return "unread_target"
        case "new", _:
            return "new_with_target"
        case _:
            return None


def _quote(value: object) -> str:
    return repr(value)[:_QUOTE_LIMIT]
