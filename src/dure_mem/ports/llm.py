"""LLM port: extracts claims from raw text and judges a candidate against current knowledge."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

from dure_mem.domain.models import ScopeRef

Verdict = Literal["same", "update", "contradict", "new", "deleted"]
RationaleCode = Literal["exact_match", "value_changed", "negated", "scope_differs", "unrelated", "source_removed"]
# The judge's verdict and target disagree. The pipeline sends such a candidate to a person instead of acting on it.
Inconsistency = Literal["new_with_target", "missing_target", "unread_target", "duplicate_target"]


@dataclass(frozen=True)
class Condition:
    """One condition or exception. Strict JSON schemas allow no free-key objects, so this is an array item."""

    key: str
    value: str
    quote_text: str  # copied from the same text as its claim's quote_text


@dataclass(frozen=True)
class ExtractedClaimDraft:
    """A candidate claim. Its quotes come from raw_text, or from previous_text for a claim the new text removed.

    The draft does not say which text it quotes: the gate looks in raw_text first, then in previous_text, and a
    candidate found only in previous_text is kept only if the judge answers deleted. The engine, not the LLM, finds
    the quote's offsets.
    """

    claim_text: str
    quote_text: str
    conditions: tuple[Condition, ...]


@dataclass(frozen=True)
class ExistingKnowledgeBrief:
    revision_id: int
    claim_text: str
    quote_text: str
    conditions: tuple[Condition, ...]


@dataclass(frozen=True)
class LlmComparisonResult:
    verdict: Verdict
    target_revision_id: int | None
    verbalized_confidence: float  # the model's own 0..1 estimate; no logprobs
    # None when verdict and target agree. When it is set, the other values stay as the judge gave them.
    # No default: an implementation that forgets to compute it must not type-check, since it blocks auto-approval.
    inconsistency: Inconsistency | None
    conditions_preserved: bool
    rationale_code: RationaleCode

    def __post_init__(self) -> None:
        # Auto-approval reads this value, so no implementation may build one outside the range.
        if not (math.isfinite(self.verbalized_confidence) and 0.0 <= self.verbalized_confidence <= 1.0):
            raise ValueError(f"verbalized_confidence must be within 0..1, got {self.verbalized_confidence!r}")


@dataclass(frozen=True)
class LlmCallMeta:
    model_version: str  # "<returned model id>@<prompt id>", e.g. solar-mini-4-5-261203@judge-v2
    input_tokens: int
    output_tokens: int
    cached_tokens: int
    estimated_usd: float


class LlmPort(Protocol):
    """Extracts candidates and judges them against current knowledge.

    Every failure raises LlmUnavailableError, which sends the record to judging_pending.
    Call it outside any database write transaction: a call can wait on the network for a long time.
    Whether to call the judge at all is the pipeline's decision; with no existing knowledge it can only answer new.
    """

    @property
    def version_tag(self) -> str: ...

    def extract_claims(
        self, raw_text: str, *, previous_text: str | None, scope: ScopeRef, record_id: int | None = None
    ) -> tuple[list[ExtractedClaimDraft], list[str], LlmCallMeta]:
        """(extracted claims, sentences no claim used, call meta).

        previous_text is the record's earlier text when the record replaces one, and None otherwise. With it, the
        claims include those that previous_text states and raw_text no longer does, quoted from previous_text.
        """
        ...

    def compare_claim(
        self,
        candidate: ExtractedClaimDraft,
        existing: Sequence[ExistingKnowledgeBrief],
        *,
        scope: ScopeRef,
        record_id: int | None = None,
    ) -> tuple[LlmComparisonResult, LlmCallMeta]:
        """Five-value verdict and verbalized confidence against current knowledge in the same scope."""
        ...
