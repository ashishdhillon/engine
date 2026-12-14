"""LlmPort with fixed answers, for tests and runs without network."""

from __future__ import annotations

from collections.abc import Sequence

from dure_mem.domain.models import ScopeRef
from dure_mem.errors import LlmFailureReason, LlmUnavailableError
from dure_mem.ports.llm import (
    ExistingKnowledgeBrief,
    ExtractedClaimDraft,
    LlmCallMeta,
    LlmComparisonResult,
)

NEW_UNRELATED = LlmComparisonResult(
    verdict="new",
    target_revision_id=None,
    verbalized_confidence=1.0,
    inconsistency=None,
    conditions_preserved=True,
    rationale_code="unrelated",
)


class FakeLlm:
    """Returns the answers it was built with. Set `fail_with` to make every call fail like the real port."""

    version_tag = "fake"

    def __init__(
        self,
        *,
        claims: Sequence[ExtractedClaimDraft] = (),
        unclaimed: Sequence[str] = (),
        comparison: LlmComparisonResult = NEW_UNRELATED,
        fail_with: LlmFailureReason | None = None,
    ) -> None:
        self._claims = tuple(claims)
        self._unclaimed = tuple(unclaimed)
        self._comparison = comparison
        self._fail_with: LlmFailureReason | None = fail_with
        self.calls: list[tuple[str, int | None]] = []

    def _fail_if_set(self) -> None:
        # A new exception each time: re-raising one object grows its traceback with every raise.
        if self._fail_with is not None:
            raise LlmUnavailableError(self._fail_with, "fake")

    def extract_claims(
        self, raw_text: str, *, previous_text: str | None, scope: ScopeRef, record_id: int | None = None
    ) -> tuple[list[ExtractedClaimDraft], list[str], LlmCallMeta]:
        self.calls.append(("extract", record_id))
        self._fail_if_set()
        return list(self._claims), list(self._unclaimed), LlmCallMeta("fake", 0, 0, 0, 0.0)

    def compare_claim(
        self,
        candidate: ExtractedClaimDraft,
        existing: Sequence[ExistingKnowledgeBrief],
        *,
        scope: ScopeRef,
        record_id: int | None = None,
    ) -> tuple[LlmComparisonResult, LlmCallMeta]:
        self.calls.append(("compare", record_id))
        self._fail_if_set()
        return self._comparison, LlmCallMeta("fake", 0, 0, 0, 0.0)
