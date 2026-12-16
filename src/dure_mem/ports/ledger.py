"""Usage ledger port: one row per paid model call, written by whoever implements the sink."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from dure_mem.domain.models import ScopeType

# The same values as the purpose CHECK on llm_usage_ledger.
LedgerPurpose = Literal["extract", "judge", "embed"]


@dataclass(frozen=True)
class LedgerRow:
    """One llm_usage_ledger row. call_id and created_at are filled by Postgres.

    The prompt itself is never stored, only its keyed hash, so the row can outlive the deleted source.
    """

    org_id: str
    scope_type: ScopeType
    owner_id: str
    record_id: int | None
    model: str
    purpose: LedgerPurpose
    input_tokens: int
    output_tokens: int
    cached_tokens: int
    estimated_usd: float
    usd_is_estimate: bool
    price_table_id: str
    prompt_hmac: bytes


# Stores one row. A model adapter calls it once per paid call.
LedgerSink = Callable[[LedgerRow], None]
