"""What an Upstage call costs: the price bands, the token counts of a call and the in-process budget."""

from __future__ import annotations

import logging
import threading
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Self

from dure_mem.config import LLM_BUDGET_ENV
from dure_mem.errors import LlmUnavailableError

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class PriceBand:
    """USD per 1M tokens over [start, end). None means open-ended."""

    id: str
    start: datetime | None
    end: datetime | None
    input_per_m: float
    output_per_m: float
    cached_input_per_m: float


PROMO_END = datetime(2026, 12, 16, tzinfo=UTC)  # the promotional price applies to calls before this instant
PRICES: tuple[PriceBand, ...] = (
    PriceBand("solar-mini-4-5/promo-2026-12", None, PROMO_END, 0.01, 0.04, 0.001),
    # The provider's price page may show a different list price once the promotion ends; check it then.
    PriceBand("solar-mini-4-5/list", PROMO_END, None, 0.10, 0.40, 0.01),
)


# A reported chat count above this is treated as unusable (see reported_count). It is far past what one chat call
# can use, and low enough that one bad answer charges well under a dollar against the cap.
CHAT_MAX_REPORTED_TOKENS = 1_000_000

# The embedding models bill input tokens only, and query and passage at the same price.
EMBED_PRICES: tuple[PriceBand, ...] = (PriceBand("solar-embedding-2/list", None, None, 0.02, 0.0, 0.0),)


def price_at(at: datetime, prices: tuple[PriceBand, ...] | None = None) -> PriceBand:
    """The band that covers at, from prices, or from the chat model's PRICES when prices is None. PRICES is read at
    call time, not bound as a default, so a test that replaces it is seen."""
    for band in PRICES if prices is None else prices:
        if (band.start is None or band.start <= at) and (band.end is None or at < band.end):
            return band
    raise LookupError(f"no price band covers {at.isoformat()}")


@dataclass(frozen=True)
class Usage:
    """Token counts of one call. A count read from the response or estimated; never negative."""

    input_tokens: int
    output_tokens: int
    cached_tokens: int = 0
    is_estimate: bool = False

    def __post_init__(self) -> None:
        if min(self.input_tokens, self.output_tokens, self.cached_tokens) < 0:
            raise ValueError(f"negative token count: {self}")

    @classmethod
    def estimated(cls, prompt: str, output_tokens: int) -> Self:
        """One input token per prompt character. A guess, not a bound: it runs high for English and near even for
        Korean, but emoji and chat-template tokens can go past it, so the actual cost can exceed a reservation made
        from it."""
        return cls(len(prompt), output_tokens, is_estimate=True)

    @classmethod
    def reported(cls, usage: object) -> Self | None:
        """The response's `usage` block, or None when it is missing or any count is not reported_count's.

        A cached count that is missing or null is 0: the prompt and completion counts are still the bill. Only a cached
        count that is present and not a token count makes the block unusable.
        """
        raw: tuple[object, object, object]
        match usage:
            case {
                "prompt_tokens": object() as p,
                "completion_tokens": object() as c,
                "prompt_tokens_details": {"cached_tokens": object() as k},
            }:
                raw = (p, c, 0 if k is None else k)
            case {"prompt_tokens": object() as p, "completion_tokens": object() as c}:
                raw = (p, c, 0)
            case _:
                return None
        prompt, completion, cached = (reported_count(n, CHAT_MAX_REPORTED_TOKENS) for n in raw)
        if prompt is None or completion is None or cached is None:
            return None
        return cls(prompt, completion, cached)


def reported_count(value: object, max_tokens: int) -> int | None:
    """value as a token count the provider reported, or None when it is not an int within 0..max_tokens.

    A count past what one request can hold is a bad answer, not a bill: charged as it stands, it would hold the shared
    budget past its cap and stop every later call until restart, and past 2**31 - 1 it no longer fits the ledger's
    int4 column. The call is then charged its estimate. The bound also keeps the count within a float.
    """
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= max_tokens:
        return None
    return value


def cost_usd(band: PriceBand, usage: Usage) -> float:
    uncached = max(usage.input_tokens - usage.cached_tokens, 0)
    return (
        uncached * band.input_per_m
        + usage.cached_tokens * band.cached_input_per_m
        + usage.output_tokens * band.output_per_m
    ) / 1_000_000


@dataclass
class Reservation:
    """One call's hold on the budget. BudgetGuard.settle() swaps it for the actual cost; otherwise exit releases it."""

    estimate_usd: float
    settled: bool = field(default=False, init=False)


class BudgetGuard:
    """Keeps spent plus in-flight reservations within the cap. One instance per process; nothing is persisted."""

    def __init__(self, cap_usd: float | None) -> None:
        """cap_usd comes from LlmSettings, which refuses a cap that is not a finite number >= 0."""
        if cap_usd is None:
            # Logged here, not where the setting is read, so settings built in code without a cap say so too.
            log.warning("%s is not set: LLM calls have no cost cap (development only)", LLM_BUDGET_ENV)
        self._cap_usd = cap_usd
        self._spent = 0.0
        self._reserved = 0.0
        self._lock = threading.Lock()

    @property
    def cap_usd(self) -> float | None:
        return self._cap_usd

    @property
    def spent_usd(self) -> float:
        return self._spent

    @property
    def reserved_usd(self) -> float:
        return self._reserved

    @contextmanager
    def reserve(self, estimate_usd: float) -> Generator[Reservation]:
        """Calls in flight hold their estimate, so concurrent calls cannot each pass the check and overshoot together.

        On exit the estimate is released, unless settle() already swapped it for the actual cost.
        """
        with self._lock:
            committed = self._spent + self._reserved
            if self._cap_usd is not None and committed + estimate_usd > self._cap_usd:
                raise LlmUnavailableError(
                    "budget_exceeded",
                    f"committed {committed:.6f} + estimate {estimate_usd:.6f} > cap {self._cap_usd:.6f} USD",
                )
            self._reserved += estimate_usd
        held = Reservation(estimate_usd)
        try:
            yield held
        finally:
            with self._lock:
                if not held.settled:
                    self._reserved -= estimate_usd

    def settle(self, held: Reservation, actual_usd: float) -> None:
        """Swap the reservation for the actual cost under one lock, so the call never counts twice."""
        with self._lock:
            if held.settled:
                raise RuntimeError("reservation already settled")
            held.settled = True
            self._reserved -= held.estimate_usd
            self._spent += actual_usd
