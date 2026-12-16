"""Solar price bands, token counts and the in-process budget."""

from datetime import UTC, datetime

import pytest

from dure_mem.errors import LlmUnavailableError
from dure_mem.infra.upstage.pricing import (
    PRICES,
    BudgetGuard,
    Reservation,
    Usage,
    cost_usd,
    price_at,
)


def test_price_band_switches_at_the_end_of_the_promotion():
    assert price_at(datetime(2026, 12, 15, 23, 59, tzinfo=UTC)).id == "solar-mini-4-5/promo-2026-12"
    assert price_at(datetime(2026, 12, 16, 0, 0, tzinfo=UTC)).id == "solar-mini-4-5/list"


def test_list_price_cost():
    assert cost_usd(PRICES[1], Usage(1_000_000, 1_000_000)) == pytest.approx(0.50)


def test_usage_cannot_hold_a_negative_count():
    with pytest.raises(ValueError):
        Usage(-1, 0)


def test_an_estimate_counts_one_token_per_prompt_character_and_takes_the_output_tokens_as_given():
    assert Usage.estimated("한글 ab", 7) == Usage(5, 7, is_estimate=True)


def test_a_reservation_over_the_cap_is_refused_and_holds_nothing():
    guard = BudgetGuard(1.0)
    with pytest.raises(LlmUnavailableError) as e, guard.reserve(1.5):
        pass
    assert e.value.reason == "budget_exceeded"
    assert guard.reserved_usd == 0


def test_a_reservation_settles_once():
    guard = BudgetGuard(None)
    with guard.reserve(1.0) as held:
        guard.settle(held, 0.5)
        with pytest.raises(RuntimeError):
            guard.settle(held, 0.5)
    assert (guard.spent_usd, guard.reserved_usd) == (0.5, 0)


def test_a_reservation_cannot_be_created_already_settled():
    with pytest.raises(TypeError):
        Reservation(1.0, settled=True)  # pyright: ignore[reportCallIssue]
