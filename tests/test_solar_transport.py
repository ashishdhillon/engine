"""The 429 retry wait."""

from datetime import UTC, datetime

import pytest

from dure_mem.infra.upstage.transport import backoff_seconds, retry_wait_seconds

NOW = datetime(2026, 12, 12, 3, 0, tzinfo=UTC)
EPOCH = int(NOW.timestamp())


@pytest.mark.parametrize(
    ("headers", "expected"),
    [
        ({"x-upstage-ratelimit-retry-after-requests": str(EPOCH + 7)}, 7.0),
        ({"X-Upstage-RateLimit-Retry-After-Tokens": str(EPOCH - 3)}, 0.0),
        ({"X-Upstage-RateLimit-Retry-After-Tokens": "soon"}, None),
        ({"X-Upstage-RateLimit-Retry-After-Tokens": "nan"}, None),
        ({"X-Other": str(EPOCH + 9)}, None),
    ],
    ids=["future", "past", "not-a-number", "nan", "other-header"],
)
def test_retry_header_is_a_unix_timestamp(headers: dict[str, str], expected: float | None):
    assert retry_wait_seconds(headers, NOW) == expected


@pytest.mark.parametrize(
    ("headers", "attempt", "expected"),
    [
        ({}, 0, 1.0),
        ({}, 2, 4.0),
        ({"X-Upstage-RateLimit-Retry-After-Tokens": str(EPOCH + 5)}, 0, 5.0),
        ({"X-Upstage-RateLimit-Retry-After-Tokens": str(EPOCH + 1)}, 2, 4.0),
        ({"X-Upstage-RateLimit-Retry-After-Tokens": str(EPOCH + 3 * 3600)}, 0, 60.0),
    ],
    ids=["no-header-first", "no-header-third", "header-later", "backoff-later", "clamped"],
)
def test_the_wait_after_a_429_is_the_later_of_backoff_and_header_clamped_to_a_minute(
    headers: dict[str, str], attempt: int, expected: float
):
    assert backoff_seconds(headers, attempt, NOW) == expected
