"""The 429 retry wait, a 200 whose reader raises, and plain http that skips the proxy."""

import http.server
import logging
import os
import subprocess
import sys
import threading
from collections.abc import Callable
from datetime import UTC, datetime
from typing import override

import pytest

from dure_mem.infra.upstage.transport import (
    HttpResponse,
    Unreadable,
    backoff_seconds,
    retry_wait_seconds,
    send,
)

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


def _reader_quoting_the_body(body: bytes) -> object:
    """A reader bug whose message quotes the body: int() of a body value."""
    return int(body.decode())


def _reader_with_a_typo(body: bytes) -> object:
    """A reader bug that a body cannot cause: an attribute that does not exist."""
    return getattr(body, "no_such_attribute")  # noqa: B009 - the missing attribute is the point


@pytest.mark.parametrize(
    ("reader", "error"),
    [(_reader_quoting_the_body, "ValueError"), (_reader_with_a_typo, "AttributeError")],
    ids=["value-error", "attribute-error"],
)
def test_a_reader_that_raises_gives_an_unreadable_answer_and_logs_where(
    caplog: pytest.LogCaptureFixture, reader: Callable[[bytes], object], error: str
):
    with caplog.at_level(logging.ERROR, logger="dure_mem.infra.upstage.transport"):
        outcome = send(
            lambda: HttpResponse(200, {}, b"secret-text"),
            read=reader,
            sleep=lambda _: None,
            clock=lambda: datetime(2026, 12, 20, tzinfo=UTC),
        )

    # Any exception, a reader's own bug included, is a paid 200 that could not be read; the log says where it was.
    assert outcome == Unreadable(f"envelope: {error}")
    (record,) = caplog.records
    assert error in record.getMessage()
    assert reader.__name__ in record.getMessage()
    # The exception's message can quote the body; neither it nor a traceback reaches the log.
    assert "secret-text" not in caplog.text
    assert record.exc_info is None


def _serve() -> tuple[http.server.HTTPServer, list[str | None]]:
    """A local server that answers every POST with 200, and the Authorization header of each request it got."""
    seen: list[str | None] = []

    class Recording(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            _ = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            seen.append(self.headers.get("Authorization"))
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.end_headers()

        @override
        def log_message(self, format: str, *args: object) -> None:
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Recording)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, seen


def test_plain_http_to_a_loopback_host_does_not_go_through_a_proxy():
    """The opener reads http_proxy when the module is imported, so the call runs in a process started with it set."""
    (api, api_seen), (proxy, proxy_seen) = _serve(), _serve()
    try:
        env = {k: v for k, v in os.environ.items() if k.lower() not in {"http_proxy", "no_proxy", "all_proxy"}}
        env["http_proxy"] = f"http://127.0.0.1:{proxy.server_port}"
        script = (
            "from dure_mem.infra.upstage.transport import urllib_transport\n"
            f"r = urllib_transport('http://127.0.0.1:{api.server_port}/v1/embeddings',"
            " {'Authorization': 'Bearer k'}, b'{}', 5.0)\n"
            "print(r.status)"
        )
        done = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=True)
    finally:
        for server in (api, proxy):
            server.shutdown()
            server.server_close()

    assert done.stdout.strip() == "200"
    assert api_seen == ["Bearer k"]
    assert proxy_seen == []
