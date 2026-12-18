"""The HTTP side of an Upstage call: the POST, the waits after a 429, and what the send came to.

send() classifies the outcome (never arrived, lost after sending, rate limited, an error status, an unreadable 200, an
answer); the caller passes the reader for its endpoint's 200 body and decides what each outcome costs.
"""

from __future__ import annotations

import http.client
import json
import logging
import math
import socket
import traceback
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from http import HTTPStatus
from http.client import HTTPMessage
from typing import IO, Protocol, override

from dure_mem.infra.upstage.pricing import Usage

log = logging.getLogger(__name__)

# A 429 is retried this many times after the first send, so a call sends at most four requests.
MAX_RETRIES = 3
BACKOFF_BASE_SECONDS = 1.0
# A server-given retry time is clamped to this, so one call cannot hold its slot and reservation for hours.
MAX_RETRY_WAIT_SECONDS = 60.0
RETRY_AFTER_HEADER_PREFIX = "x-upstage-ratelimit-retry-after"


@dataclass(frozen=True)
class HttpResponse:
    status: int
    headers: Mapping[str, str]
    body: bytes


class Transport(Protocol):
    """Raises urllib.error.URLError, or a bare ConnectionRefusedError or socket.gaierror, for a failure while it
    connects or writes the request, as urllib does; the adapter classifies that as a request that never arrived
    whole. Any other OSError or http.client.HTTPException is classified as a request that may have arrived and been
    billed. So is an HTTPError, which carries a response; return an HTTP error status as an HttpResponse instead of
    raising it."""

    def __call__(self, url: str, headers: Mapping[str, str], body: bytes, timeout: float) -> HttpResponse: ...


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """urlopen follows 301/302/303 and resends the Authorization header to the new host. Returning None makes
    urllib raise HTTPError with the 3xx code instead, so the call fails as llm_error and the key stays put."""

    @override
    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: HTTPMessage,
        newurl: str,
    ) -> urllib.request.Request | None:
        return None


# urllib rather than http.client: urllib reads HTTPS_PROXY, and a team server may reach the API only through a
# proxy. urllib also follows redirects on its own, which is why _NoRedirect is needed.
_OPENER = urllib.request.build_opener(_NoRedirect)
# Plain http only ever goes to a loopback test server (check_endpoint), and through a proxy the key would reach the
# proxy unencrypted, so it goes direct whatever http_proxy says.
_DIRECT_OPENER = urllib.request.build_opener(_NoRedirect, urllib.request.ProxyHandler({}))


def urllib_transport(url: str, headers: Mapping[str, str], body: bytes, timeout: float) -> HttpResponse:
    req = urllib.request.Request(url, body, dict(headers), method="POST")
    opener = _DIRECT_OPENER if req.type == "http" else _OPENER
    try:
        with opener.open(req, timeout=timeout) as resp:
            return HttpResponse(resp.status, dict(resp.headers.items()), resp.read())
    except urllib.error.HTTPError as e:
        with e:  # an HTTPError holds the response's socket until it is closed
            return HttpResponse(e.code, dict(e.headers.items()), e.read())


def _finite_float(value: str) -> float | None:
    try:
        number = float(value)
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def retry_wait_seconds(headers: Mapping[str, str], now: datetime) -> float | None:
    """Seconds until the latest X-Upstage-RateLimit-Retry-After-* time, or None when there is none.

    The values are Unix timestamps in seconds, not durations (https://console.upstage.ai/docs/guides/rate-limits).
    Only the exceeded category's header is sent on a 429; Reset-* headers are window ends, not retry times.
    """
    times = (
        _finite_float(value) for name, value in headers.items() if name.lower().startswith(RETRY_AFTER_HEADER_PREFIX)
    )
    return max((max(at - now.timestamp(), 0.0) for at in times if at is not None), default=None)


def backoff_seconds(headers: Mapping[str, str], attempt: int, now: datetime) -> float:
    """How long to wait after the 429 that answered send number `attempt`, counted from 0.

    The header can be in the past (clock skew) or missing, so the exponential backoff is the floor either way.
    """
    backoff = BACKOFF_BASE_SECONDS * 2.0**attempt
    header_wait = retry_wait_seconds(headers, now)
    return backoff if header_wait is None else min(max(header_wait, backoff), MAX_RETRY_WAIT_SECONDS)


# What a send came to. The caller decides the charge for each one.


@dataclass(frozen=True)
class NeverSent:
    """The request never arrived whole (see _never_sent), so it is treated as not billed."""

    cause: Exception


@dataclass(frozen=True)
class SentAndLost:
    """The request may have reached the provider, but no response came back."""

    cause: Exception


@dataclass(frozen=True)
class RateLimited:
    """Still a 429 once the retries have run out. Not billed."""


@dataclass(frozen=True)
class ErrorStatus:
    """A status other than 200 and 429. The provider does not bill these."""

    status: int
    body: bytes


@dataclass(frozen=True)
class Unreadable:
    """A 200 whose envelope cannot be read. It was still paid for."""

    problem: str


@dataclass(frozen=True)
class Answered:
    """A 200 with a readable chat completion envelope."""

    content: str
    finish_reason: object
    model_id: str | None
    usage: Usage | None  # None when the response has no usable usage block


# T is what the endpoint's reader makes of a readable 200, such as Answered for a chat completion.
type Outcome[T] = NeverSent | SentAndLost | RateLimited | ErrorStatus | Unreadable | T


def send[T](
    post: Callable[[], HttpResponse],
    *,
    read: Callable[[bytes], T | Unreadable],
    sleep: Callable[[float], None],
    clock: Callable[[], datetime],
) -> Outcome[T]:
    """Sends a request with post, retrying a 429 up to MAX_RETRIES times, and says what it came to. read turns the
    body of a 200 into the endpoint's answer, or Unreadable."""
    try:
        resp = _post_until_not_limited(post, sleep, clock)
    except (OSError, http.client.HTTPException) as e:
        return NeverSent(e) if _never_sent(e) else SentAndLost(e)
    match resp.status:
        case HTTPStatus.OK:
            return _read_or_unreadable(read, resp.body)
        case HTTPStatus.TOO_MANY_REQUESTS:
            return RateLimited()
        case status:
            return ErrorStatus(status, resp.body)


def _read_or_unreadable[T](read: Callable[[bytes], T | Unreadable], body: bytes) -> T | Unreadable:
    """read(body), with any exception it raises turned into Unreadable, so a body no reader foresaw, such as JSON
    nested deep enough to raise RecursionError, still fails as a paid, unreadable 200 and not past the port.

    A bug in a reader lands here too and would look like a provider fault, so where the exception was raised is
    logged at ERROR. Its message is not: it can quote the body, as int() does with a bad literal.
    """
    try:
        return read(body)
    except Exception as e:  # noqa: BLE001 - any failure to read a paid 200 is an unreadable answer
        log.error("A 200 reader raised %s at %s", type(e).__name__, _raised_at(e))
        return Unreadable(f"envelope: {type(e).__name__}")


def _raised_at(e: BaseException) -> str:
    """The innermost frames of e's traceback as file:line in function, without e's message or any local value."""
    frames = traceback.extract_tb(e.__traceback__)[-_LOGGED_FRAMES:]
    return " <- ".join(f"{f.filename.rsplit('/', 1)[-1]}:{f.lineno} in {f.name}" for f in reversed(frames))


# A RecursionError's traceback is a thousand frames of the same function; the last few say where.
_LOGGED_FRAMES = 3


def _post_until_not_limited(
    post: Callable[[], HttpResponse], sleep: Callable[[float], None], clock: Callable[[], datetime]
) -> HttpResponse:
    """The first response that is not a 429, or the last 429 once MAX_RETRIES retries have run out."""
    resp = post()
    for attempt in range(MAX_RETRIES):
        if resp.status != HTTPStatus.TOO_MANY_REQUESTS:
            break
        sleep(backoff_seconds(resp.headers, attempt, clock()))
        resp = post()
    return resp


def read_chat_200(body: bytes) -> Answered | Unreadable:
    """The reader for a chat completion's 200 body."""
    try:
        out = json.loads(body)
    except ValueError as e:
        return Unreadable(f"envelope: {e}")
    match out:
        case {"choices": [{"message": {"content": str() | None as content}} as choice, *_]}:
            model_id = out.get("model")
            return Answered(
                content=content or "",
                finish_reason=choice.get("finish_reason"),
                model_id=model_id if isinstance(model_id, str) and model_id else None,
                usage=Usage.reported(out.get("usage")),
            )
        case _:
            return Unreadable("envelope: no choices[0].message.content string")


def _never_sent(e: Exception) -> bool:
    """True when the failure is classified as a request that never arrived whole, so the call is treated as not
    billed.

    urllib wraps every failure while it connects or writes the request (refused, DNS, connect timeout, TLS, an
    unreachable network, a broken pipe mid-body) in URLError, whatever the reason, and every such URLError is
    classified as never arrived whole. That does not show how far the send got: a reset while writing the last bytes
    may still reach the provider and be billed, so the rule leans toward under-billing. A failure while urllib waits
    for or reads the response is not wrapped and is classified as possibly billed. The bare refusal and DNS errors
    cover transports that do not wrap. HTTPError is a URLError that carries a response, so the request arrived.
    """
    if isinstance(e, urllib.error.HTTPError):
        return False
    return isinstance(e, urllib.error.URLError | ConnectionRefusedError | socket.gaierror)
