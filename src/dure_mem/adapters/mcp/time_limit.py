"""A time limit on each HTTP request, so a request cannot hold its connection and the proxy's slot without bound.

The limit cancels the request's awaits. Work the request runs in a worker thread (the token store, the audit
writer, sync tools) cannot be interrupted: the cancellation lands when that thread returns, and the database
statement timeout and the LLM request timeout bound how long that is. The reverse proxy's read timeout, set above
this limit, is the outer bound.

Cancelling does not undo what already ran. A write committed before the limit stays committed even though the
caller gets 504.
"""

from __future__ import annotations

import logging

import anyio
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

http_log = logging.getLogger("dure_mem.http")


class RequestTimeLimitMiddleware:
    """Answers 504 to an HTTP request whose response has not started within limit_s seconds."""

    def __init__(self, app: ASGIApp, limit_s: float) -> None:
        self.app = app
        self.limit_s = limit_s

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        response_started = False

        async def tracking_send(message: Message) -> None:
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        with anyio.move_on_after(self.limit_s) as limit:
            await self.app(scope, receive, tracking_send)
        if not limit.cancelled_caught:
            return
        # The path is decoded client input, so %r keeps a newline in it from forging a log line.
        http_log.warning("request time limit reached: limit_s=%s path=%r", self.limit_s, scope["path"])
        if response_started:
            # A second status line cannot follow the first. Returning leaves the response unfinished, so the server
            # closes the connection and the client cannot take a cut-off body for a whole one.
            return
        await JSONResponse({"error": "timeout"}, status_code=504)(scope, receive, send)
