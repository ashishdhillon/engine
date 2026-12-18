"""A time limit on each HTTP request, so a caller does not wait, and hold its connection and the proxy's slot,
without bound.

The limit ends the wait, not the work:
- An MCP tool runs in the MCP session's own task group, outside the request. At the limit the caller gets 504 at
  once. An async tool is cancelled at its next await. A sync tool keeps running in its worker thread to its end,
  holding its database connection, and what it writes still commits.
- The bearer check runs inside the request, in a worker thread. A slow token lookup cannot be interrupted, so its
  504 is sent when the lookup returns. The database statement timeout bounds that.

So a 504 does not mean nothing happened. A client must not send a write again after a 504 without first reading
whether the first one took effect.
"""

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
