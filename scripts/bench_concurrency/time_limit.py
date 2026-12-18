"""A copy of RequestTimeLimitMiddleware from PR #67 (adapters/mcp/time_limit.py), which main does not have yet, so
the bench app has the same outer layer as dure-serve. Replace the import with the engine's once #67 is merged.

At the limit the caller gets 504 at once. A sync tool keeps running in its worker thread to its end, holding what
it holds, and what it writes still commits.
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
        http_log.warning("request time limit reached: limit_s=%s path=%r", self.limit_s, scope["path"])
        if response_started:
            return
        await JSONResponse({"error": "timeout"}, status_code=504)(scope, receive, send)
