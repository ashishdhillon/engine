"""FastAPI host app that serves the MCP Streamable HTTP route next to its own routes.

The bearer middleware wraps the whole host, so the MCP route and REST routes pass the same token verifier.
Only /healthz is public.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from dure_mem.adapters.mcp.auth import BearerAuthMiddleware, TokenVerifier
from dure_mem.adapters.mcp.entry import DureMCPServer
from dure_mem.config import ServerSettings

PUBLIC_PATHS = frozenset({"/healthz"})
MCP_PATH = "/mcp"


def create_app(verifier: TokenVerifier, mcp: DureMCPServer, settings: ServerSettings | None = None) -> FastAPI:
    """mcp is a DureMCPServer, not any MCPServer: the scope, role and argument checks live in its call_tool."""
    if settings is None:
        settings = ServerSettings()
    mcp_app = mcp.streamable_http_app(
        streamable_http_path=MCP_PATH, stateless_http=True, json_response=True, host=settings.host
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        async with mcp.session_manager.run():
            yield

    # No docs or schema pages: the service is called through MCP, and these pages would only list the routes.
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)

    @app.get("/healthz")
    def healthz() -> dict[str, str]:  # pyright: ignore[reportUnusedFunction]
        return {"status": "ok"}

    # Take the MCP route itself rather than mounting the MCP app: a root mount would shadow REST routes added
    # later, and a /mcp prefix mount answers POST /mcp with a redirect. Copying only the routes drops any
    # middleware the SDK app carries, so refuse to start if it has some.
    if mcp_app.user_middleware:
        raise RuntimeError("the MCP app has middleware of its own, which copying its routes would drop")
    app.router.routes.extend(mcp_app.routes)
    app.add_middleware(BearerAuthMiddleware, verifier=verifier, public_paths=PUBLIC_PATHS)
    return app
