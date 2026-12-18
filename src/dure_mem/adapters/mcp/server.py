"""FastAPI host app that serves the MCP Streamable HTTP route next to its own routes.

The bearer middleware wraps the whole host, so the MCP route and REST routes pass the same token verifier.
Only /healthz is public. The time limit wraps the bearer check too, so a slow token lookup counts against it.
The MCP route checks its own Host and Origin headers and body size, from the same settings.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from mcp.server.transport_security import TransportSecuritySettings

from dure_mem.adapters.mcp.auth import BearerAuthMiddleware, TokenVerifier
from dure_mem.adapters.mcp.entry import DureMCPServer
from dure_mem.adapters.mcp.time_limit import RequestTimeLimitMiddleware
from dure_mem.config import ServerSettings

PUBLIC_PATHS = frozenset({"/healthz"})
MCP_PATH = "/mcp"


def create_app(verifier: TokenVerifier, mcp: DureMCPServer, settings: ServerSettings | None = None) -> FastAPI:
    """mcp is a DureMCPServer, not any MCPServer: the scope, role and argument checks live in its call_tool."""
    if settings is None:
        settings = ServerSettings()
    mcp_app = mcp.streamable_http_app(
        streamable_http_path=MCP_PATH,
        stateless_http=True,
        json_response=True,
        host=settings.host,
        transport_security=_transport_security(settings),
        max_request_body_size=settings.max_request_body_bytes,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncGenerator[None]:
        async with mcp.session_manager.run():
            yield

    # No docs or schema pages: the service is called through MCP, and these pages would only list the routes.
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    # Take the MCP route itself rather than mounting the MCP app: a root mount would shadow REST routes added
    # later, and a /mcp prefix mount answers POST /mcp with a redirect. Copying only the routes drops any
    # middleware the SDK app carries, so refuse to start if it has some.
    if mcp_app.user_middleware:
        raise RuntimeError("the MCP app has middleware of its own, which copying its routes would drop")
    app.router.routes.extend(mcp_app.routes)
    app.add_middleware(BearerAuthMiddleware, verifier=verifier, public_paths=PUBLIC_PATHS)
    app.add_middleware(RequestTimeLimitMiddleware, limit_s=settings.request_time_limit_s)  # added last: outermost
    return app


def _transport_security(settings: ServerSettings) -> TransportSecuritySettings | None:
    """None keeps the SDK's own check, which on the loopback bind accepts only loopback Host and Origin headers.
    Behind a reverse proxy the Host header is the deployment name, so the deployment's values replace the loopback
    ones rather than join them: a request that did not come through the proxy has no reason to reach the route."""
    if not settings.allowed_hosts:
        return None
    return TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=list(settings.allowed_hosts),
        allowed_origins=list(settings.allowed_origins),
    )
