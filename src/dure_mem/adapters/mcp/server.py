"""FastAPI host app that serves the MCP Streamable HTTP route next to its own routes, and dure-serve, the command
that wires it to Postgres and runs it.

The bearer middleware wraps the whole host, so the MCP route and REST routes pass the same token verifier.
Only /healthz is public. The time limit wraps the bearer check too, so a slow token lookup counts against it.
The MCP route checks its own Host and Origin headers and body size, from the same settings.
"""

import argparse
import logging
import sys
from collections.abc import AsyncGenerator, Sequence
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, Response
from mcp.server.transport_security import TransportSecuritySettings

from dure_mem.adapters.mcp.auth import BearerAuthMiddleware, TokenVerifier
from dure_mem.adapters.mcp.entry import DureMCPServer
from dure_mem.adapters.mcp.time_limit import RequestTimeLimitMiddleware
from dure_mem.config import APP_URL_ENV, DbSettings, PoolSettings, ServerSettings
from dure_mem.errors import DbConnectError, DbRoleError
from dure_mem.infra.postgres.entry_audit import PgEntryAudit
from dure_mem.infra.postgres.pool import Pool, open_pool
from dure_mem.infra.postgres.role_check import verify_pool_role
from dure_mem.infra.postgres.token_store import PgTokenStore
from dure_mem.infra.postgres.uow import PgStore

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
    # The server is stateless and has nothing to push, so it opens no event stream. 405 is the answer the MCP
    # transport defines for that; a client that got a stream instead would hold it open until the time limit cut
    # it, and open it again. This route comes before the MCP route, so it answers GET first.
    @app.get(MCP_PATH, include_in_schema=False)
    def no_event_stream() -> Response:
        return Response(status_code=405, headers={"Allow": "POST"})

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


EXIT_SETUP = 2  # also argparse's own status for a usage error
# The database could not be reached, or the role check could not run. Unlike EXIT_SETUP, starting again later can
# succeed, as when the engine starts before the database after a reboot, so a service manager may restart on it.
EXIT_DB_UNAVAILABLE = 3

_DESCRIPTION = f"""Serve the engine over MCP Streamable HTTP, in one process, on 127.0.0.1 and DURE_PORT.

environment:
  {APP_URL_ENV}  the dure_app role's connection string (required)
  DURE_PORT, DURE_ALLOWED_HOSTS, DURE_ALLOWED_ORIGINS, DURE_MAX_REQUEST_BODY_BYTES, DURE_REQUEST_TIME_LIMIT_S
    see docs/operations/team-deployment.md

exit status:
  0  stopped
  {EXIT_SETUP}  usage error, a missing or invalid setting, or a role that is not dure_app; starting again does not help
  {EXIT_DB_UNAVAILABLE}  the database could not be reached, or the role check could not run; starting again later may
     succeed
"""


def main(argv: Sequence[str] | None = None) -> int:
    """dure-serve. It is not a subcommand of the dure operator commands: those run with the migration role, and the
    serving process must never hold that role's credentials."""
    parser = argparse.ArgumentParser(
        prog="dure-serve", description=_DESCRIPTION, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    _ = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        settings = ServerSettings.from_env()
        db = DbSettings.from_env()
        pool_settings = PoolSettings()
    except ValueError as e:
        print(f"dure-serve: {e}", file=sys.stderr)
        return EXIT_SETUP
    try:
        pool = open_pool(db.app.text, pool_settings)
    except DbConnectError as e:
        print(f"dure-serve: {e}", file=sys.stderr)
        return EXIT_DB_UNAVAILABLE
    try:
        try:
            verify_pool_role(pool, db.app.redacted())
        except DbRoleError as e:
            print(f"dure-serve: {e}", file=sys.stderr)
            return EXIT_SETUP
        except DbConnectError as e:
            print(f"dure-serve: {e}", file=sys.stderr)
            return EXIT_DB_UNAVAILABLE
        # One process. The LLM adapter keeps the cost budget and the per-key concurrency slots in process memory,
        # so a second worker would double the budget cap and the per-key call limit, and each process would open
        # its own pool. uvicorn starts worker processes only from an import string, so it gets the app object, and
        # no worker option exists. Restarts are the host's job (systemd, a container restart policy).
        # workers=1 because, without it, uvicorn reads WEB_CONCURRENCY, which some platforms set.
        # The proxy keeps the access log; uvicorn's would show query strings. No proxy headers are trusted:
        # identity comes from the token, and the proxy sends none.
        uvicorn.run(
            build_app(pool, pool_settings, settings),
            host=settings.host,
            port=settings.port,
            access_log=False,
            proxy_headers=False,
            server_header=False,
            workers=1,
        )
    finally:
        pool.close()
    return 0


def build_app(pool: Pool, pool_settings: PoolSettings, settings: ServerSettings) -> FastAPI:
    """The app on the Postgres token store and audit log, sharing one pool."""
    store = PgStore(pool, transaction_timeout_s=pool_settings.transaction_timeout_s)
    return create_app(TokenVerifier(PgTokenStore(pool)), DureMCPServer(PgEntryAudit(store)), settings)
