"""The bearer check awaited on the event loop: the same token lookup, checks, responses and log lines as
TokenVerifier and BearerAuthMiddleware, without the worker thread the sync middleware runs the lookup in."""

from collections.abc import Callable, Sequence
from datetime import UTC, datetime

import psycopg
from psycopg.rows import dict_row
from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from dure_mem.adapters.mcp.auth import AuthFailure, BearerAuthMiddleware, TokenVerifier, security_log
from dure_mem.domain.models import CallerPrincipal
from dure_mem.domain.principals import PrincipalRecord
from dure_mem.domain.tokens import IssuedToken
from dure_mem.infra.postgres.session import Row, store_error
from scripts.bench_concurrency.async_path.store import AsyncPool, put_back
from scripts.bench_concurrency.probes import REQUEST_ID, Probes
from scripts.bench_concurrency.server import FIND_TOKEN, token_record


class AsyncTokenVerifier:
    """TokenVerifier.verify with the lookup awaited: one pooled connection, one query for the token and its
    principal, then the same revocation, expiry and principal checks and the same caller."""

    def __init__(
        self, pool: AsyncPool, probes: Probes, *, clock: Callable[[], datetime] = lambda: datetime.now(UTC)
    ) -> None:
        self._pool = pool
        self._probes = probes
        self._clock = clock

    async def verify(self, authorization: Sequence[str]) -> CallerPrincipal:
        request_id = REQUEST_ID.get()
        self._probes.events.mark(request_id, "auth_start")
        try:
            return await self._verify(authorization)
        finally:
            self._probes.events.mark(request_id, "auth_end")

    async def _verify(self, authorization: Sequence[str]) -> CallerPrincipal:
        digest = IssuedToken.digest_of(TokenVerifier._bearer_token(authorization))  # pyright: ignore[reportPrivateUsage]
        row = await self._find(digest)
        if row is None:
            raise AuthFailure("TOKEN_INVALID")
        record = token_record(row)
        if record.revoked_at is not None:
            raise AuthFailure("TOKEN_REVOKED", record.token_id)
        if record.expires_at is not None and (record.expires_at.tzinfo is None or record.expires_at <= self._clock()):
            raise AuthFailure("TOKEN_INVALID", record.token_id)
        if row["team_id"] is None:
            raise AuthFailure("TOKEN_INVALID", record.token_id)
        principal = PrincipalRecord(row["principal_id"], row["team_id"], row["role"])
        return CallerPrincipal(
            org_id=record.org_id,
            principal_id=record.principal_id,
            team_id=principal.team_id,
            role=principal.role,
            token_kind=record.kind,
            scopes=record.scopes,
        )

    async def _find(self, digest: bytes) -> Row | None:
        try:
            conn = await self._pool.getconn()
        except psycopg.Error as e:
            raise store_error(e, broken=False, writing=False) from e
        try:
            async with conn.cursor(row_factory=dict_row) as cur:
                _ = await cur.execute(FIND_TOKEN, {"token_hash": digest})
                row = await cur.fetchone()
            await conn.commit()  # as the sync pool.connection() block does on exit
            return row
        except psycopg.Error as e:
            raise store_error(e, broken=conn.broken, writing=False) from e
        finally:
            await put_back(self._pool, conn)


class AsyncBearerAuthMiddleware:
    """BearerAuthMiddleware with the token check awaited. Refusals answer and log as the sync middleware does."""

    def __init__(self, app: ASGIApp, verifier: AsyncTokenVerifier, public_paths: frozenset[str]) -> None:
        self.app = app
        self.verifier = verifier
        self.public_paths = public_paths

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return
        if scope["type"] == "http" and scope["path"] not in self.public_paths:
            authorization = Headers(scope=scope).getlist("authorization")
            try:
                caller = await self.verifier.verify(authorization)
            except AuthFailure as e:
                await BearerAuthMiddleware._reject(e, scope, receive, send)  # pyright: ignore[reportPrivateUsage]
                return
            except Exception as e:  # noqa: BLE001 - as the sync middleware: any store failure refuses the request
                await internal_error(e, scope, receive, send)
                return
            scope.setdefault("state", {})["caller"] = caller
        await self.app(scope, receive, send)


async def internal_error(error: Exception, scope: Scope, receive: Receive, send: Send) -> None:
    """The sync middleware's answer to a failed token store on main: 500, with the traceback in the server log."""
    security_log.error("auth check failed: path=%r", scope["path"], exc_info=error)
    await JSONResponse({"error": "internal"}, status_code=500)(scope, receive, send)
