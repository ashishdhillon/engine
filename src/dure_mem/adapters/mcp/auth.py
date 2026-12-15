"""Bearer token verification for every HTTP route except the public ones.

Identity comes only from the token: its digest finds the api_tokens row (org, principal, kind, scopes), and
team and role come from the server's principals registry. Client-sent team or role headers, tool arguments
and clientInfo are never read here.

The check runs as ASGI middleware around the whole host app rather than as a FastAPI dependency, so the MCP
route, which the host takes over from the SDK's own app, passes the same verifier as any REST route.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from typing import Literal

import anyio.to_thread
from starlette.datastructures import Headers
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from dure_mem.domain.models import CallerPrincipal
from dure_mem.domain.tokens import IssuedToken
from dure_mem.ports.tokens import TokenStore

# Reasons go to this logger only; the caller always gets the same generic 401.
security_log = logging.getLogger("dure_mem.security")

AuthReason = Literal["TOKEN_MISSING", "TOKEN_INVALID", "TOKEN_REVOKED"]

MAX_TOKEN_LENGTH = 512  # far above an issued token; stops hashing arbitrarily large header values


class AuthFailure(Exception):
    def __init__(self, reason: AuthReason, token_id: str | None = None) -> None:
        super().__init__(reason)
        self.reason: AuthReason = reason
        self.token_id: str | None = token_id  # an id, never token text, so it is safe to log


class TokenVerifier:
    def __init__(self, store: TokenStore, *, clock: Callable[[], datetime] = lambda: datetime.now(UTC)) -> None:
        self.store = store
        self.clock = clock

    def verify(self, authorization: Sequence[str]) -> CallerPrincipal:
        """authorization: every Authorization header value on the request. Raises AuthFailure.

        Revocation and expiry are read from the store on every request, so a revoked token fails from the next
        request on.
        """
        row = self.store.find_token(IssuedToken.digest_of(self._bearer_token(authorization)))
        if row is None:
            raise AuthFailure("TOKEN_INVALID")
        if row.revoked_at is not None:
            raise AuthFailure("TOKEN_REVOKED", row.token_id)
        # Expiry counts as an invalid token. An expiry with no time zone cannot be compared, so it fails closed.
        if row.expires_at is not None and (row.expires_at.tzinfo is None or row.expires_at <= self.clock()):
            raise AuthFailure("TOKEN_INVALID", row.token_id)
        principal = self.store.find_principal(row.org_id, row.principal_id)
        if principal is None:  # the api_tokens -> principals foreign key should make this impossible
            raise AuthFailure("TOKEN_INVALID", row.token_id)
        return CallerPrincipal(
            org_id=row.org_id,
            principal_id=row.principal_id,
            team_id=principal.team_id,
            role=principal.role,
            token_kind=row.kind,
            scopes=row.scopes,
        )

    @staticmethod
    def _bearer_token(authorization: Sequence[str]) -> str:
        """The token text of the request's single Bearer header. Raises AuthFailure.

        A token with whitespace inside is not checked here: it misses in the digest lookup and fails there.
        """
        match authorization:
            case [header]:
                pass
            case []:
                raise AuthFailure("TOKEN_MISSING")
            case _:
                raise AuthFailure("TOKEN_INVALID")  # more than one Authorization header
        scheme, _, token = header.strip().partition(" ")
        if scheme.lower() != "bearer":
            raise AuthFailure("TOKEN_MISSING")
        token = token.strip()
        if not token or len(token) > MAX_TOKEN_LENGTH:
            raise AuthFailure("TOKEN_INVALID")
        return token


class BearerAuthMiddleware:
    """Rejects every HTTP request outside public_paths with a generic 401 before any route or tool runs."""

    def __init__(self, app: ASGIApp, verifier: TokenVerifier, public_paths: frozenset[str]) -> None:
        self.app = app
        self.verifier = verifier
        self.public_paths = public_paths

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "websocket":
            # No route takes a websocket, so the handshake is refused rather than passed on unchecked. A
            # websocket route needs its own token check, decided together with the route.
            await send({"type": "websocket.close", "code": 1008})
            return
        if scope["type"] == "http" and scope["path"] not in self.public_paths:
            authorization = Headers(scope=scope).getlist("authorization")
            try:
                # The store port is sync and may block (a database driver), so it runs in a worker thread and
                # never stalls the event loop for other requests.
                caller = await anyio.to_thread.run_sync(self.verifier.verify, authorization)
            except AuthFailure as e:
                await self._reject(e, scope, receive, send)
                return
            except Exception:  # noqa: BLE001 - the store port names no failure class; any failure refuses the request
                # The token store failed. The request is refused, and the traceback stays in the server log.
                # The path is decoded client input, so %r keeps a newline in it from forging a log line.
                security_log.exception("auth check failed: path=%r", scope["path"])
                await JSONResponse({"error": "internal"}, status_code=500)(scope, receive, send)
                return
            scope.setdefault("state", {})["caller"] = caller
        await self.app(scope, receive, send)

    @staticmethod
    async def _reject(failure: AuthFailure, scope: Scope, receive: Receive, send: Send) -> None:
        # The reason is in the message text, so the default log format keeps it. The path is decoded client
        # input, so %r keeps a newline in it from forging a second line.
        security_log.warning(
            "auth rejected: %s token_id=%s path=%r", failure.reason, failure.token_id, scope["path"]
        )
        response = JSONResponse({"error": "unauthorized"}, status_code=401, headers={"WWW-Authenticate": "Bearer"})
        await response(scope, receive, send)


def caller_of(request: Request) -> CallerPrincipal:
    """The caller BearerAuthMiddleware put on the request. Works as a FastAPI dependency for REST routes, and
    tools reach it through their context. Raises TypeError when the request did not pass the middleware."""
    caller = getattr(request.state, "caller", None)
    if not isinstance(caller, CallerPrincipal):
        raise TypeError("request has no authenticated caller; is BearerAuthMiddleware installed?")
    return caller
