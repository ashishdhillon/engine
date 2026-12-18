"""Token and principal lookup port.

Read-only on purpose: the app role may read api_tokens and principals, and of api_tokens it may change only
last_used_at. Issuing and revoking tokens is the operator CLI's job, with the migration role.

The port is sync, and its implementations may block (a database driver). The bearer middleware calls it in a
worker thread with anyio.to_thread.run_sync, never on the event loop, so an implementation must be safe to call
from several threads at once.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

from dure_mem.domain.principals import PrincipalRecord
from dure_mem.domain.tokens import Role, Scope, ScopeError, TokenKind, parse_scopes, scopes_over_cap


@dataclass(frozen=True)
class TokenRecord:
    """One api_tokens row, the one model of a token for every code path that reads the table. It leaves out the
    digest: the digest is the lookup key, so whoever looks a token up already has it, and a listing never needs
    it. The plaintext token is never stored at all."""

    token_id: str
    org_id: str  # a token is found by its digest alone, so its org comes from the row
    principal_id: str
    kind: TokenKind
    scopes: frozenset[Scope]
    expires_at: datetime | None  # None: the token does not expire
    revoked_at: datetime | None
    last_used_at: datetime | None
    created_by: str  # the database role that issued it
    created_at: datetime

    def scopes_over_cap(self, role: Role) -> frozenset[Scope]:
        """The scopes this token carries that a principal with this role may not hold."""
        return scopes_over_cap(self.kind, role, self.scopes)

    @classmethod
    # One keyword per api_tokens column a reader selects, so a row read by name maps onto it.
    def from_row(  # noqa: PLR0913
        cls,
        *,
        token_id: str,
        org_id: str,
        principal_id: str,
        kind: TokenKind,
        scopes: Sequence[str],
        expires_at: datetime | None,
        revoked_at: datetime | None,
        last_used_at: datetime | None,
        created_by: str,
        created_at: datetime,
    ) -> TokenRecord:
        """A stored row. Stored scopes that are not valid refuse the whole row, with a message naming the token
        id, so an operator can revoke it."""
        try:
            parsed = parse_scopes(scopes)
        except ScopeError as e:
            raise ScopeError(f"token {token_id} has {e}") from None
        return cls(
            token_id=token_id,
            org_id=org_id,
            principal_id=principal_id,
            kind=kind,
            scopes=parsed,
            expires_at=expires_at,
            revoked_at=revoked_at,
            last_used_at=last_used_at,
            created_by=created_by,
            created_at=created_at,
        )


@dataclass(frozen=True)
class TokenMatch:
    """A token and its principal, read together. principal is None only if the api_tokens -> principals foreign
    key were broken."""

    token: TokenRecord
    principal: PrincipalRecord | None


class TokenStore(Protocol):
    def find_token(self, token_hash: bytes) -> TokenMatch | None:
        """The token with this digest and its principal, in one statement, so the identity a request gets comes
        from one consistent state of both tables. Nothing is cached, so the verifier sees a revocation, and a role
        change that narrows the token's scopes, from the next request on.

        PrincipalRecord checks the id rules and the role when it is built, so an implementation that reads a
        stored row breaking them gets a ValueError from the constructor. Nothing turns that into a refusal on
        this path: the verifier lets it reach the middleware, which answers 500. The operator commands catch it
        and refuse with the row's id instead."""
        ...
