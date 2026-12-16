"""Token and principal lookup port.

Read-only on purpose: the app role may read api_tokens and principals, and of api_tokens it may change only
last_used_at. Issuing and revoking tokens is the operator CLI's job, with the migration role.

The port is sync, and its implementations may block (a database driver). The bearer middleware calls it in a
worker thread with anyio.to_thread.run_sync, never on the event loop, so an implementation must be safe to call
from several threads at once.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

from dure_mem.domain.principals import PrincipalRecord
from dure_mem.domain.tokens import Role, Scope, TokenKind, scopes_over_cap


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


class TokenStore(Protocol):
    def find_token(self, token_hash: bytes) -> TokenRecord | None: ...

    def find_principal(self, org_id: str, principal_id: str) -> PrincipalRecord | None:
        """PrincipalRecord checks the id rules and the role when it is built, so an implementation that reads a
        stored row breaking them gets a ValueError from the constructor. Nothing turns that into a refusal on
        this path: the verifier lets it reach the middleware, which answers 500. The operator commands catch it
        and refuse with the row's id instead."""
        ...
