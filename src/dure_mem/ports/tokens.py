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

from dure_mem.domain.tokens import Role, TokenKind


@dataclass(frozen=True)
class TokenRecord:
    """One api_tokens row. The plaintext token is never stored, only its SHA-256 digest."""

    token_id: str
    token_hash: bytes
    org_id: str
    principal_id: str
    kind: TokenKind
    scopes: frozenset[str]
    expires_at: datetime | None  # None: the token does not expire
    revoked_at: datetime | None


@dataclass(frozen=True)
class PrincipalRecord:
    """One principals row: the server's own record of a caller's team and role."""

    org_id: str
    principal_id: str
    team_id: str
    role: Role


class TokenStore(Protocol):
    def find_token(self, token_hash: bytes) -> TokenRecord | None: ...

    def find_principal(self, org_id: str, principal_id: str) -> PrincipalRecord | None: ...
