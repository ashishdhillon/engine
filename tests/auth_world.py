"""Test-only token store, audit store and a small world of one org, for the auth and MCP tests."""

from __future__ import annotations

import dataclasses
import itertools
from dataclasses import dataclass, field
from datetime import UTC, datetime

from dure_mem.adapters.mcp.auth import TokenVerifier
from dure_mem.domain.models import CallerPrincipal
from dure_mem.domain.principals import PrincipalRecord
from dure_mem.domain.tokens import IssuedToken, Role, Scope, TokenKind
from dure_mem.errors import ErrorCode
from dure_mem.ports.audit import ENTRY_TARGET_ID, ENTRY_TARGET_KIND, EntryRejection
from dure_mem.ports.tokens import TokenMatch, TokenRecord

READ_ONLY: frozenset[Scope] = frozenset({"memory:read"})

NOW = datetime(2026, 12, 13, 3, 0, tzinfo=UTC)


class MemoryTokenStore:
    """add_token, add_principal and revoke stand in for the operator CLI; the port itself is read-only."""

    def __init__(self) -> None:
        self._tokens: dict[bytes, TokenRecord] = {}
        self._principals: dict[tuple[str, str], PrincipalRecord] = {}

    def find_token(self, token_hash: bytes) -> TokenMatch | None:
        token = self._tokens.get(token_hash)
        if token is None:
            return None
        return TokenMatch(token, self._principals.get((token.org_id, token.principal_id)))

    def add_principal(self, org_id: str, principal: PrincipalRecord) -> None:
        self._principals[(org_id, principal.principal_id)] = principal

    def add_token(self, digest: bytes, token: TokenRecord) -> None:
        self._tokens[digest] = token

    def revoke(self, token_id: str, at: datetime) -> None:
        for key, token in self._tokens.items():
            if token.token_id == token_id:
                self._tokens[key] = dataclasses.replace(token, revoked_at=at)
                return
        raise KeyError(token_id)


@dataclass(frozen=True, kw_only=True)
class AuditRow:
    org_id: str
    actor_principal_id: str
    actor_role: Role
    tool: str
    target_kind: str
    target_id: str
    result: EntryRejection
    error_code: ErrorCode


@dataclass
class MemoryAudit:
    rows: list[AuditRow] = field(default_factory=list)

    def record_entry_rejection(
        self, caller: CallerPrincipal, tool: str, result: EntryRejection, error_code: ErrorCode
    ) -> None:
        self.rows.append(
            AuditRow(
                org_id=caller.org_id,
                actor_principal_id=caller.principal_id,
                actor_role=caller.role,
                tool=tool,
                target_kind=ENTRY_TARGET_KIND,
                target_id=ENTRY_TARGET_ID,
                result=result,
                error_code=error_code,
            )
        )


class World:
    """One org with alice, a reviewer on team-a. Each issue() gets its own token id."""

    def __init__(self) -> None:
        self.now = NOW
        self.store = MemoryTokenStore()
        self.store.add_principal("org-1", PrincipalRecord("alice", "team-a", "reviewer"))
        self.verifier = TokenVerifier(self.store, clock=lambda: self.now)
        self._ids = itertools.count(1)
        self._token_ids: dict[str, str] = {}  # plaintext -> token id

    def issue(
        self,
        *,
        principal_id: str = "alice",
        kind: TokenKind = "agent",
        expires_at: datetime | None = None,
        scopes: frozenset[Scope] = READ_ONLY,
    ) -> str:
        token = IssuedToken.new()
        token_id = f"tok-{next(self._ids)}"
        record = TokenRecord(
            token_id=token_id,
            org_id="org-1",
            principal_id=principal_id,
            kind=kind,
            scopes=scopes,
            expires_at=expires_at,
            revoked_at=None,
            last_used_at=None,
            created_by="dure_migrator",
            created_at=self.now,
        )
        self.store.add_token(token.digest, record)
        self._token_ids[token.plaintext] = token_id
        return token.plaintext

    def token_id_of(self, plaintext: str) -> str:
        return self._token_ids[plaintext]
