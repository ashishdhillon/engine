"""Token kinds, scopes and the caps that decide which scopes a token may carry (13.1 item 4)."""

from __future__ import annotations

import hashlib
import secrets
from dataclasses import dataclass, field
from typing import ClassVar, Literal

TokenKind = Literal["agent", "human"]
Role = Literal["member", "reviewer", "admin"]

TOKEN_KINDS: tuple[TokenKind, ...] = ("agent", "human")
ROLES: tuple[Role, ...] = ("member", "reviewer", "admin")

WRITE_ORG = "memory:write:org"

# The first admin token gets these; memory:write:org is never a default.
DEFAULT_ADMIN_SCOPES = frozenset(
    {
        "memory:read",
        "memory:write:personal",
        "memory:write:team",
        "memory:decide",
        "memory:retract",
        "memory:delete",
        "memory:policy",
        "memory:admin",
    }
)
ALL_SCOPES = DEFAULT_ADMIN_SCOPES | {WRITE_ORG}

# An agent token never decides, retracts, deletes, changes policy or administers.
KIND_CAPS: dict[TokenKind, frozenset[str]] = {
    "agent": ALL_SCOPES
    - {"memory:decide", "memory:retract", "memory:delete", "memory:policy", "memory:admin"},
    "human": ALL_SCOPES,
}

_MEMBER_CAP = frozenset({"memory:read", "memory:write:personal", "memory:write:team"})
_REVIEWER_CAP = _MEMBER_CAP | {"memory:decide", "memory:retract"}

# 13.1 item 4. memory:write:org is in the admin cap but is never a default: grant_scopes gives it only on request.
ROLE_CAPS: dict[Role, frozenset[str]] = {
    "member": _MEMBER_CAP,
    "reviewer": _REVIEWER_CAP,
    "admin": _REVIEWER_CAP | {"memory:delete", "memory:policy", "memory:admin", WRITE_ORG},
}


class ScopeError(ValueError):
    pass


def allowed_scopes(kind: TokenKind, role: Role) -> frozenset[str]:
    return KIND_CAPS[kind] & ROLE_CAPS[role]


def grant_scopes(kind: TokenKind, role: Role, requested: frozenset[str] | None) -> frozenset[str]:
    """The scopes to store on a new token. With no request, everything allowed except memory:write:org.
    A request above the cap fails as a whole; nothing is silently dropped."""
    allowed = allowed_scopes(kind, role)
    if requested is None:
        return allowed - {WRITE_ORG}
    unknown = requested - ALL_SCOPES
    if unknown:
        raise ScopeError(f"unknown scopes: {', '.join(sorted(unknown))}")
    over = requested - allowed
    if over:
        raise ScopeError(f"over the {kind}/{role} cap: {', '.join(sorted(over))}")
    if not requested:
        raise ScopeError("a token needs at least one scope")
    return requested


@dataclass(frozen=True)
class IssuedToken:
    """A new API token: the plaintext, shown once, and the digest that is stored. The digest is always computed
    from the plaintext, so the issuing side and the verifying side cannot hash a token differently and no
    mismatched pair can exist."""

    PREFIX: ClassVar[str] = "dure_"
    plaintext: str = field(repr=False)  # never in reprs, so never in logs or tracebacks that print one

    @classmethod
    def new(cls) -> IssuedToken:
        return cls(cls.PREFIX + secrets.token_urlsafe(32))

    @property
    def digest(self) -> bytes:
        return self.digest_of(self.plaintext)

    @staticmethod
    def digest_of(token: str) -> bytes:
        """The key a bearer token is looked up by. The token holds 32 random bytes, so a bare SHA-256 is enough."""
        return hashlib.sha256(token.encode()).digest()
