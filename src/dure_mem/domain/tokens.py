"""Token kinds, scopes and the caps that decide which scopes a token may carry: the intersection of the
cap for the token's kind and the cap for its principal's role."""

from __future__ import annotations

import hashlib
import secrets
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import ClassVar, Literal, get_args

TokenKind = Literal["agent", "human"]
Role = Literal["member", "reviewer", "admin"]

TOKEN_KINDS: tuple[TokenKind, ...] = get_args(TokenKind)
ROLES: tuple[Role, ...] = get_args(Role)

WRITE_ORG = "memory:write:org"
_WRITE = frozenset({"memory:read", "memory:write:personal", "memory:write:team", WRITE_ORG})
_DECIDE = frozenset({"memory:decide", "memory:retract"})
_ADMINISTER = frozenset({"memory:delete", "memory:policy", "memory:admin"})
ALL_SCOPES = _WRITE | _DECIDE | _ADMINISTER

# An agent token never decides, retracts, deletes, changes policy or administers.
KIND_CAPS: Mapping[TokenKind, frozenset[str]] = MappingProxyType({"agent": _WRITE, "human": ALL_SCOPES})

# memory:write:org is in the admin cap but is never a default: grant_scopes gives it only on request.
_MEMBER_CAP = _WRITE - {WRITE_ORG}
ROLE_CAPS: Mapping[Role, frozenset[str]] = MappingProxyType(
    {
        "member": _MEMBER_CAP,
        "reviewer": _MEMBER_CAP | _DECIDE,
        "admin": ALL_SCOPES,
    }
)


class ScopeError(ValueError):
    pass


def allowed_scopes(kind: TokenKind, role: Role) -> frozenset[str]:
    return KIND_CAPS[kind] & ROLE_CAPS[role]


def scopes_over_cap(kind: TokenKind, role: Role, scopes: frozenset[str]) -> frozenset[str]:
    """The scopes a token of this kind may not carry for a principal with this role."""
    return scopes - allowed_scopes(kind, role)


def grant_scopes(kind: TokenKind, role: Role, requested: frozenset[str] | None) -> frozenset[str]:
    """The scopes to store on a new token. With no request (None), everything allowed except memory:write:org.
    An empty request is an error. A request above the cap fails as a whole; nothing is silently dropped."""
    if requested is None:
        return allowed_scopes(kind, role) - {WRITE_ORG}
    if not requested:
        raise ScopeError("a token needs at least one scope")
    unknown = requested - ALL_SCOPES
    if unknown:
        raise ScopeError(f"unknown scopes: {', '.join(repr(scope) for scope in sorted(unknown))}")
    over = scopes_over_cap(kind, role, requested)
    if over:
        raise ScopeError(f"over the {kind}/{role} cap: {', '.join(sorted(over))}")
    return requested


# The first admin's token from seed-org.
DEFAULT_ADMIN_SCOPES = grant_scopes("human", "admin", None)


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
