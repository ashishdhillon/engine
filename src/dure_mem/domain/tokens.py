"""Token kinds, scopes and the caps that decide which scopes a token may carry: the intersection of the
cap for the token's kind and the cap for its principal's role."""

from __future__ import annotations

import hashlib
import secrets
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import ClassVar, Literal, get_args

TokenKind = Literal["agent", "human"]
Role = Literal["member", "reviewer", "admin"]
# Name scopes through this type, so a misspelt scope is a type error instead of a scope nobody holds.
Scope = Literal[
    "memory:read",
    "memory:write:personal",
    "memory:write:team",
    "memory:write:org",
    "memory:decide",
    "memory:retract",
    "memory:delete",
    "memory:policy",
    "memory:admin",
]

TOKEN_KINDS: tuple[TokenKind, ...] = get_args(TokenKind)
ROLES: tuple[Role, ...] = get_args(Role)
ALL_SCOPES: frozenset[Scope] = frozenset(get_args(Scope))

WRITE_ORG: Scope = "memory:write:org"
_WRITE: frozenset[Scope] = frozenset({"memory:read", "memory:write:personal", "memory:write:team", WRITE_ORG})
_DECIDE: frozenset[Scope] = frozenset({"memory:decide", "memory:retract"})
_ADMINISTER: frozenset[Scope] = frozenset({"memory:delete", "memory:policy", "memory:admin"})

# An agent token never decides, retracts, deletes, changes policy or administers.
KIND_CAPS: Mapping[TokenKind, frozenset[Scope]] = MappingProxyType({"agent": _WRITE, "human": ALL_SCOPES})

# memory:write:org is in the admin cap but is never a default: grant_scopes gives it only on request.
_MEMBER_CAP = _WRITE - {WRITE_ORG}
ROLE_CAPS: Mapping[Role, frozenset[Scope]] = MappingProxyType(
    {
        "member": _MEMBER_CAP,
        "reviewer": _MEMBER_CAP | _DECIDE,
        "admin": ALL_SCOPES,
    }
)


class ScopeError(ValueError):
    pass


def parse_scopes(names: Iterable[str]) -> frozenset[Scope]:
    """Scope names from outside the type checker's view (command-line input, a stored token row) as Scopes.
    Unknown names fail as a whole, so a token row is never read with part of its scopes dropped."""
    given = frozenset(names)
    unknown = given - ALL_SCOPES
    if unknown:
        # Quoted, so an empty or blank name still shows in the message.
        raise ScopeError(f"unknown scopes: {', '.join(repr(name) for name in sorted(unknown))}")
    # The same set as `given`; intersecting with ALL_SCOPES types it as Scope without a cast.
    return ALL_SCOPES & given


def allowed_scopes(kind: TokenKind, role: Role) -> frozenset[Scope]:
    return KIND_CAPS[kind] & ROLE_CAPS[role]


def scopes_over_cap(kind: TokenKind, role: Role, scopes: frozenset[Scope]) -> frozenset[Scope]:
    """The scopes a token of this kind may not carry for a principal with this role."""
    return scopes - allowed_scopes(kind, role)


def grant_scopes(kind: TokenKind, role: Role, requested: frozenset[Scope] | None) -> frozenset[Scope]:
    """The scopes to store on a new token. With no request (None), everything allowed except memory:write:org.
    An empty request is an error. A request above the cap fails as a whole; nothing is silently dropped."""
    if requested is None:
        return allowed_scopes(kind, role) - {WRITE_ORG}
    if not requested:
        raise ScopeError("a token needs at least one scope")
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
