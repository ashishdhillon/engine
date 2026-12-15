"""Domain value objects. Standard library only."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, get_args

from dure_mem.domain.tokens import Role, TokenKind

ScopeType = Literal["personal", "team", "org"]


@dataclass(frozen=True)
class ScopeRef:
    org_id: str
    scope_type: ScopeType
    owner_id: str  # org: "*", team: team_id, personal: principal_id


def _is_blank(value: object) -> bool:
    return not isinstance(value, str) or value.strip() == ""


@dataclass(frozen=True)
class CallerPrincipal:
    """Built only by token verification (adapters/mcp/auth.py), never from tool input. It checks its fields at
    construction and reports every problem at once.

    org_id and principal_id come from the token row; team_id and role from the server's principals registry.
    The storage layer reads org, team, principal and role. scopes is read by the tool entry check, which needs
    one of a tool's scopes, and by a write tool once its target is resolved, to check the exact write scope.
    """

    org_id: str
    principal_id: str
    team_id: str
    role: Role
    token_kind: TokenKind
    scopes: frozenset[str]  # api_tokens.scopes

    def __post_init__(self) -> None:
        ids = {"org_id": self.org_id, "principal_id": self.principal_id, "team_id": self.team_id}
        problems = [f"{name} is blank" for name, value in ids.items() if _is_blank(value)]
        if self.role not in get_args(Role):
            problems.append(f"role {self.role!r} is not one of {get_args(Role)}")
        if self.token_kind not in get_args(TokenKind):
            problems.append(f"token_kind {self.token_kind!r} is not one of {get_args(TokenKind)}")
        # A frozen dataclass holding a set or a list would still be mutable through that field.
        if not isinstance(self.scopes, frozenset) or not all(  # pyright: ignore[reportUnnecessaryIsInstance]
            isinstance(scope, str) for scope in self.scopes  # pyright: ignore[reportUnnecessaryIsInstance]
        ):
            problems.append("scopes must be a frozenset of strings")
        if problems:
            raise ValueError("invalid caller principal: " + "; ".join(problems))
