"""Identity and scope values. Standard library only.

Each value checks its fields at construction and reports every problem at once, so ordinary code cannot
build an invalid principal, scope or capability. Ids follow the NameRules of domain/principals.py, the same
rules the operator commands apply, and other fields must be one of their Literal's values.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal, get_args

from dure_mem.domain.principals import ORG_ID, ORG_WIDE_OWNER, PRINCIPAL_ID, TEAM_ID, NameRule
from dure_mem.domain.tokens import ALL_SCOPES, Role, Scope, TokenKind

ScopeType = Literal["personal", "team", "org"]

InternalCapabilityKind = Literal[
    "migration",  # applying sql/ with the migration role
    "seed",  # the operator commands: dure seed-org, dure token, dure principal
    "delete_sql",  # targeted delete, only inside a unit of work whose access check has passed
    "judging_retry",  # retrying records whose judgement is pending
    "bench_in_process",  # the harness bench entry point, for the dedicated bench org only
    "auto_confirm",  # automatic confirmation by the ingest service
    "dedup_attach",  # attaching an exact-match source as evidence, by the ingest service
    "canon_sync",  # periodic reconciliation with the canon documents
]

# The owner of a team scope is a team id and the owner of a personal scope a principal id. The org scope's owner
# is always ORG_WIDE_OWNER, which both rules reserve, so no team or principal can own it.
_OWNER_RULES: Mapping[ScopeType, NameRule] = MappingProxyType({"team": TEAM_ID, "personal": PRINCIPAL_ID})


def _id_problems(*checks: tuple[NameRule, object]) -> list[str]:
    return [problem for rule, value in checks if (problem := rule.problem(value)) is not None]


def _raise_if_any(what: str, problems: list[str]) -> None:
    if problems:
        raise ValueError(f"invalid {what}: " + "; ".join(problems))


@dataclass(frozen=True)
class ScopeRef:
    org_id: str
    scope_type: ScopeType
    owner_id: str  # org: ORG_WIDE_OWNER, team: team_id, personal: principal_id

    def __post_init__(self) -> None:
        problems = _id_problems((ORG_ID, self.org_id))
        if self.scope_type not in get_args(ScopeType):
            problems.append(f"scope_type {self.scope_type!r} is not one of {get_args(ScopeType)}")
        elif self.scope_type == "org":
            if self.owner_id != ORG_WIDE_OWNER:
                problems.append(f"owner_id of an org scope must be {ORG_WIDE_OWNER!r}, got {self.owner_id!r}")
        else:
            problems += _id_problems((_OWNER_RULES[self.scope_type], self.owner_id))
        _raise_if_any("scope", problems)


@dataclass(frozen=True)
class CallerPrincipal:
    """The authenticated caller, built only by token verification (adapters/mcp/auth.py), never from tool
    input. tests/sql_check.py reports a construction outside the modules that tests/sql_registry.py allows. It
    checks its fields at construction and reports every problem at once.

    org_id and principal_id come from the token row; team_id and role from the server's principals registry.
    The storage layer reads org_id, team_id, principal_id and role. scopes is read by the tool entry check,
    which needs one of a tool's scopes, and by a write tool once its target is resolved, to check the exact
    write scope.
    """

    org_id: str
    principal_id: str
    team_id: str
    role: Role
    token_kind: TokenKind
    scopes: frozenset[Scope]  # api_tokens.scopes

    def __post_init__(self) -> None:
        problems = _id_problems((ORG_ID, self.org_id), (PRINCIPAL_ID, self.principal_id), (TEAM_ID, self.team_id))
        if self.role not in get_args(Role):
            problems.append(f"role {self.role!r} is not one of {get_args(Role)}")
        if self.token_kind not in get_args(TokenKind):
            problems.append(f"token_kind {self.token_kind!r} is not one of {get_args(TokenKind)}")
        # A frozen dataclass holding a set or a list would still be mutable through that field. Every name must be
        # a known scope, as the field's type says, so a blank or misspelt scope is refused too.
        frozen = isinstance(self.scopes, frozenset)  # pyright: ignore[reportUnnecessaryIsInstance]
        if not (frozen and self.scopes <= ALL_SCOPES):
            problems.append("scopes must be a frozenset of known scopes")
        _raise_if_any("caller principal", problems)


@dataclass(frozen=True)
class InternalCapability:
    """Permission for an engine-internal job to act without a person's request, such as automatic
    confirmation. Only engine code builds it, never MCP or HTTP input. tests/sql_check.py reports a
    construction outside the modules that tests/sql_registry.py allows. reason is a short code for audit and
    logs."""

    kind: InternalCapabilityKind
    org_id: str
    reason: str

    def __post_init__(self) -> None:
        problems: list[str] = []
        if self.kind not in get_args(InternalCapabilityKind):
            problems.append(f"kind {self.kind!r} is not an internal capability kind")
        problems += _id_problems((ORG_ID, self.org_id))
        reason = self.reason
        if not isinstance(reason, str) or reason.strip() == "":  # pyright: ignore[reportUnnecessaryIsInstance]
            problems.append("reason is blank")
        _raise_if_any("internal capability", problems)


@dataclass(frozen=True)
class KnowledgeRevision:
    """An active knowledge revision as a caller reads it."""

    revision_id: int
    knowledge_id: int
    scope: ScopeRef
    claim_text: str
    quote_text: str
