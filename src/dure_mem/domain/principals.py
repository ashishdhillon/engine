"""The principals of an org as the operator commands write them: the rules for org, principal and team ids,
the set of principals a seed creates, and the refusals of the registry commands. No database here."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

from dure_mem.domain.tokens import ROLES, Role

# Audit columns name a person's principal id, or one of these actors for a decision no person made.
SEED_ACTOR = "seed"
ENGINE_ACTOR = "engine"
# The owner id of the org-wide scope.
ORG_WIDE_OWNER = "*"


@dataclass(frozen=True)
class NameRule:
    """What a stored id must look like: not blank, printable (no NUL, tab or newline, which would also break the
    tab-separated `dure token list`), no spaces around it, none of the separator characters, and not one of the
    values reserved for this kind of id in any letter case. A reserved value, or one that differs from it only in
    case, would read as the org-wide scope or as a non-human actor in the audit trail."""

    kind: str
    reserved: frozenset[str] = frozenset()
    separators: str = ""

    def check(self, text: str) -> None:
        """Raise ValueError naming the first problem, if there is one."""
        if not text.strip():
            raise ValueError(f"{self.kind} must not be blank")
        if not text.isprintable():
            raise ValueError(f"{self.kind} must be printable, got {text!r}")
        if text != text.strip():
            raise ValueError(f"{self.kind} must not have surrounding spaces, got {text!r}")
        for separator in self.separators:
            if separator in text:
                raise ValueError(f"{self.kind} must not contain {separator!r}, got {text!r}")
        if text.casefold() in {word.casefold() for word in self.reserved}:
            raise ValueError(f"{self.kind} {text!r} is reserved")


NAME = NameRule("name")
# ':' separates the fields of `seed-org --member ID:TEAM:ROLE`. Refusing it in both ids means every principal
# `principal add` accepts can also be named in a seed.
MEMBER_SEPARATOR = ":"
PRINCIPAL_ID = NameRule(
    "principal id", frozenset({ORG_WIDE_OWNER, SEED_ACTOR, ENGINE_ACTOR}), separators=MEMBER_SEPARATOR
)
TEAM_ID = NameRule("team id", frozenset({ORG_WIDE_OWNER}), separators=MEMBER_SEPARATOR)


@dataclass(frozen=True)
class Registration:
    """A principal to register in an org: its id, team and role. It cannot be built with an unusable id or an
    unknown role, so neither the seed nor `principal add` can store one."""

    principal_id: str
    team_id: str
    role: Role

    def __post_init__(self) -> None:
        PRINCIPAL_ID.check(self.principal_id)
        TEAM_ID.check(self.team_id)
        if self.role not in ROLES:
            raise ValueError(f"unknown role {self.role!r}")


class OperatorError(Exception):
    """A request the operator commands refuse. Nothing has been written when this is raised."""


class NotRegisteredError(OperatorError):
    def __init__(self, principal_id: str, org_id: str) -> None:
        super().__init__(f"principal {principal_id} is not registered in org {org_id}")


class AlreadyRegisteredError(OperatorError):
    def __init__(self, principal_ids: Sequence[str], org_id: str) -> None:
        super().__init__(f"already registered in org {org_id}: {', '.join(principal_ids)}")


class UnknownOrgError(OperatorError):
    def __init__(self, org_id: str) -> None:
        super().__init__(f"org {org_id} does not exist")


# A principal table: principal id -> (team id, role).
Principals = Mapping[str, tuple[str, Role]]


@dataclass(frozen=True)
class OrgSeed:
    """The principals seed-org creates: one first admin and the other members. The first admin's role is
    always admin, every id is usable (Registration), and no principal id appears twice."""

    admin_id: str
    admin_team: str
    members: tuple[Registration, ...] = ()

    def __post_init__(self) -> None:
        counts = Counter(registration.principal_id for registration in self.registrations)
        repeated = sorted(principal_id for principal_id, count in counts.items() if count > 1)
        if repeated:
            raise OperatorError(f"principal ids listed twice: {', '.join(repeated)}")

    @property
    def registrations(self) -> tuple[Registration, ...]:
        return (Registration(self.admin_id, self.admin_team, "admin"), *self.members)

    @property
    def principals(self) -> Principals:
        return MappingProxyType({r.principal_id: (r.team_id, r.role) for r in self.registrations})

    def matches(self, current: Principals) -> bool:
        """A rerun is the same seed when the org's principal table is exactly this one. Which admin was named
        first is not stored, so it is not compared."""
        return dict(current) == dict(self.principals)
