"""The identity values refuse invalid fields at construction, so an invalid one cannot exist. Ids are checked by
the NameRules of domain/principals.py, so a value object refuses an id with the same message as the operator
commands."""

from typing import cast, get_args

import pytest

from dure_mem.domain.models import (
    CallerPrincipal,
    InternalCapability,
    InternalCapabilityKind,
    ScopeRef,
    ScopeType,
)
from tests.untyped import untyped_caller

VALID_CALLER: dict[str, object] = {
    "org_id": "o1",
    "principal_id": "p1",
    "team_id": "t1",
    "role": "member",
    "token_kind": "agent",
    "scopes": frozenset({"memory:read"}),
}


def _caller_with(**changes: object) -> CallerPrincipal:
    return untyped_caller(**{**VALID_CALLER, **changes})


def test_valid_caller_principal_is_built() -> None:
    caller = untyped_caller(**VALID_CALLER)

    assert caller.principal_id == "p1"


# (field, value, the NameRule's message). Blank, padded and unprintable ids and ids that are not NFC are refused
# for every id field; reserved values (in any letter case) and the ':' separator for principal and team ids.
CALLER_ID_CASES = [
    ("org_id", "", "org id must not be blank"),
    ("org_id", " o1", "org id must not have surrounding spaces, got ' o1'"),
    ("org_id", "o\t1", "org id must be printable, got 'o\\t1'"),
    ("org_id", "cafe\u0301", "org id must be in Unicode normalization form NFC, got 'cafe\\u0301'"),
    ("principal_id", " ", "principal id must not be blank"),
    ("principal_id", " p1 ", "principal id must not have surrounding spaces, got ' p1 '"),
    ("principal_id", "p\x001", "principal id must be printable, got 'p\\x001'"),
    ("principal_id", "*", "principal id '*' is reserved"),
    ("principal_id", "SEED", "principal id 'SEED' is reserved"),
    ("principal_id", "Engine", "principal id 'Engine' is reserved"),
    ("principal_id", "p:1", "principal id must not contain ':', got 'p:1'"),
    ("principal_id", "cafe\u0301", "principal id must be in Unicode normalization form NFC, got 'cafe\\u0301'"),
    ("team_id", "", "team id must not be blank"),
    ("team_id", "t1\n", "team id must be printable, got 't1\\n'"),
    ("team_id", " t1", "team id must not have surrounding spaces, got ' t1'"),
    ("team_id", "*", "team id '*' is reserved"),
    ("team_id", "t:1", "team id must not contain ':', got 't:1'"),
    ("team_id", "\u1103\u116e", "team id must be in Unicode normalization form NFC, got '\\u1103\\u116e'"),
]


@pytest.mark.parametrize(
    ("field", "value", "problem"),
    CALLER_ID_CASES,
    ids=[f"{field}-{value!r}" for field, value, _ in CALLER_ID_CASES],
)
def test_caller_principal_refuses_an_id_by_its_name_rule(field: str, value: str, problem: str) -> None:
    with pytest.raises(ValueError) as caught:
        _ = _caller_with(**{field: value})

    assert str(caught.value) == f"invalid caller principal: {problem}"


@pytest.mark.parametrize(
    ("field", "value", "problem"),
    [
        ("role", "owner", "role 'owner' is not one of ('member', 'reviewer', 'admin')"),
        ("token_kind", "robot", "token_kind 'robot' is not one of ('agent', 'human')"),
        ("scopes", ["memory:read"], "scopes must be a frozenset of known scopes"),
        ("scopes", frozenset({1}), "scopes must be a frozenset of known scopes"),
        ("scopes", frozenset({"memory:everything"}), "scopes must be a frozenset of known scopes"),
        ("scopes", frozenset({""}), "scopes must be a frozenset of known scopes"),
        ("scopes", frozenset({"memory:read", "  "}), "scopes must be a frozenset of known scopes"),
    ],
    ids=["unknown-role", "unknown-kind", "mutable-scopes", "non-string-scope", "unknown-scope", "empty-scope",
         "blank-scope-next-to-a-valid-one"],
)
def test_caller_principal_refuses_an_invalid_field(field: str, value: object, problem: str) -> None:
    with pytest.raises(ValueError) as caught:
        _ = _caller_with(**{field: value})

    assert str(caught.value) == f"invalid caller principal: {problem}"


def test_caller_principal_lists_every_problem() -> None:
    with pytest.raises(ValueError) as caught:
        _ = _caller_with(org_id="", principal_id="*", role="owner", scopes=frozenset({""}))

    assert str(caught.value) == (
        "invalid caller principal: org id must not be blank; principal id '*' is reserved; "
        "role 'owner' is not one of ('member', 'reviewer', 'admin'); scopes must be a frozenset of known scopes"
    )


@pytest.mark.parametrize(
    ("scope_type", "owner_id"),
    [("org", "*"), ("team", "t1"), ("personal", "p1")],
    ids=["org", "team", "personal"],
)
def test_valid_scope_ref_is_built(scope_type: ScopeType, owner_id: str) -> None:
    scope = ScopeRef("o1", scope_type, owner_id)

    assert scope.owner_id == owner_id


SCOPE_CASES = [
    ("", "team", "t1", "org id must not be blank"),
    (" o1", "team", "t1", "org id must not have surrounding spaces, got ' o1'"),
    ("o\x7f1", "team", "t1", "org id must be printable, got 'o\\x7f1'"),
    ("cafe\u0301", "team", "t1", "org id must be in Unicode normalization form NFC, got 'cafe\\u0301'"),
    ("o1", "group", "t1", "scope_type 'group' is not one of ('personal', 'team', 'org')"),
    ("o1", "team", "", "team id must not be blank"),
    ("o1", "team", "\tt1", "team id must be printable, got '\\tt1'"),
    ("o1", "team", " t1", "team id must not have surrounding spaces, got ' t1'"),
    ("o1", "team", "*", "team id '*' is reserved"),
    ("o1", "team", "t:1", "team id must not contain ':', got 't:1'"),
    ("o1", "team", "cafe\u0301", "team id must be in Unicode normalization form NFC, got 'cafe\\u0301'"),
    ("o1", "personal", " ", "principal id must not be blank"),
    ("o1", "personal", "p1 ", "principal id must not have surrounding spaces, got 'p1 '"),
    ("o1", "personal", "p\n1", "principal id must be printable, got 'p\\n1'"),
    ("o1", "personal", "*", "principal id '*' is reserved"),
    ("o1", "personal", "ENGINE", "principal id 'ENGINE' is reserved"),
    ("o1", "personal", "p:1", "principal id must not contain ':', got 'p:1'"),
    ("o1", "personal", "cafe\u0301", "principal id must be in Unicode normalization form NFC, got 'cafe\\u0301'"),
    ("o1", "org", "t1", "owner_id of an org scope must be '*', got 't1'"),
    ("o1", "org", " * ", "owner_id of an org scope must be '*', got ' * '"),
]


@pytest.mark.parametrize(
    ("org_id", "scope_type", "owner_id", "problem"),
    SCOPE_CASES,
    ids=[f"{scope_type}-{org_id!r}-{owner_id!r}" for org_id, scope_type, owner_id, _ in SCOPE_CASES],
)
def test_scope_ref_refuses_an_invalid_field(org_id: str, scope_type: str, owner_id: str, problem: str) -> None:
    # A team scope is owned by a team id and a personal scope by a principal id, so each owner follows that rule.
    with pytest.raises(ValueError) as caught:
        _ = ScopeRef(org_id, cast(ScopeType, scope_type), owner_id)

    assert str(caught.value) == f"invalid scope: {problem}"


def test_internal_capability_kinds_match_the_design() -> None:
    assert get_args(InternalCapabilityKind) == (
        "migration",
        "seed",
        "delete_sql",
        "judging_retry",
        "bench_in_process",
        "auto_confirm",
        "dedup_attach",
        "canon_sync",
    )


@pytest.mark.parametrize(
    ("kind", "org_id", "reason", "problem"),
    [
        ("admin_override", "o1", "r", "kind 'admin_override' is not an internal capability kind"),
        ("auto_confirm", "", "r", "org id must not be blank"),
        ("auto_confirm", " o1", "r", "org id must not have surrounding spaces, got ' o1'"),
        ("auto_confirm", "o\n1", "r", "org id must be printable, got 'o\\n1'"),
        ("auto_confirm", "o1", "", "reason is blank"),
        ("auto_confirm", "o1", "  ", "reason is blank"),
    ],
    ids=["unknown-kind", "empty-org", "padded-org", "unprintable-org", "empty-reason", "blank-reason"],
)
def test_internal_capability_refuses_an_invalid_field(kind: str, org_id: str, reason: str, problem: str) -> None:
    with pytest.raises(ValueError) as caught:
        _ = InternalCapability(cast(InternalCapabilityKind, kind), org_id, reason)

    assert str(caught.value) == f"invalid internal capability: {problem}"
