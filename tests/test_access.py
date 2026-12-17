"""can_see_scope, the visibility rule that the store's results are checked against."""

from __future__ import annotations

from typing import cast

import pytest

from dure_mem.domain.access import can_see_scope
from dure_mem.domain.models import CallerPrincipal, ScopeRef
from dure_mem.domain.tokens import Role


def _caller(role: Role, principal_id: str = "p1") -> CallerPrincipal:
    return CallerPrincipal(
        org_id="o1",
        principal_id=principal_id,
        team_id="t1",
        role=role,
        token_kind="human",
        scopes=frozenset({"memory:read"}),
    )


CASES = [
    ("own-personal", "member", ScopeRef("o1", "personal", "p1"), False, True),
    ("another-personal", "member", ScopeRef("o1", "personal", "p2"), False, False),
    ("own-team", "member", ScopeRef("o1", "team", "t1"), False, True),
    ("other-team", "member", ScopeRef("o1", "team", "t2"), False, False),
    ("own-org", "member", ScopeRef("o1", "org", "*"), False, True),
    ("another-org", "member", ScopeRef("o2", "org", "*"), False, False),
    ("same-team-id-in-another-org", "member", ScopeRef("o2", "team", "t1"), False, False),
    ("same-principal-id-in-another-org", "member", ScopeRef("o2", "personal", "p1"), False, False),
    ("admin-without-review-another-personal", "admin", ScopeRef("o1", "personal", "p2"), False, False),
    ("admin-without-review-other-team", "admin", ScopeRef("o1", "team", "t2"), False, False),
    ("admin-review-another-personal", "admin", ScopeRef("o1", "personal", "p2"), True, True),
    ("admin-review-other-team", "admin", ScopeRef("o1", "team", "t2"), True, True),
    ("admin-review-another-org", "admin", ScopeRef("o2", "team", "t1"), True, False),
    ("admin-review-by-member", "member", ScopeRef("o1", "personal", "p2"), True, False),
    ("admin-review-by-reviewer", "reviewer", ScopeRef("o1", "team", "t2"), True, False),
    ("admin-review-by-member-keeps-own-personal", "member", ScopeRef("o1", "personal", "p1"), True, True),
    ("admin-review-by-reviewer-keeps-own-team", "reviewer", ScopeRef("o1", "team", "t1"), True, True),
]


@pytest.mark.parametrize(
    ("role", "scope", "admin_review", "expected"),
    [case[1:] for case in CASES],
    ids=[case[0] for case in CASES],
)
def test_can_see_scope(role: Role, scope: ScopeRef, admin_review: bool, expected: bool) -> None:
    assert can_see_scope(_caller(role), scope, admin_review=admin_review) is expected


def test_a_team_scope_is_matched_by_team_id_not_principal_id() -> None:
    # A principal whose id happens to equal another team's id does not see that team.
    caller = _caller("member", principal_id="t2")

    assert can_see_scope(caller, ScopeRef("o1", "team", "t2")) is False


def test_a_personal_scope_is_matched_by_principal_id_not_team_id() -> None:
    assert can_see_scope(_caller("member"), ScopeRef("o1", "personal", "t1")) is False


@pytest.mark.parametrize(
    "admin_review",
    ["false", "no", "true", 1, 0, None],
    ids=["false-text", "no-text", "true-text", "one", "zero", "none"],
)
def test_admin_review_that_is_not_a_bool_is_refused(admin_review: object) -> None:
    # A JSON tool argument passed straight through must not turn admin review on by being truthy.
    with pytest.raises(TypeError, match=r"^admin_review must be a bool, got "):
        can_see_scope(_caller("admin"), ScopeRef("o1", "personal", "p2"), admin_review=cast(bool, admin_review))
