"""Token scope caps (13.1 item 4): the intersection of the kind cap and the role cap."""

from __future__ import annotations

import pytest

from dure_mem.domain.tokens import ScopeError, grant_scopes

R, WP, WT, WO = "memory:read", "memory:write:personal", "memory:write:team", "memory:write:org"
DEC, RET, DEL, POL, ADM = "memory:decide", "memory:retract", "memory:delete", "memory:policy", "memory:admin"


@pytest.mark.parametrize(
    ("kind", "role", "default"),
    [
        ("human", "member", {R, WP, WT}),
        ("human", "reviewer", {R, WP, WT, DEC, RET}),
        ("human", "admin", {R, WP, WT, DEC, RET, DEL, POL, ADM}),
        ("agent", "member", {R, WP, WT}),
        ("agent", "reviewer", {R, WP, WT}),
        ("agent", "admin", {R, WP, WT}),
    ],
)
def test_default_grant_is_the_cap_without_write_org(kind, role, default) -> None:
    assert grant_scopes(kind, role, None) == default


@pytest.mark.parametrize(
    ("kind", "role", "scope"),
    [
        ("human", "member", DEC),
        ("human", "member", WO),
        ("human", "reviewer", DEL),
        ("human", "reviewer", POL),
        ("human", "reviewer", ADM),
        ("human", "reviewer", WO),
        ("agent", "reviewer", DEC),
        ("agent", "admin", RET),
        ("agent", "admin", ADM),
    ],
)
def test_requests_above_the_cap_fail(kind, role, scope) -> None:
    with pytest.raises(ScopeError):
        grant_scopes(kind, role, frozenset({R, scope}))


@pytest.mark.parametrize("kind", ["human", "agent"])
def test_write_org_is_granted_to_an_admin_only_on_request(kind) -> None:
    assert grant_scopes(kind, "admin", frozenset({WO})) == {WO}
