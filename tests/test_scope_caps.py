"""Token scope caps (13.1 item 4): the intersection of the kind cap and the role cap."""

from __future__ import annotations

from collections.abc import Mapping

import pytest

from dure_mem.domain.tokens import (
    KIND_CAPS,
    ROLE_CAPS,
    Role,
    ScopeError,
    TokenKind,
    grant_scopes,
    scopes_over_cap,
)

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
def test_default_grant_is_the_cap_without_write_org(kind: TokenKind, role: Role, default: set[str]) -> None:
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
def test_requests_above_the_cap_fail(kind: TokenKind, role: Role, scope: str) -> None:
    with pytest.raises(ScopeError):
        grant_scopes(kind, role, frozenset({R, scope}))


@pytest.mark.parametrize("kind", ["human", "agent"])
def test_write_org_is_granted_to_an_admin_only_on_request(kind: TokenKind) -> None:
    assert grant_scopes(kind, "admin", frozenset({WO})) == {WO}


@pytest.mark.parametrize(("kind", "role"), [("human", "admin"), ("agent", "member")])
def test_an_empty_request_fails(kind: TokenKind, role: Role) -> None:
    with pytest.raises(ScopeError, match="at least one scope"):
        grant_scopes(kind, role, frozenset())


@pytest.mark.parametrize(
    ("kind", "role", "scopes", "over"),
    [
        ("human", "member", {R, DEC, RET}, {DEC, RET}),
        ("human", "reviewer", {R, DEC, DEL, WO}, {DEL, WO}),
        ("agent", "admin", {R, WO, ADM}, {ADM}),
        ("human", "admin", {R, DEC, DEL, POL, ADM, WO}, set()),
    ],
    ids=["member-over", "reviewer-over", "agent-over", "admin-within"],
)
def test_scopes_over_cap(kind: TokenKind, role: Role, scopes: set[str], over: set[str]) -> None:
    assert scopes_over_cap(kind, role, frozenset(scopes)) == over


@pytest.mark.parametrize("table", [KIND_CAPS, ROLE_CAPS], ids=["kind", "role"])
def test_cap_tables_are_read_only(table: Mapping[str, frozenset[str]]) -> None:
    with pytest.raises(TypeError):
        table["member"] = frozenset({ADM})  # pyright: ignore[reportIndexIssue]  # the write is the point


def test_unknown_scopes_are_quoted_so_a_blank_one_shows() -> None:
    with pytest.raises(ScopeError, match="unknown scopes: ''"):
        grant_scopes("human", "admin", frozenset({""}))
