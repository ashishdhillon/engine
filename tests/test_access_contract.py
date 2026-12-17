"""The store's scope filter agrees with can_see_scope for every caller and every one of the 14 buckets.

The store's filter is SQL and can_see_scope is Python, written separately, so a mistake in either shows up
here as a mismatch. Each caller is one test case, and a failure lists the buckets that disagree.
"""

from __future__ import annotations

import psycopg
import pytest

from dure_mem.domain.access import can_see_scope
from dure_mem.domain.models import CallerPrincipal, ScopeRef
from dure_mem.infra.postgres.uow import PgStore
from tests.store_db import Seeded, buckets, caller, callers

# (caller, admin_review, number of buckets the oracle lets it see). The counts are stated here so that an
# oracle that sees nothing, or everything, fails before it is compared with the store.
CASES: list[tuple[CallerPrincipal, bool, int]] = [
    *((c, False, 3) for c in callers()),
    *((c, True, 7) for c in callers() if c.role == "admin"),
]
IDS = [f"{c.org_id}-{c.principal_id}-{c.role}{'-admin-review' if review else ''}" for c, review, _ in CASES]


def test_there_are_ten_caller_cases() -> None:
    assert len(CASES) == 10


def test_a_member_sees_exactly_their_personal_their_team_and_the_org(store: PgStore) -> None:
    with store.read_tx(caller()) as uow:
        rows = uow.knowledge.list_visible(uow.releases.current_id(), limit=100)

    assert sorted(_name(row.scope) for row in rows) == [
        "acme-org/org/*",
        "acme-org/personal/bob",
        "acme-org/team/team-a",
    ]


def test_seed_has_fourteen_buckets(seeded: Seeded) -> None:
    with psycopg.connect(seeded.db.migrator_url) as conn:
        row = conn.execute(
            "SELECT count(DISTINCT (org_id, scope_type, owner_id)) FROM knowledge_revisions"
        ).fetchone()

    assert row == (14,)


@pytest.mark.parametrize(("caller", "admin_review", "count"), CASES, ids=IDS)
def test_oracle_sees_the_stated_number_of_buckets(caller: CallerPrincipal, admin_review: bool, count: int) -> None:
    assert len([b for b in buckets() if can_see_scope(caller, b, admin_review=admin_review)]) == count


@pytest.mark.parametrize(("caller", "admin_review", "count"), CASES, ids=IDS)
def test_list_visible_matches_the_oracle(
    store: PgStore, caller: CallerPrincipal, admin_review: bool, count: int
) -> None:
    with store.read_tx(caller, admin_review=admin_review) as uow:
        rows = uow.knowledge.list_visible(uow.releases.current_id(), limit=100)

    expected = {b for b in buckets() if can_see_scope(caller, b, admin_review=admin_review)}
    assert sorted(map(_name, {row.scope for row in rows} ^ expected)) == []
    assert len(rows) == count


@pytest.mark.parametrize(("caller", "admin_review", "count"), CASES, ids=IDS)
def test_get_matches_the_oracle(
    seeded: Seeded, store: PgStore, caller: CallerPrincipal, admin_review: bool, count: int
) -> None:
    with store.read_tx(caller, admin_review=admin_review) as uow:
        release = uow.releases.current_id()
        found = {scope for scope, rev in seeded.revisions.items() if uow.knowledge.get(rev, release) is not None}

    expected = {b for b in buckets() if can_see_scope(caller, b, admin_review=admin_review)}
    assert sorted(map(_name, found ^ expected)) == []


def _name(scope: ScopeRef) -> str:
    return f"{scope.org_id}/{scope.scope_type}/{scope.owner_id}"
