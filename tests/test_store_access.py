"""What the store admits, what its repositories return, and what it never puts in a session setting."""

from __future__ import annotations

import math
import threading
import time
from types import SimpleNamespace
from typing import cast

import psycopg
import pytest

from dure_mem.config import PoolSettings
from dure_mem.domain.access import can_see_scope
from dure_mem.domain.models import CallerPrincipal, InternalCapability, ScopeRef
from dure_mem.domain.tokens import Role
from dure_mem.errors import StoreAccessError, StoreError
from dure_mem.infra.postgres.repos import PgKnowledge
from dure_mem.infra.postgres.session import Session
from dure_mem.infra.postgres.uow import LocalSetting, PgStore
from dure_mem.ports.store import StorePort
from tests.store_db import (
    ONE_CONNECTION,
    Seeded,
    add_release,
    add_revision,
    buckets,
    caller,
    current_release,
    open_store,
    with_role,
)


def test_pg_store_is_a_store_port(store: PgStore) -> None:
    port: StorePort = store

    assert port is store


def test_write_tx_rejects_a_missing_caller(seeded: Seeded) -> None:
    with open_store(seeded.db.app_url) as (store, _), pytest.raises(StoreAccessError):  # noqa: SIM117
        with store.write_tx(cast(CallerPrincipal, cast(object, None))):
            pass


def test_read_tx_rejects_an_object_that_only_looks_like_a_caller(seeded: Seeded) -> None:
    lookalike = SimpleNamespace(**vars(caller()))

    with open_store(seeded.db.app_url) as (store, _), pytest.raises(StoreAccessError):  # noqa: SIM117
        with store.read_tx(cast(CallerPrincipal, cast(object, lookalike))):
            pass


def test_a_refused_caller_takes_no_connection(seeded: Seeded) -> None:
    with open_store(seeded.db.app_url) as (store, pool):
        with pytest.raises(StoreAccessError), store.read_tx(cast(CallerPrincipal, cast(object, None))):
            pass

        assert pool.get_stats().get("requests_num", 0) == 0


@pytest.mark.parametrize("role", ["member", "reviewer"])
@pytest.mark.parametrize("kind", ["read", "write"])
def test_admin_review_is_refused_for_a_non_admin(store: PgStore, role: Role, kind: str) -> None:
    who = with_role(caller(), role)
    tx = store.read_tx if kind == "read" else store.write_tx

    with pytest.raises(StoreAccessError, match="admin review"), tx(who, admin_review=True):
        pass


@pytest.mark.parametrize(
    "admin_review", ["false", "no", 1, 0, None], ids=["false-text", "no-text", "one", "zero", "none"]
)
@pytest.mark.parametrize("kind", ["read", "write"])
def test_admin_review_that_is_not_a_bool_is_refused_before_a_connection_is_taken(
    seeded: Seeded, kind: str, admin_review: object
) -> None:
    # An admin, so a value read by truthiness would open the whole org.
    admin = with_role(caller(), "admin")
    with open_store(seeded.db.app_url) as (store, pool):
        tx = store.read_tx if kind == "read" else store.write_tx
        with pytest.raises(StoreAccessError, match=r"^admin_review must be a bool, got "), tx(
            admin, admin_review=cast(bool, admin_review)
        ):
            pass

        assert pool.get_stats().get("requests_num", 0) == 0


def test_scope_filter_opens_the_whole_org_only_for_admin_review_true(seeded: Seeded) -> None:
    # Session is built here directly, past _admit, to check the filter's own test of the flag.
    admin = with_role(caller(), "admin")
    with psycopg.connect(seeded.db.app_url) as conn:
        release = current_release(conn, "acme-org")
        session = Session(
            conn,
            admin,
            admin_review=cast(bool, cast(object, 1)),
            writing=False,
            deadline=math.inf,
            clock=time.monotonic,
        )
        seen = {r.scope for r in PgKnowledge(session).list_visible(release, limit=100)}

    assert seen == {b for b in buckets() if can_see_scope(admin, b)}


def test_write_tx_refuses_a_capability_for_another_org(store: PgStore) -> None:
    capability = InternalCapability("auto_confirm", "globex-org", "test")

    with pytest.raises(StoreAccessError, match="org"), store.write_tx(caller(), internal_capability=capability):
        pass


def test_write_tx_accepts_a_capability_for_the_caller_org(store: PgStore) -> None:
    capability = InternalCapability("auto_confirm", "acme-org", "test")

    with store.write_tx(caller(), internal_capability=capability) as uow:
        assert uow.caller == caller()


@pytest.mark.parametrize(
    "capability",
    [SimpleNamespace(kind="auto_confirm", org_id="acme-org", reason="test"), "auto_confirm"],
    ids=["look-alike", "string"],
)
def test_write_tx_refuses_an_internal_capability_that_is_not_one(seeded: Seeded, capability: object) -> None:
    with open_store(seeded.db.app_url) as (store, pool):
        refused = "^the internal capability must be an InternalCapability$"
        with pytest.raises(StoreAccessError, match=refused), store.write_tx(
            caller(), internal_capability=cast(InternalCapability, capability)
        ):
            pass

        assert pool.get_stats().get("requests_num", 0) == 0


def test_commit_release_lock_returns_the_release_it_locked(seeded: Seeded, store: PgStore) -> None:
    with psycopg.connect(seeded.db.migrator_url) as conn:
        expected = current_release(conn, "acme-org")

    with store.write_tx(caller()) as uow:
        locked = uow.commit_release_lock()

    assert locked == expected


def test_commit_release_lock_reads_the_pointer_after_the_lock_is_granted(seeded: Seeded) -> None:
    # Another session moves the pointer while holding its lock. The write waits, and the release it gets is
    # the one committed by that session, not the one in effect when it started waiting.
    settings = PoolSettings(min_size=1, max_size=1, checkout_timeout_s=2.0, lock_timeout_s=5.0)
    locked: list[int] = []
    with open_store(seeded.db.app_url, settings) as (store, _), psycopg.connect(seeded.db.migrator_url) as mover:
        moved_to = add_release(mover, "acme-org")
        _ = mover.execute("SELECT 1 FROM release_pointers WHERE org_id = 'acme-org' FOR UPDATE")
        _ = mover.execute("UPDATE release_pointers SET current_release_id = %s WHERE org_id = 'acme-org'", (moved_to,))

        def write() -> None:
            with store.write_tx(caller()) as uow:
                locked.append(uow.commit_release_lock())

        writer = threading.Thread(target=write)
        writer.start()
        time.sleep(0.3)
        mover.commit()
        writer.join(timeout=5)

    assert locked == [moved_to]


def test_read_tx_refuses_a_row_lock(store: PgStore) -> None:
    with pytest.raises(StoreError) as caught, store.read_tx(caller()) as uow:
        uow.commit_release_lock()

    assert caught.value.sqlstate == "25006"


def test_write_tx_locks_only_the_caller_org_pointer(seeded: Seeded, store: PgStore) -> None:
    with store.write_tx(caller("globex-org", "bob")) as uow, psycopg.connect(seeded.db.migrator_url) as other:
        uow.commit_release_lock()

        row = other.execute("SELECT 1 FROM release_pointers WHERE org_id = 'acme-org' FOR UPDATE NOWAIT").fetchone()

    assert row == (1,)


def test_write_tx_locks_the_pointer_of_the_second_org(seeded: Seeded, store: PgStore) -> None:
    with store.write_tx(caller("globex-org", "bob")) as uow, psycopg.connect(seeded.db.migrator_url) as other:
        uow.commit_release_lock()

        with pytest.raises(psycopg.errors.LockNotAvailable):
            _ = other.execute("SELECT 1 FROM release_pointers WHERE org_id = 'globex-org' FOR UPDATE NOWAIT")


def test_a_unit_of_work_offers_no_way_to_end_its_transaction(store: PgStore) -> None:
    with store.read_tx(caller()) as uow:
        public = sorted(name for name in dir(uow) if not name.startswith("_"))

    assert public == [
        "admin_review",
        "caller",
        "commit_release_lock",
        "embed_cache",
        "index",
        "internal_capability",
        "knowledge",
        "releases",
        "set_local",
    ]


def test_write_tx_holds_the_pointer_lock_until_it_ends(seeded: Seeded, store: PgStore) -> None:
    with store.write_tx(caller()) as uow, psycopg.connect(seeded.db.migrator_url) as other:
        uow.commit_release_lock()

        with pytest.raises(psycopg.errors.LockNotAvailable):
            _ = other.execute("SELECT 1 FROM release_pointers WHERE org_id = 'acme-org' FOR UPDATE NOWAIT")


def test_write_tx_releases_the_pointer_lock_at_exit(seeded: Seeded, store: PgStore) -> None:
    with store.write_tx(caller()) as uow:
        uow.commit_release_lock()

    with psycopg.connect(seeded.db.migrator_url) as other:
        row = other.execute("SELECT 1 FROM release_pointers WHERE org_id = 'acme-org' FOR UPDATE NOWAIT").fetchone()

    assert row == (1,)


def _release_window(seeded: Seeded) -> dict[str, int]:
    """In bob's team scope: a revision added at r1, one closed at r1, and one retracted at r0, beside the
    seed's revision that is live at both releases."""
    scope = ScopeRef("acme-org", "team", "team-a")
    with psycopg.connect(seeded.db.migrator_url) as conn:
        r0 = current_release(conn, "acme-org")
        r1 = add_release(conn, "acme-org")
        return {
            "r0": r0,
            "r1": r1,
            "live": seeded.revisions[scope],
            "added_at_r1": add_revision(conn, scope, from_release=r1),
            "closed_at_r1": add_revision(conn, scope, from_release=r0, to_release=r1),
            "retracted": add_revision(conn, scope, from_release=r0, status="retracted"),
        }


@pytest.mark.parametrize(
    ("pin", "expected"),
    [("r0", {"live", "closed_at_r1"}), ("r1", {"live", "added_at_r1"})],
    ids=["pinned-at-r0", "pinned-at-r1"],
)
def test_list_visible_returns_only_revisions_live_at_the_pinned_release(
    seeded: Seeded, store: PgStore, pin: str, expected: set[str]
) -> None:
    ids = _release_window(seeded)
    names = {rev: name for name, rev in ids.items() if name not in ("r0", "r1")}

    with store.read_tx(caller()) as uow:
        rows = uow.knowledge.list_visible(ids[pin], limit=100)

    team_rows = {names[row.revision_id] for row in rows if row.revision_id in names}
    assert team_rows == expected


def test_list_visible_rejects_a_limit_below_one(store: PgStore) -> None:
    with pytest.raises(ValueError, match="limit"), store.read_tx(caller()) as uow:
        _ = uow.knowledge.list_visible(uow.releases.current_id(), limit=0)


@pytest.mark.parametrize("target", ["hidden", "missing"])
def test_get_returns_none_for_a_hidden_or_missing_revision(seeded: Seeded, store: PgStore, target: str) -> None:
    hidden = seeded.revisions[ScopeRef("acme-org", "personal", "alice")]
    revision_id = hidden if target == "hidden" else hidden + 10_000

    with store.read_tx(caller()) as uow:
        found = uow.knowledge.get(revision_id, uow.releases.current_id())

    assert found is None


# The names an implementation would use to pass the caller to SQL through settings. Custom settings never
# appear in pg_settings, so each is read with current_setting(name, true): NULL when it was never set, "" once
# a SET LOCAL of it has ended.
IDENTITY_SETTINGS = ("dure.org_id", "dure.principal_id", "dure.team_id", "dure.role", "dure.admin_review")


def test_no_session_setting_holds_the_caller_identity_after_a_transaction(seeded: Seeded) -> None:
    with open_store(seeded.db.app_url, ONE_CONNECTION) as (store, pool):
        with store.write_tx(caller()) as uow:
            uow.commit_release_lock()

        with pool.connection() as conn:
            rows = conn.execute(
                "SELECT name, current_setting(name, true) FROM unnest(%s::text[]) AS name", (list(IDENTITY_SETTINGS),)
            ).fetchall()

    assert [(name, value) for name, value in rows if value not in (None, "")] == []


def test_set_local_rejects_a_name_outside_the_allow_list(store: PgStore) -> None:
    with pytest.raises(ValueError, match=r"dure\.org_id"), store.read_tx(caller()) as uow:
        _ = uow.set_local(cast(LocalSetting, cast(object, "dure.org_id")), "acme-org")
