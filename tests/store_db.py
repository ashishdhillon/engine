"""Helpers for the store tests: the 14-bucket seed, an app-role store and ways to disturb its connections.

The seed is written with the migration role. It is built here, not with the operator's seed-org command,
because the buckets need one knowledge revision per scope and seed-org creates no scoped rows.

Every org reuses the same team and principal ids, so a missing org condition shows up as a leak.
"""

from __future__ import annotations

import time
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass, replace

import psycopg

from dure_mem.config import PoolSettings
from dure_mem.domain.models import CallerPrincipal, ScopeRef
from dure_mem.domain.tokens import Role
from dure_mem.infra.postgres.connection_type import Connection
from dure_mem.infra.postgres.pool import Pool, open_pool
from dure_mem.infra.postgres.uow import PgStore
from tests.db import DbUnderTest

ORGS = ("acme-org", "globex-org")
# (team, principal, role); the same rows in every org.
MEMBERS: tuple[tuple[str, str, Role], ...] = (
    ("team-a", "alice", "admin"),
    ("team-a", "bob", "member"),
    ("team-b", "carol", "reviewer"),
    ("team-b", "dave", "member"),
)
TEAMS = ("team-a", "team-b")

# Short timeouts keep the lock and checkout tests fast; test_pool.py checks the real defaults.
TEST_SETTINGS = PoolSettings(min_size=1, max_size=2, checkout_timeout_s=2.0, lock_timeout_s=0.2)
# One connection, so the next checkout is certainly the connection the previous transaction used.
ONE_CONNECTION = PoolSettings(min_size=1, max_size=1, checkout_timeout_s=2.0, lock_timeout_s=0.2)


@dataclass(frozen=True)
class Seeded:
    db: DbUnderTest
    revisions: dict[ScopeRef, int]  # the revision id of each bucket


def buckets() -> list[ScopeRef]:
    """Per org: personal 4 + team 2 + org 1."""
    return [
        scope
        for org in ORGS
        for scope in (
            *(ScopeRef(org, "personal", principal) for _, principal, _ in MEMBERS),
            *(ScopeRef(org, "team", team) for team in TEAMS),
            ScopeRef(org, "org", "*"),
        )
    ]


def callers() -> list[CallerPrincipal]:
    return [
        CallerPrincipal(
            org_id=org,
            principal_id=principal,
            team_id=team,
            role=role,
            token_kind="human",
            scopes=frozenset({"memory:read"}),
        )
        for org in ORGS
        for team, principal, role in MEMBERS
    ]


def caller(org: str = "acme-org", principal: str = "bob") -> CallerPrincipal:
    return next(c for c in callers() if c.org_id == org and c.principal_id == principal)


def with_role(base: CallerPrincipal, role: Role) -> CallerPrincipal:
    return replace(base, role=role)


def seed(migrator_url: str) -> dict[ScopeRef, int]:
    """Principals, the releases and pointer of each org, and one live revision per bucket.
    Returns the revision id of each bucket.

    Release ids are global. Each org's pointer ends on a release made after every org's revisions, so a pinned
    release is above the rows of both orgs and only the org condition keeps the other org's rows out."""
    with psycopg.connect(migrator_url) as conn:
        for org in ORGS:
            _ = conn.cursor().executemany(
                "INSERT INTO principals (org_id, principal_id, team_id, role) VALUES (%s, %s, %s, %s)",
                [(org, principal, team, role) for team, principal, role in MEMBERS],
            )
            init = add_release(conn, org)
            _ = conn.execute("INSERT INTO release_pointers (org_id, current_release_id) VALUES (%s, %s)", (org, init))
        revisions = {
            scope: add_revision(conn, scope, from_release=current_release(conn, scope.org_id)) for scope in buckets()
        }
        for org in ORGS:
            top = add_release(conn, org)
            _ = conn.execute("UPDATE release_pointers SET current_release_id = %s WHERE org_id = %s", (top, org))
        return revisions


def _int(value: object) -> int:
    assert isinstance(value, int)
    return value


def _first_int(row: tuple[object, ...] | None) -> int:
    assert row is not None
    return _int(row[0])


def current_release(conn: Connection, org: str) -> int:
    return _first_int(
        conn.execute("SELECT current_release_id FROM release_pointers WHERE org_id = %s", (org,)).fetchone()
    )


def add_release(conn: Connection, org: str) -> int:
    """The org's next release: init when it has none, otherwise a hold release on top of the last one.
    The pointer is not moved."""
    last = conn.execute(
        "SELECT release_id, release_seq FROM releases WHERE org_id = %s ORDER BY release_seq DESC LIMIT 1", (org,)
    ).fetchone()
    parent, seq, action = (None, 0, "init") if last is None else (_int(last[0]), _int(last[1]) + 1, "hold")
    row = conn.execute(
        "INSERT INTO releases (org_id, release_seq, parent_release_id, release_action, decided_by)"
        " VALUES (%s, %s, %s, %s, 'engine') RETURNING release_id",
        (org, seq, parent, action),
    ).fetchone()
    return _first_int(row)


def add_revision(
    conn: Connection,
    scope: ScopeRef,
    *,
    from_release: int,
    to_release: int | None = None,
    status: str = "active",
) -> int:
    text = f"{scope.org_id}/{scope.scope_type}/{scope.owner_id}"
    row = conn.execute(
        "INSERT INTO knowledge_revisions (knowledge_id, rev_no, org_id, scope_type, owner_id, claim_text,"
        " quote_text, quote_norm_hmac, status, from_release_id, to_release_id)"
        " VALUES (nextval('knowledge_id_seq'), 1, %s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING revision_id",
        (scope.org_id, scope.scope_type, scope.owner_id, text, text, text.encode(), status, from_release, to_release),
    ).fetchone()
    return _first_int(row)


@contextmanager
def open_store(app_url: str, settings: PoolSettings = TEST_SETTINGS) -> Generator[tuple[PgStore, Pool]]:
    pool = open_pool(app_url, settings)
    try:
        yield PgStore(pool, transaction_timeout_s=settings.transaction_timeout_s), pool
    finally:
        pool.close()


def terminate_app_connections(migrator_url: str, dbname: str) -> None:
    """Kill every dure_app backend on dbname and wait until they are gone."""
    with psycopg.connect(migrator_url, autocommit=True) as conn:
        query = "FROM pg_stat_activity WHERE usename = 'dure_app' AND datname = %s"
        _ = conn.execute(f"SELECT pg_terminate_backend(pid) {query}", (dbname,))
        for _ in range(100):
            row = conn.execute(f"SELECT count(*) {query}", (dbname,)).fetchone()
            if row is not None and row[0] == 0:
                return
            time.sleep(0.02)
        raise AssertionError("dure_app backends did not exit")


@contextmanager
def pointer_locked(migrator_url: str, org: str) -> Generator[None]:
    """Hold the org's release pointer row lock from another session."""
    with psycopg.connect(migrator_url) as conn:
        _ = conn.execute("SELECT 1 FROM release_pointers WHERE org_id = %s FOR UPDATE", (org,))
        yield
        conn.rollback()
