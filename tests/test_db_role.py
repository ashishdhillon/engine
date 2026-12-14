"""Migration 001, the dure_app grants and verify_db_role."""

from __future__ import annotations

import uuid
from collections.abc import Callable, Iterator

import psycopg
import pytest
from psycopg import errors, sql

from dure_mem.errors import DbRoleError
from dure_mem.infra.postgres.migrate import apply_migrations
from dure_mem.infra.postgres.role_check import verify_db_role
from tests.db import SQL_DIR, DbUnderTest

# The ledgers dure_app may insert into but never change or remove rows from.
APPEND_ONLY_TABLES = ("releases", "decision_records", "decision_audit_log", "deletion_receipts")
CHECKED_TABLES = (*APPEND_ONLY_TABLES, "api_tokens", "principals")


@pytest.fixture
def role_name(fresh_db: DbUnderTest) -> Iterator[Callable[[], str]]:
    """Gives unique names for roles a test creates. Roles are cluster-wide, so they are dropped afterwards,
    newest first so that a member goes before the role it belongs to."""
    names: list[str] = []

    def new() -> str:
        names.append(f"dure_check_{uuid.uuid4().hex[:8]}")
        return names[-1]

    yield new
    with psycopg.connect(fresh_db.migrator_url, autocommit=True) as conn:
        for name in reversed(names):
            conn.execute(sql.SQL("DROP ROLE IF EXISTS {}").format(sql.Identifier(name)))


def test_001_applies_twice_to_an_empty_database(empty_db: DbUnderTest) -> None:
    with psycopg.connect(empty_db.migrator_url) as conn:
        assert apply_migrations(conn, SQL_DIR) == ["001_init_v0_1.sql"]
        apply_migrations(conn, SQL_DIR)
        tables = conn.execute("SELECT count(*) FROM pg_tables WHERE schemaname = 'public'").fetchone()
    assert tables == (20,)


def test_001_has_no_password() -> None:
    lines = (SQL_DIR / "001_init_v0_1.sql").read_text(encoding="utf-8").splitlines()
    code = [line.split("--", 1)[0] for line in lines]
    assert not any("PASSWORD" in line.upper() for line in code)


def test_dure_app_role_attributes(fresh_db: DbUnderTest) -> None:
    with psycopg.connect(fresh_db.migrator_url) as conn:
        row = conn.execute(
            "SELECT rolcanlogin, rolsuper, rolcreatedb, rolcreaterole, rolinherit, rolbypassrls"
            " FROM pg_roles WHERE rolname = 'dure_app'"
        ).fetchone()
    assert row == (True, False, False, False, False, False)


@pytest.mark.parametrize("table", APPEND_ONLY_TABLES)
@pytest.mark.parametrize("statement", ["UPDATE {} SET org_id = org_id", "DELETE FROM {}"])
def test_app_cannot_change_append_only_tables(fresh_db: DbUnderTest, table: str, statement: str) -> None:
    with psycopg.connect(fresh_db.app_url) as conn, pytest.raises(errors.InsufficientPrivilege):
        conn.execute(statement.format(table).encode())


@pytest.mark.parametrize(
    ("statement", "allowed"),
    [
        ("SELECT * FROM api_tokens", True),
        ("UPDATE api_tokens SET last_used_at = now()", True),
        ("UPDATE api_tokens SET revoked_at = now()", False),
        ("UPDATE api_tokens SET token_hash = token_hash", False),
        ("UPDATE api_tokens SET last_used_at = now(), scopes = scopes", False),
        (
            (
                "INSERT INTO api_tokens (token_id, token_hash, org_id, principal_id, kind, scopes, created_by)"
                " VALUES ('t', '\\x00', 'o', 'p', 'agent', '{memory:read}', 'x')"
            ),
            False,
        ),
        ("DELETE FROM api_tokens", False),
        ("SELECT * FROM principals", True),
        ("INSERT INTO principals (org_id, principal_id, team_id, role) VALUES ('o', 'p', 't', 'member')", False),
        ("UPDATE principals SET role = 'admin'", False),
        ("DELETE FROM principals", False),
    ],
)
def test_app_access_to_tokens_and_principals(fresh_db: DbUnderTest, statement: str, allowed: bool) -> None:
    with psycopg.connect(fresh_db.app_url) as conn:
        if allowed:
            conn.execute(statement.encode())
        else:
            with pytest.raises(errors.InsufficientPrivilege):
                conn.execute(statement.encode())


def test_verify_db_role_passes_for_dure_app(fresh_db: DbUnderTest) -> None:
    with psycopg.connect(fresh_db.app_url) as conn:
        verify_db_role(conn)


def test_verify_db_role_stops_a_superuser(fresh_db: DbUnderTest) -> None:
    with psycopg.connect(fresh_db.migrator_url) as conn, pytest.raises(DbRoleError) as caught:
        verify_db_role(conn)
    assert "super" in caught.value.problems


@pytest.mark.parametrize(
    ("grant", "problem"),
    [
        *[(f"GRANT UPDATE ON {t} TO dure_app", f"UPDATE (org_id) on {t}") for t in APPEND_ONLY_TABLES],
        *[(f"GRANT DELETE ON {t} TO dure_app", f"DELETE on {t}") for t in APPEND_ONLY_TABLES],
        ("GRANT UPDATE (decided_by) ON releases TO dure_app", "UPDATE (decided_by) on releases"),
        ("GRANT UPDATE (revoked_at) ON api_tokens TO dure_app", "UPDATE (revoked_at) on api_tokens"),
        ("GRANT INSERT ON api_tokens TO dure_app", "INSERT on api_tokens"),
        ("GRANT DELETE ON api_tokens TO dure_app", "DELETE on api_tokens"),
        ("GRANT INSERT ON principals TO dure_app", "INSERT on principals"),
        ("GRANT UPDATE (role) ON principals TO dure_app", "UPDATE (role) on principals"),
        ("GRANT DELETE ON principals TO dure_app", "DELETE on principals"),
        *[(f"GRANT TRUNCATE ON {t} TO dure_app", f"TRUNCATE on {t}") for t in APPEND_ONLY_TABLES],
        ("GRANT TRUNCATE ON api_tokens TO dure_app", "TRUNCATE on api_tokens"),
        ("GRANT TRUNCATE ON principals TO dure_app", "TRUNCATE on principals"),
        *[(f"GRANT REFERENCES ON {t} TO dure_app", f"REFERENCES on {t}") for t in CHECKED_TABLES],
        *[(f"GRANT TRIGGER ON {t} TO dure_app", f"TRIGGER on {t}") for t in CHECKED_TABLES],
    ],
)
def test_verify_db_role_stops_an_extra_privilege(fresh_db: DbUnderTest, grant: str, problem: str) -> None:
    # Table grants live in this test's database only, so they do not leak into other tests.
    with psycopg.connect(fresh_db.migrator_url) as conn:
        conn.execute(grant.encode())
        conn.commit()
    with psycopg.connect(fresh_db.app_url) as conn, pytest.raises(DbRoleError) as caught:
        verify_db_role(conn)
    assert problem in caught.value.problems


def test_verify_db_role_stops_missing_tables(empty_db: DbUnderTest) -> None:
    with psycopg.connect(empty_db.app_url) as conn, pytest.raises(DbRoleError) as caught:
        verify_db_role(conn)
    assert "table releases is missing" in caught.value.problems


def test_verify_db_role_stops_a_role_membership(fresh_db: DbUnderTest, role_name: Callable[[], str]) -> None:
    # A NOINHERIT member gets nothing through has_*_privilege, yet can SET ROLE to the table owner and
    # delete from an append-only table.
    member = sql.Identifier(role_name())
    with psycopg.connect(fresh_db.migrator_url, autocommit=True) as conn:
        owner = conn.execute("SELECT current_user").fetchone()
        assert owner is not None
        conn.execute(sql.SQL("CREATE ROLE {} NOLOGIN NOINHERIT").format(member))
        conn.execute(sql.SQL("GRANT {} TO {}").format(sql.Identifier(owner[0]), member))
        conn.execute(sql.SQL("SET ROLE {}").format(member))
        assert conn.execute("SELECT has_table_privilege('public.releases', 'DELETE')").fetchone() == (False,)
        with pytest.raises(DbRoleError) as caught:
            verify_db_role(conn)
    assert f"member of {owner[0]}" in caught.value.problems


def test_verify_db_role_reports_a_membership_once(fresh_db: DbUnderTest, role_name: Callable[[], str]) -> None:
    # From PostgreSQL 16 on, the same membership granted by two grantors is two rows in pg_auth_members.
    names = [role_name() for _ in range(4)]
    group, grantor_a, grantor_b, member = (sql.Identifier(name) for name in names)
    with psycopg.connect(fresh_db.migrator_url, autocommit=True) as conn:
        for role in (group, grantor_a, grantor_b, member):
            conn.execute(sql.SQL("CREATE ROLE {} NOLOGIN NOINHERIT").format(role))
        for grantor in (grantor_a, grantor_b):
            conn.execute(sql.SQL("GRANT {} TO {} WITH ADMIN OPTION").format(group, grantor))
            conn.execute(sql.SQL("GRANT {} TO {} GRANTED BY {}").format(group, member, grantor))
        rows = conn.execute("SELECT count(*) FROM pg_auth_members WHERE member = %s::regrole", (names[3],)).fetchone()
        assert rows == (2,)
        conn.execute(sql.SQL("SET ROLE {}").format(member))
        with pytest.raises(DbRoleError) as caught:
            verify_db_role(conn)
    assert caught.value.problems.count(f"member of {names[0]}") == 1


def test_verify_db_role_stops_a_login_as_another_role(fresh_db: DbUnderTest) -> None:
    # Logging in as the table owner and only switching to dure_app looks clean to every current_user check,
    # yet SET ROLE NONE returns to the owner.
    with psycopg.connect(fresh_db.migrator_url, options="-c role=dure_app") as conn:
        users = conn.execute("SELECT session_user::text, current_user::text").fetchone()
        assert users is not None
        assert users[1] == "dure_app"
        assert users[0] != "dure_app"
        with pytest.raises(DbRoleError) as caught:
            verify_db_role(conn)
    assert caught.value.problems == [f"logged in as {users[0]}, not as the checked role"]
