"""Migration 001, the dure_app grants and verify_db_role."""

import uuid
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import LiteralString

import psycopg
import pytest
from psycopg import errors, sql
from psycopg.abc import Query

from dure_mem.errors import DbRoleError
from dure_mem.infra.postgres import role_check
from dure_mem.infra.postgres.connection_type import Connection
from dure_mem.infra.postgres.migrate import apply_migrations
from dure_mem.infra.postgres.role_check import verify_db_role
from tests.db import SQL_DIR, DbUnderTest, api_token_insert, principal_insert, temporary_database, with_db

# The ledgers dure_app may insert into but never change or remove rows from.
APPEND_ONLY_TABLES = ("releases", "decision_records", "decision_audit_log", "deletion_receipts")
CHECKED_TABLES = (*APPEND_ONLY_TABLES, "api_tokens", "principals")


@pytest.fixture
def role_name(fresh_db: DbUnderTest) -> Iterator[Callable[[], str]]:
    """Gives unique names for roles a test creates. Roles are cluster-wide, so they are dropped afterwards,
    newest first so that a member goes before the role it belongs to. DROP OWNED first revokes what a test
    granted to a role, which DROP ROLE refuses to leave behind."""
    names: list[str] = []

    def new() -> str:
        names.append(f"dure_check_{uuid.uuid4().hex[:8]}")
        return names[-1]

    yield new
    with psycopg.connect(fresh_db.migrator_url, autocommit=True) as conn:
        for name in reversed(names):
            role = sql.Identifier(name)
            if conn.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (name,)).fetchone() is not None:
                conn.execute(sql.SQL("DROP OWNED BY {}").format(role))
            conn.execute(sql.SQL("DROP ROLE IF EXISTS {}").format(role))


def _public_tables(conn: Connection) -> list[str]:
    rows = conn.execute("SELECT tablename::text FROM pg_tables WHERE schemaname = 'public' ORDER BY 1").fetchall()
    return [str(name) for (name,) in rows]


def test_001_applies_twice_to_an_empty_database(empty_db: DbUnderTest) -> None:
    with psycopg.connect(empty_db.migrator_url) as conn:
        assert apply_migrations(conn, SQL_DIR) == ["001_init_v0_1.sql"]
        first = _public_tables(conn)
        assert apply_migrations(conn, SQL_DIR) == ["001_init_v0_1.sql"]
        second = _public_tables(conn)
    assert "releases" in first
    assert second == first


def test_a_failed_migration_leaves_no_database_behind(admin_url: str, tmp_path: Path) -> None:
    (tmp_path / "001_broken.sql").write_text("CREATE TABLE t (); SELECT * FROM no_such_table;", encoding="utf-8")
    name = f"dure_f_{uuid.uuid4().hex[:12]}"
    with (
        pytest.raises(errors.UndefinedTable),
        temporary_database(admin_url, name),
        psycopg.connect(with_db(admin_url, name)) as conn,
    ):
        apply_migrations(conn, tmp_path)
    with psycopg.connect(admin_url) as conn:
        assert conn.execute("SELECT count(*) FROM pg_database WHERE datname = %s", (name,)).fetchone() == (0,)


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
def test_app_cannot_change_append_only_tables(fresh_db: DbUnderTest, table: str, statement: LiteralString) -> None:
    with psycopg.connect(fresh_db.app_url) as conn, pytest.raises(errors.InsufficientPrivilege):
        conn.execute(sql.SQL(statement).format(sql.Identifier(table)))


@pytest.mark.parametrize(
    ("statement", "expectation"),
    [
        ("SELECT * FROM api_tokens", nullcontext()),
        ("UPDATE api_tokens SET last_used_at = now()", nullcontext()),
        ("UPDATE api_tokens SET revoked_at = now()", pytest.raises(errors.InsufficientPrivilege)),
        ("UPDATE api_tokens SET token_hash = token_hash", pytest.raises(errors.InsufficientPrivilege)),
        ("UPDATE api_tokens SET last_used_at = now(), scopes = scopes", pytest.raises(errors.InsufficientPrivilege)),
        (api_token_insert("agent"), pytest.raises(errors.InsufficientPrivilege)),
        ("DELETE FROM api_tokens", pytest.raises(errors.InsufficientPrivilege)),
        ("SELECT * FROM principals", nullcontext()),
        (principal_insert("member"), pytest.raises(errors.InsufficientPrivilege)),
        ("UPDATE principals SET role = 'admin'", pytest.raises(errors.InsufficientPrivilege)),
        ("DELETE FROM principals", pytest.raises(errors.InsufficientPrivilege)),
    ],
    ids=[
        "select-tokens",
        "update-last-used",
        "update-revoked",
        "update-hash",
        "update-last-used-and-scopes",
        "insert-token",
        "delete-tokens",
        "select-principals",
        "insert-principal",
        "update-role",
        "delete-principals",
    ],
)
def test_app_access_to_tokens_and_principals(
    fresh_db: DbUnderTest, statement: Query, expectation: AbstractContextManager[object]
) -> None:
    with psycopg.connect(fresh_db.app_url) as conn, expectation:
        conn.execute(statement)


def test_verify_db_role_passes_for_dure_app(fresh_db: DbUnderTest) -> None:
    with psycopg.connect(fresh_db.app_url) as conn:
        verify_db_role(conn)


def test_verify_db_role_stops_a_superuser_without_listing_each_privilege(fresh_db: DbUnderTest) -> None:
    with psycopg.connect(fresh_db.migrator_url) as conn, pytest.raises(DbRoleError) as caught:
        verify_db_role(conn)
    assert caught.value.problems == ("super", "createdb", "createrole", "bypassrls")


@pytest.mark.parametrize("attribute", ["createdb", "createrole", "bypassrls"])
def test_verify_db_role_stops_a_role_attribute(
    fresh_db: DbUnderTest, role_name: Callable[[], str], attribute: LiteralString
) -> None:
    role = sql.Identifier(role_name())
    with psycopg.connect(fresh_db.migrator_url, autocommit=True) as conn:
        conn.execute(sql.SQL("CREATE ROLE {} NOLOGIN NOINHERIT {}").format(role, sql.SQL(attribute.upper())))
        conn.execute(sql.SQL("SET ROLE {}").format(role))
        with pytest.raises(DbRoleError) as caught:
            verify_db_role(conn)
    assert attribute in caught.value.problems


def test_verify_db_role_lists_a_stray_grant_next_to_a_role_attribute(
    fresh_db: DbUnderTest, role_name: Callable[[], str]
) -> None:
    # Only a superuser holds every privilege; CREATEDB grants none, so a stray grant must still be listed.
    role = sql.Identifier(role_name())
    with psycopg.connect(fresh_db.migrator_url, autocommit=True) as conn:
        conn.execute(sql.SQL("CREATE ROLE {} NOLOGIN NOINHERIT CREATEDB").format(role))
        conn.execute(sql.SQL("GRANT DELETE ON releases TO {}").format(role))
        conn.execute(sql.SQL("SET ROLE {}").format(role))
        with pytest.raises(DbRoleError) as caught:
            verify_db_role(conn)
    assert "createdb" in caught.value.problems
    assert "DELETE on releases" in caught.value.problems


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
        *[(f"GRANT MAINTAIN ON {t} TO dure_app", f"MAINTAIN on {t}") for t in CHECKED_TABLES],
    ],
)
def test_verify_db_role_stops_an_extra_privilege(fresh_db: DbUnderTest, grant: LiteralString, problem: str) -> None:
    # Table grants live in this test's database only, so they do not leak into other tests.
    with psycopg.connect(fresh_db.migrator_url) as conn:
        conn.execute(grant)
    with psycopg.connect(fresh_db.app_url) as conn, pytest.raises(DbRoleError) as caught:
        verify_db_role(conn)
    assert problem in caught.value.problems


def test_verify_db_role_stops_a_server_older_than_the_minimum(
    fresh_db: DbUnderTest, monkeypatch: pytest.MonkeyPatch
) -> None:
    # No CI job runs an older server, so the minimum is raised above the one that runs here.
    monkeypatch.setattr(role_check, "_MIN_SERVER_VERSION_NUM", 990000)
    with psycopg.connect(fresh_db.app_url) as conn:
        found = conn.execute("SELECT current_setting('server_version_num')::int").fetchone()
        assert found is not None
        with pytest.raises(DbRoleError) as caught:
            verify_db_role(conn)
    major, minor = divmod(found[0], 10000)
    assert caught.value.problems == (f"PostgreSQL 99 or later is required, the server runs {major}.{minor}",)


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
    assert caught.value.problems == (f"logged in as {users[0]}, not as the checked role",)


def test_db_role_error_keeps_its_own_copy_of_the_problems() -> None:
    problems = ["super"]
    err = DbRoleError(problems)

    problems.append("member of owner")

    assert err.problems == ("super",)
