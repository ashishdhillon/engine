"""What migration 001 must and must not contain. The Git canon path (#22) adds its own author columns and
values in a migration of its own, so 001 has none of them."""

from __future__ import annotations

import psycopg
import pytest
from psycopg import errors

from tests.db import DbUnderTest

GIT_AUTHOR_COLUMNS = [
    ("principals", "canon_accounts"),
    ("principals", "is_external_author"),
    ("change_sets", "author_unverified"),
]
GIT_AUTHOR_VALUES = ["author_unverified", "author_verified", "rejected_author_unverified"]


def _seed_principal(conn: psycopg.Connection[tuple[object, ...]]) -> None:
    conn.execute("INSERT INTO principals (org_id, principal_id, team_id, role) VALUES ('o', 'p', 't', 'admin')")


@pytest.mark.parametrize(("kind", "allowed"), [("agent", True), ("human", True), ("ci", False)])
def test_token_kinds(fresh_db: DbUnderTest, kind: str, allowed: bool) -> None:
    with psycopg.connect(fresh_db.migrator_url) as conn:
        _seed_principal(conn)
        insert = (
            "INSERT INTO api_tokens (token_id, token_hash, org_id, principal_id, kind, scopes, created_by)"
            " VALUES ('t', '\\x00', 'o', 'p', %s, '{memory:read}', 'x')"
        )
        if allowed:
            conn.execute(insert, (kind,))
        else:
            with pytest.raises(errors.CheckViolation):
                conn.execute(insert, (kind,))


@pytest.mark.parametrize(
    ("source_kind", "allowed"),
    [("mcp_record", True), ("canon_doc", True), ("feedback", True), ("pr_body", False)],
)
def test_record_source_kinds(fresh_db: DbUnderTest, source_kind: str, allowed: bool) -> None:
    insert = (
        "INSERT INTO raw_records (org_id, scope_type, owner_id, source_kind, content_hmac, hmac_key_id)"
        " VALUES ('o', 'personal', 'p', %s, '\\x00', 'k1')"
    )
    with psycopg.connect(fresh_db.migrator_url) as conn:
        if allowed:
            conn.execute(insert, (source_kind,))
        else:
            with pytest.raises(errors.CheckViolation):
                conn.execute(insert, (source_kind,))


@pytest.mark.parametrize(("table", "column"), GIT_AUTHOR_COLUMNS)
def test_no_git_author_columns(fresh_db: DbUnderTest, table: str, column: str) -> None:
    with psycopg.connect(fresh_db.migrator_url) as conn:
        row = conn.execute(
            "SELECT count(*) FROM information_schema.columns"
            " WHERE table_schema = 'public' AND table_name = %s AND column_name = %s",
            (table, column),
        ).fetchone()
    assert row == (0,)


@pytest.mark.parametrize("value", GIT_AUTHOR_VALUES)
def test_no_git_author_values_in_constraints(fresh_db: DbUnderTest, value: str) -> None:
    with psycopg.connect(fresh_db.migrator_url) as conn:
        rows = conn.execute(
            "SELECT conrelid::regclass::text, conname FROM pg_constraint"
            " WHERE connamespace = 'public'::regnamespace AND pg_get_constraintdef(oid) LIKE %s",
            (f"%'{value}'%",),
        ).fetchall()
    assert rows == []
