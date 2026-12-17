"""What migration 001 must and must not contain. The Git canon path (#22) adds its own author columns and
values in a migration of its own, so 001 has none of them."""

from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext

import psycopg
import pytest
from psycopg import errors

from tests.db import DbUnderTest, api_token_insert, principal_insert

GIT_AUTHOR_COLUMNS = [
    ("principals", "canon_accounts"),
    ("principals", "is_external_author"),
    ("change_sets", "author_unverified"),
]
GIT_AUTHOR_VALUES = ["author_unverified", "author_verified", "rejected_author_unverified"]


@pytest.mark.parametrize(
    ("kind", "expectation"),
    [("agent", nullcontext()), ("human", nullcontext()), ("ci", pytest.raises(errors.CheckViolation))],
    ids=["agent", "human", "ci"],
)
def test_token_kinds(fresh_db: DbUnderTest, kind: str, expectation: AbstractContextManager[object]) -> None:
    with psycopg.connect(fresh_db.migrator_url) as conn:
        conn.execute(principal_insert("admin"))
        with expectation:
            conn.execute(api_token_insert(kind))


@pytest.mark.parametrize(
    ("source_kind", "expectation"),
    [
        ("mcp_record", nullcontext()),
        ("canon_doc", nullcontext()),
        ("feedback", nullcontext()),
        ("pr_body", pytest.raises(errors.CheckViolation)),
    ],
    ids=["mcp_record", "canon_doc", "feedback", "pr_body"],
)
def test_record_source_kinds(
    fresh_db: DbUnderTest, source_kind: str, expectation: AbstractContextManager[object]
) -> None:
    insert = (
        "INSERT INTO raw_records (org_id, scope_type, owner_id, source_kind, content_hmac, hmac_key_id)"
        " VALUES ('o', 'personal', 'p', %s, '\\x00', 'k1')"
    )
    with psycopg.connect(fresh_db.migrator_url) as conn, expectation:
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


@pytest.mark.parametrize(
    ("status", "hold_reason", "claim_text", "quote_text", "allowed"),
    [
        ("active", None, None, "q", False),
        ("active", None, "c", None, False),
        ("active", None, None, None, False),
        ("held", "quote_lost", None, None, False),
        ("held", "source_deleted", None, None, True),
        ("deleted", None, None, None, True),
        ("active", None, "c", "q", True),
    ],
    ids=[
        "active-without-claim",
        "active-without-quote",
        "active-without-either",
        "quote-lost-without-body",
        "source-deleted-without-body",
        "deleted-without-body",
        "active-with-body",
    ],
)
# One argument per parametrize column, as pytest passes them.
def test_only_deleted_and_source_deleted_revisions_lack_a_body(  # noqa: PLR0913, PLR0917
    fresh_db: DbUnderTest,
    status: str,
    hold_reason: str | None,
    claim_text: str | None,
    quote_text: str | None,
    allowed: bool,
) -> None:
    insert = (
        "INSERT INTO knowledge_revisions (knowledge_id, rev_no, org_id, scope_type, owner_id, claim_text, quote_text,"
        " quote_norm_hmac, status, hold_reason, from_release_id) VALUES (1, 1, 'o', 'org', '*', %s, %s, '\\x00', %s, %s, %s)"
    )
    with psycopg.connect(fresh_db.migrator_url) as conn:
        row = conn.execute(
            "INSERT INTO releases (org_id, release_seq, release_action, decided_by)"
            " VALUES ('o', 0, 'init', 'engine') RETURNING release_id"
        ).fetchone()
        assert row is not None
        values = (claim_text, quote_text, status, hold_reason, row[0])
        if allowed:
            conn.execute(insert, values)
        else:
            with pytest.raises(errors.CheckViolation):
                conn.execute(insert, values)
