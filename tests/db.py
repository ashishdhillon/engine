"""Shared test helpers for the database tests. Fixtures that use them live in conftest.py."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import psycopg
from psycopg import conninfo, sql

SQL_DIR = Path(__file__).resolve().parents[1] / "sql"


@dataclass(frozen=True)
class DbUnderTest:
    name: str
    migrator_url: str
    app_url: str


def with_db(url: str, dbname: str, **override: str) -> str:
    return conninfo.make_conninfo(url, dbname=dbname, **override)


@contextmanager
def temporary_database(admin_url: str, name: str, template: str | None = None) -> Generator[str]:
    """Create the database and drop it on the way out, also when the body raised."""
    create = sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name))
    if template is not None:
        create = sql.SQL("{} TEMPLATE {}").format(create, sql.Identifier(template))
    with psycopg.connect(admin_url, autocommit=True) as conn:
        _ = conn.execute(create)
    try:
        yield name
    finally:
        with psycopg.connect(admin_url, autocommit=True) as conn:
            _ = conn.execute(sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(name)))


def principal_insert(role: str) -> sql.Composed:
    """Insert principal p of team t in org o."""
    return sql.SQL("INSERT INTO principals (org_id, principal_id, team_id, role) VALUES ('o', 'p', 't', {})").format(
        sql.Literal(role)
    )


def api_token_insert(kind: str) -> sql.Composed:
    """Insert token t for principal p in org o."""
    return sql.SQL(
        "INSERT INTO api_tokens (token_id, token_hash, org_id, principal_id, kind, scopes, created_by)"
        " VALUES ('t', '\\x00', 'o', 'p', {}, '{{memory:read}}', 'x')"
    ).format(sql.Literal(kind))
