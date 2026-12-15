"""Database fixtures.

Isolation: each test gets its own database, cloned from a template that already has
sql/ applied. The grants in 001 name SCHEMA public, so a per-test schema would give dure_app no privileges;
a per-test database keeps 001 unchanged. Tests only see the fresh_db and empty_db fixtures, so switching
to another method changes this file alone.

DURE_TEST_DB_URL points at any database on the test server, connected as the migration role (a superuser
in compose.yaml and CI). Without it the database tests are skipped, except in CI where they fail.
"""

from __future__ import annotations

import fcntl
import os
import uuid
from collections.abc import Iterator

import psycopg
import pytest
from psycopg import conninfo, sql

from dure_mem.infra.postgres.migrate import apply_migrations
from tests.auth_world import World
from tests.db import SQL_DIR, DbUnderTest

APP_PASSWORD = "dure-app-test-password"


def _admin_url() -> str:
    url = os.environ.get("DURE_TEST_DB_URL")
    if not url:
        if os.environ.get("CI"):
            pytest.fail("DURE_TEST_DB_URL is not set")
        pytest.skip("DURE_TEST_DB_URL is not set")
    return url


def _with_db(url: str, dbname: str, **override: str) -> str:
    return conninfo.make_conninfo(url, dbname=dbname, **override)


def _create_db(admin_url: str, name: str, template: str | None = None) -> None:
    with psycopg.connect(admin_url, autocommit=True) as conn:
        query = sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name))
        if template:
            query = sql.SQL("{} TEMPLATE {}").format(query, sql.Identifier(template))
        conn.execute(query)


def _drop_db(admin_url: str, name: str) -> None:
    with psycopg.connect(admin_url, autocommit=True) as conn:
        conn.execute(sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(name)))


def _test_db(admin_url: str, name: str) -> DbUnderTest:
    return DbUnderTest(
        name=name,
        migrator_url=_with_db(admin_url, name),
        app_url=_with_db(admin_url, name, user="dure_app", password=APP_PASSWORD),
    )


@pytest.fixture(scope="session")
def template_db(tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> Iterator[str]:
    """One migrated template per xdist worker. dure_app is a cluster-wide role, so creating it and setting
    its password are serialised across workers with a file lock."""
    admin_url = _admin_url()
    name = f"dure_tpl_{worker_id}_{uuid.uuid4().hex[:8]}"
    lock_path = tmp_path_factory.getbasetemp().parent / "dure_template.lock"
    with lock_path.open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _create_db(admin_url, name)
        with psycopg.connect(_with_db(admin_url, name)) as conn:
            apply_migrations(conn, SQL_DIR)
            conn.execute(sql.SQL("ALTER ROLE dure_app PASSWORD {}").format(sql.Literal(APP_PASSWORD)))
            conn.commit()
        fcntl.flock(lock, fcntl.LOCK_UN)
    yield name
    _drop_db(admin_url, name)


@pytest.fixture
def fresh_db(template_db: str) -> Iterator[DbUnderTest]:
    """A migrated database for this test only, dropped afterwards."""
    admin_url = _admin_url()
    name = f"dure_t_{uuid.uuid4().hex[:12]}"
    _create_db(admin_url, name, template=template_db)
    yield _test_db(admin_url, name)
    _drop_db(admin_url, name)


@pytest.fixture
def empty_db(template_db: str) -> Iterator[DbUnderTest]:
    """An empty database (no migrations) for this test only. It waits for template_db so that dure_app
    already exists: a test applying 001 here must not race another worker creating the role."""
    admin_url = _admin_url()
    name = f"dure_e_{uuid.uuid4().hex[:12]}"
    _create_db(admin_url, name)
    yield _test_db(admin_url, name)
    _drop_db(admin_url, name)


@pytest.fixture
def world() -> World:
    return World()
