"""SQL runs only in the store, and the exceptions are the rows of tests/sql_registry.py. CI runs this."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.sql_check import SRC, Entry, sql_violations
from tests.sql_registry import REGISTRY

REPO = SRC.parents[1]


def test_source_tree_runs_sql_only_in_the_store() -> None:
    assert sql_violations(SRC, REGISTRY) == []


@pytest.mark.parametrize("entry", REGISTRY, ids=[entry.path for entry in REGISTRY])
def test_registry_row_names_an_existing_file(entry: Entry) -> None:
    assert (SRC / entry.path).is_file()


@pytest.mark.parametrize("entry", REGISTRY, ids=[entry.path for entry in REGISTRY])
def test_registry_row_gives_a_reason(entry: Entry) -> None:
    assert entry.reason.strip() != ""


@pytest.mark.parametrize("entry", REGISTRY, ids=[entry.path for entry in REGISTRY])
def test_registry_row_names_existing_tests(entry: Entry) -> None:
    assert entry.tests != ()
    assert [t for t in entry.tests if not (REPO / t).is_file()] == []


def _plant(tmp_path: Path, files: dict[str, str]) -> Path:
    root = tmp_path / "dure_mem"
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        _ = path.write_text(text, encoding="utf-8")
    return root


PLANTED_REGISTRY = (
    Entry(
        path="infra/postgres/registered.py",
        allows=frozenset({"raw_sql"}),
        reason="planted",
        allowed_callers=frozenset({"adapters/cli.py"}),
        tests=(),
    ),
    Entry(
        path="adapters/mcp/auth.py",
        allows=frozenset({"construct:CallerPrincipal"}),
        reason="planted",
        allowed_callers=frozenset(),
        tests=(),
    ),
)

VIOLATIONS = {
    "driver-import-in-app": ("app/bad.py", "import psycopg\n", "app/bad.py:1"),
    "driver-from-import-in-adapters": (
        "adapters/bad.py",
        "from psycopg_pool import ConnectionPool\n",
        "adapters/bad.py:1",
    ),
    "sql-string-in-adapters": ("adapters/bad.py", 'QUERY = "SELECT * FROM principals"\n', "adapters/bad.py:1"),
    "sql-update-only": ("adapters/bad.py", 'Q = "UPDATE ONLY principals SET role = %s"\n', "adapters/bad.py:1"),
    "sql-with-recursive": (
        "adapters/bad.py",
        'Q = "WITH RECURSIVE t AS (SELECT 1) SELECT * FROM t"\n',
        "adapters/bad.py:1",
    ),
    "sql-merge-into": ("adapters/bad.py", 'Q = "MERGE INTO principals p USING x ON true"\n', "adapters/bad.py:1"),
    "sql-in-f-string": ("app/bad.py", 'def q(t):\n    return f"DELETE FROM {t}"\n', "app/bad.py:2"),
    "execute-call-in-app": ("app/bad.py", "def run(conn):\n    conn.execute(q)\n", "app/bad.py:2"),
    "driver-import-outside-type-checking": (
        "infra/postgres/types.py",
        "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    pass\nelse:\n    import psycopg\n",
        "infra/postgres/types.py:5",
    ),
    "unregistered-driver-module-in-infra": (
        "infra/postgres/rogue.py",
        "import psycopg\n",
        "infra/postgres/rogue.py:1",
    ),
    "registered-module-imported-by-another-caller": (
        "adapters/mcp/server.py",
        "from dure_mem.infra.postgres import registered\n",
        "adapters/mcp/server.py:1",
    ),
    "registered-module-imported-relatively": (
        "infra/other.py",
        "from .postgres.registered import run\n",
        "infra/other.py:1",
    ),
    "caller-principal-built-outside-the-registry": (
        "adapters/mcp/tools.py",
        "from dure_mem.domain.models import CallerPrincipal\nP = CallerPrincipal(**args)\n",
        "adapters/mcp/tools.py:2",
    ),
    "internal-capability-built-in-adapters": (
        "adapters/mcp/tools.py",
        "from dure_mem.domain import models\nC = models.InternalCapability('seed', org, 'x')\n",
        "adapters/mcp/tools.py:2",
    ),
    "caller-principal-imported-under-another-name": (
        "adapters/mcp/tools.py",
        "from dure_mem.domain.models import CallerPrincipal as CP\nP = CP(**args)\n",
        "adapters/mcp/tools.py:1",
    ),
    "caller-principal-bound-to-another-name": (
        "adapters/mcp/tools.py",
        "from dure_mem.domain.models import CallerPrincipal\nmake = CallerPrincipal\n",
        "adapters/mcp/tools.py:2",
    ),
    "internal-capability-subclassed": (
        "adapters/mcp/tools.py",
        "from dure_mem.domain import models\nclass Cap(models.InternalCapability):\n    pass\n",
        "adapters/mcp/tools.py:2",
    ),
    "caller-principal-built-by-a-registry-row-without-that-allowance": (
        "infra/postgres/registered.py",
        "import psycopg\nP = CallerPrincipal()\n",
        "infra/postgres/registered.py:2",
    ),
}


@pytest.mark.parametrize("driver", ["psycopg", "psycopg_pool", "psycopg2", "asyncpg", "sqlite3", "sqlalchemy"])
def test_planted_driver_import_is_caught(tmp_path: Path, driver: str) -> None:
    root = _plant(tmp_path, {"app/bad.py": f"import {driver}\n"})

    assert sql_violations(root, PLANTED_REGISTRY) != []


@pytest.mark.parametrize("call", ["execute", "executemany"])
def test_planted_sql_call_is_caught(tmp_path: Path, call: str) -> None:
    root = _plant(tmp_path, {"app/bad.py": f"def run(conn, q):\n    conn.{call}(q)\n"})

    assert sql_violations(root, PLANTED_REGISTRY) != []


@pytest.mark.parametrize(("rel", "text", "where"), VIOLATIONS.values(), ids=VIOLATIONS.keys())
def test_planted_violation_is_caught(tmp_path: Path, rel: str, text: str, where: str) -> None:
    root = _plant(tmp_path, {rel: text})

    found = sql_violations(root, PLANTED_REGISTRY)

    assert [v for v in found if v.startswith(where)] != []


ALLOWED = {
    "access-path-module": ("infra/postgres/uow.py", 'import psycopg\nQ = "SELECT 1"\n'),
    "registered-module": ("infra/postgres/registered.py", 'import psycopg\nQ = "SELECT 1"\n'),
    "registered-module-from-allowed-caller": ("adapters/cli.py", "from dure_mem.infra.postgres import registered\n"),
    "allowed-constructor": ("adapters/mcp/auth.py", "P = CallerPrincipal(org_id='o')\n"),
    "driver-imported-for-a-type-only": (
        "infra/postgres/types.py",
        "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    import psycopg\ntype C = psycopg.Connection\n",
    ),
    "driver-imported-for-a-type-only-through-typing": (
        "infra/postgres/types.py",
        "import typing\nif typing.TYPE_CHECKING:\n    from psycopg import Connection\n",
    ),
    "docstring-mentioning-sql": ("app/doc.py", '"""SELECT the rows the caller may see."""\n'),
    "english-text-starting-with-a-keyword": ("app/msg.py", 'M = "update the token and retry"\n'),
    "class-definition": ("domain/models.py", "class CallerPrincipal:\n    pass\n"),
    "copy-of-a-dict": ("app/copy.py", "def f(d):\n    return d.copy()\n"),
    "plain-import-and-annotation": (
        "app/use.py",
        "from dure_mem.domain.models import CallerPrincipal\ndef f(c: CallerPrincipal) -> None:\n    x: CallerPrincipal = c\n",
    ),
    "alias-in-an-allowed-module": ("adapters/mcp/auth.py", "from dure_mem.domain.models import CallerPrincipal as CP\n"),
}


@pytest.mark.parametrize(("rel", "text"), ALLOWED.values(), ids=ALLOWED.keys())
def test_allowed_code_is_not_reported(tmp_path: Path, rel: str, text: str) -> None:
    root = _plant(tmp_path, {rel: text})

    assert sql_violations(root, PLANTED_REGISTRY) == []
