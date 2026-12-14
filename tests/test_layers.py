"""Import rules between the layers of src/dure_mem, as the allowed-imports table in CONVENTIONS.md writes them.

CI runs this, so a breaking import fails the build. When a rule gets in the way, change the table in
CONVENTIONS.md and ALLOWED here together.
"""

from __future__ import annotations

import ast
import importlib.util
import sys
from collections.abc import Mapping
from pathlib import Path

import pytest

PACKAGE = "dure_mem"
SRC = Path(__file__).resolve().parents[1] / "src" / PACKAGE

# Each layer may import itself and the layers listed with it, and nothing else inside dure_mem.
ALLOWED: Mapping[str, frozenset[str]] = {
    "domain": frozenset({"domain", "errors"}),
    "ports": frozenset({"ports", "domain", "errors"}),
    "app": frozenset({"app", "domain", "ports", "errors"}),
    "infra": frozenset({"infra", "domain", "ports", "errors", "config"}),
    "adapters": frozenset({"adapters", "app", "ports", "domain", "errors"}),
    "config": frozenset({"config", "domain", "errors"}),
    "errors": frozenset({"errors"}),
}
# The entry points wire infra into the rest, so they may import every layer.
ENTRY_POINTS = frozenset({f"{PACKAGE}.adapters.mcp.server", f"{PACKAGE}.adapters.cli"})
NO_THIRD_PARTY = frozenset({"domain", "ports", "app"})


def _module_name(root: Path, path: Path) -> str:
    parts = [PACKAGE, *path.relative_to(root).with_suffix("").parts]
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def _is_module(root: Path, name: str) -> bool:
    rel = Path(*name.split(".")[1:])
    return (root / rel).with_suffix(".py").is_file() or (root / rel / "__init__.py").is_file()


def _imports(root: Path, path: Path) -> list[tuple[int, str]]:
    """(line, module) for every import; `from pkg import mod` names the submodule when mod is one."""
    module = _module_name(root, path)
    package = module if path.name == "__init__.py" else module.rpartition(".")[0]
    found: list[tuple[int, str]] = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), str(path))):
        if isinstance(node, ast.Import):
            found += [(node.lineno, alias.name) for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = importlib.util.resolve_name("." * node.level + (node.module or ""), package)
            for alias in node.names:
                sub = f"{base}.{alias.name}"
                inside = base.split(".")[0] == PACKAGE
                found.append((node.lineno, sub if inside and _is_module(root, sub) else base))
    return found


def _layer_of(name: str) -> str | None:
    """The layer a dure_mem module belongs to; None for the package root and for anything outside dure_mem."""
    parts = name.split(".")
    return parts[1] if parts[0] == PACKAGE and len(parts) > 1 else None


def layer_violations(root: Path) -> list[str]:
    violations: list[str] = []
    for path in sorted(root.rglob("*.py")):
        module = _module_name(root, path)
        layer = _layer_of(module)
        if layer is None or module in ENTRY_POINTS:
            continue
        for line, name in _imports(root, path):
            where = f"{path.relative_to(root.parent)}:{line} imports {name}"
            top = name.split(".")[0]
            if top != PACKAGE:
                if layer in NO_THIRD_PARTY and top not in sys.stdlib_module_names:
                    violations.append(f"{where}: {layer} may import only the standard library outside {PACKAGE}")
                continue
            target = _layer_of(name)
            if target not in ALLOWED.get(layer, frozenset()):
                violations.append(f"{where}: {layer} may not import {target or 'the package root'}")
    return violations


def test_source_tree_follows_the_layer_rules() -> None:
    assert layer_violations(SRC) == []


def _plant(tmp_path: Path, files: Mapping[str, str]) -> Path:
    root = tmp_path / PACKAGE
    base = {"__init__.py": "", "errors.py": "", "config.py": "", "infra/postgres/__init__.py": ""}
    for rel, text in {**base, **files}.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root


ALLOWED_IMPORTS = {
    "domain/ok.py": "from __future__ import annotations\nimport dataclasses\nfrom . import other\nfrom dure_mem import errors\n",
    "ports/ok.py": "from dure_mem.domain import d\nfrom dure_mem.errors import E\n",
    "app/ok.py": "from dure_mem.ports import y\nfrom dure_mem.domain import z\n",
    "infra/ok.py": "import psycopg\nfrom dure_mem.config import redact_url\nfrom dure_mem.ports import p\n",
    "adapters/ok.py": "import starlette\nfrom dure_mem.app import a\n",
    "adapters/cli.py": "from dure_mem.infra.postgres import connection\nfrom dure_mem import config\n",
    "adapters/mcp/server.py": "from dure_mem.infra import postgres\n",
}


def test_allowed_imports_and_entry_points_pass(tmp_path: Path) -> None:
    assert layer_violations(_plant(tmp_path, ALLOWED_IMPORTS)) == []


@pytest.mark.parametrize(
    ("rel", "text", "expected"),
    [
        (
            "domain/x.py",
            "import psycopg\n",
            "dure_mem/domain/x.py:1 imports psycopg: domain may import only the standard library outside dure_mem",
        ),
        ("domain/x.py", "from ..ports import p\n", "dure_mem/domain/x.py:1 imports dure_mem.ports: domain may not import ports"),
        (
            "ports/x.py",
            "from dure_mem.infra.postgres import connection\n",
            "dure_mem/ports/x.py:1 imports dure_mem.infra.postgres: ports may not import infra",
        ),
        (
            "app/x.py",
            "import httpx\n",
            "dure_mem/app/x.py:1 imports httpx: app may import only the standard library outside dure_mem",
        ),
        ("app/x.py", "from ..adapters import mcp\n", "dure_mem/app/x.py:1 imports dure_mem.adapters: app may not import adapters"),
        (
            "infra/x.py",
            "from dure_mem.adapters import mcp\n",
            "dure_mem/infra/x.py:1 imports dure_mem.adapters: infra may not import adapters",
        ),
        (
            "adapters/x.py",
            "from dure_mem.infra import postgres\n",
            "dure_mem/adapters/x.py:1 imports dure_mem.infra.postgres: adapters may not import infra",
        ),
        (
            "adapters/x.py",
            "from dure_mem import config\n",
            "dure_mem/adapters/x.py:1 imports dure_mem.config: adapters may not import config",
        ),
        (
            "config.py",
            "from dure_mem.infra.postgres import connection\n",
            "dure_mem/config.py:1 imports dure_mem.infra.postgres: config may not import infra",
        ),
        (
            "errors.py",
            "from dure_mem.domain import models\n",
            "dure_mem/errors.py:1 imports dure_mem.domain: errors may not import domain",
        ),
    ],
    ids=[
        "domain-third-party",
        "domain-ports",
        "ports-infra",
        "app-third-party",
        "app-adapters",
        "infra-adapters",
        "adapters-infra",
        "adapters-config",
        "config-infra",
        "errors-domain",
    ],
)
def test_an_import_outside_the_table_is_caught(tmp_path: Path, rel: str, text: str, expected: str) -> None:
    assert layer_violations(_plant(tmp_path, {rel: text})) == [expected]
