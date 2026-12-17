"""The static check behind tests/test_raw_sql.py: where SQL may run and who may build an identity.

Rules, applied to every module under src/dure_mem:
- A module may import a database driver, hold SQL text or call .execute/.executemany only when it is on the
  store's access path (ACCESS_PATH, the modules that run queries in a unit of work bound to a CallerPrincipal)
  or a registry row allows it raw SQL.
  A driver imported in the body of `if TYPE_CHECKING:` does not count: that import never runs, so the module
  can name the driver's types but cannot reach the database through it.
- A registered module may be imported only by the callers its row lists.
- CallerPrincipal and InternalCapability may be called, imported under another name, bound to another name or
  subclassed only in a module whose row allows constructing them.

It reads source, not runtime behavior, so it catches common mistakes, not deliberate bypasses. Its job is to
make every known exception a reviewed registry row. It does not see, for example:
- an attribute chain such as postgres.migrate.run after importing the package, importlib or __import__;
- getattr(cursor, "execute"), or a query run through a cursor or connection the module receives without
  importing a driver, by a method other than .execute/.executemany: psycopg's cursor.stream(), asyncpg's
  fetch(), fetchrow() and fetchval(). Matching those names alone would report unrelated methods, so
  SQL_CALLS keeps to the two;
- a driver missing from DRIVERS, or lower-case SQL text passed to a method other than .execute;
- a guarded constructor bound to another name by tuple assignment (a, b = CallerPrincipal, 1), an
  assignment expression (P = (m := CallerPrincipal)) or a default argument (def f(c=CallerPrincipal)), or
  passed as an argument;
- dataclasses.replace on an existing principal.

SQL text is recognised by upper-case statement openings. CREATE, ALTER, DROP, GRANT, REVOKE, TRUNCATE and COPY
match on the verb alone, so English text such as "COPY failed, retry" is reported as SQL; telling them apart
would take a SQL parser.
"""

from __future__ import annotations

import ast
import importlib.util
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

PACKAGE = "dure_mem"
SRC = Path(__file__).resolve().parents[1] / "src" / PACKAGE

ACCESS_PATH = frozenset(
    {"infra/postgres/pool.py", "infra/postgres/session.py", "infra/postgres/uow.py", "infra/postgres/repos.py"}
)
DRIVERS = frozenset({"psycopg", "psycopg_pool", "psycopg2", "asyncpg", "sqlite3", "sqlalchemy"})
SQL_CALLS = frozenset({"execute", "executemany"})
GUARDED_CONSTRUCTORS = frozenset({"CallerPrincipal", "InternalCapability"})

# Upper-case statement openings only, so English text such as "update the token" is not taken for SQL.
_SQL_TEXT = re.compile(
    r"^\s*(SELECT\s|INSERT\s+INTO\s|UPDATE\s+(?:ONLY\s+)?\S+\s+SET\s|DELETE\s+FROM\s|MERGE\s+INTO\s"
    + r"|WITH\s+(?:RECURSIVE\s+)?\S+\s+AS\s*\(|CREATE\s|ALTER\s|DROP\s|TRUNCATE\s|GRANT\s|REVOKE\s|COPY\s"
    + r"|SET\s+(LOCAL\s+)?\S+\s*(=|TO\s))"
)

Allowance = Literal["raw_sql", "construct:CallerPrincipal", "construct:InternalCapability"]


_NONE: frozenset[int] = frozenset()


@dataclass(frozen=True)
class Entry:
    """One reviewed exception. path and allowed_callers are relative to src/dure_mem. tests, relative to the
    repository root, name the tests that cover the exception; the check confirms that they exist, not what
    they assert."""

    path: str
    allows: frozenset[Allowance]
    reason: str
    allowed_callers: frozenset[str]
    tests: tuple[str, ...]


@dataclass(frozen=True)
class _Source:
    rel: str
    module: str
    tree: ast.Module


def _read(root: Path, path: Path) -> _Source:
    rel = path.relative_to(root).as_posix()
    return _Source(rel=rel, module=_module_of(rel), tree=ast.parse(path.read_text(encoding="utf-8"), str(path)))


def _module_of(rel: str) -> str:
    parts = [PACKAGE, *Path(rel).with_suffix("").parts]
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def _imports(source: _Source, skip: frozenset[int] = _NONE) -> Iterator[tuple[int, list[str]]]:
    """Each import statement, except those whose id is in skip, with the module names it can bind, so that
    `from pkg import mod` names both pkg and pkg.mod."""
    is_package = source.rel.endswith("__init__.py")
    package = source.module if is_package else source.module.rpartition(".")[0]
    for node in ast.walk(source.tree):
        if id(node) in skip:
            continue
        if isinstance(node, ast.Import):
            yield node.lineno, [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = importlib.util.resolve_name("." * node.level + (node.module or ""), package)
            yield node.lineno, [base, *(f"{base}.{alias.name}" for alias in node.names)]


def _docstring_ids(tree: ast.Module) -> set[int]:
    owners = [tree, *(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef))]
    return {
        id(owner.body[0].value)
        for owner in owners
        if owner.body
        and isinstance(owner.body[0], ast.Expr)
        and isinstance(owner.body[0].value, ast.Constant)
        and isinstance(owner.body[0].value.value, str)
    }


def _type_checking_imports(tree: ast.Module) -> frozenset[int]:
    """The import statements in the body of an `if TYPE_CHECKING:` block. They never run, so a driver named
    there is used for a type only and cannot reach the database."""
    return frozenset(
        id(child)
        for node in ast.walk(tree)
        if isinstance(node, ast.If)
        and isinstance(node.test, ast.Name | ast.Attribute)
        and (node.test.id if isinstance(node.test, ast.Name) else node.test.attr) == "TYPE_CHECKING"
        for stmt in node.body
        for child in ast.walk(stmt)
        if isinstance(child, ast.Import | ast.ImportFrom)
    )


def _sql_uses(source: _Source) -> Iterator[tuple[int, str]]:
    type_only = _type_checking_imports(source.tree)
    for line, names in _imports(source, skip=type_only):
        drivers = sorted({name.split(".")[0] for name in names} & DRIVERS)
        if drivers:
            yield line, f"imports the database driver {drivers[0]}"
    docstrings = _docstring_ids(source.tree)
    for node in ast.walk(source.tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings:
            if _SQL_TEXT.match(node.value):
                yield node.lineno, "holds SQL text"
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in SQL_CALLS:
            yield node.lineno, f"calls .{node.func.attr}()"


def _guarded_name(node: ast.expr) -> str | None:
    match node:
        case ast.Name(id=name) | ast.Attribute(attr=name) if name in GUARDED_CONSTRUCTORS:
            return name
        case _:
            return None


def _constructions(source: _Source) -> Iterator[tuple[int, str, str]]:
    """Each place that builds a guarded value or gives its class a way to be built elsewhere."""
    for node in ast.walk(source.tree):
        match node:
            case ast.Call(func=func) if (name := _guarded_name(func)) is not None:
                yield node.lineno, name, "constructs"
            case ast.ImportFrom(names=aliases):
                for alias in aliases:
                    if alias.name in GUARDED_CONSTRUCTORS and alias.asname is not None:
                        yield node.lineno, alias.name, "imports under another name"
            case ast.Assign(value=value) | ast.AnnAssign(value=ast.expr() as value) if (
                name := _guarded_name(value)
            ) is not None:
                yield node.lineno, name, "binds to another name"
            case ast.ClassDef(bases=bases):
                for base in bases:
                    if (name := _guarded_name(base)) is not None:
                        yield node.lineno, name, "subclasses"
            case _:
                pass


def _registered_imports(source: _Source, registry: Sequence[Entry]) -> Iterator[tuple[int, Entry]]:
    for entry in registry:
        target = _module_of(entry.path)
        if entry.path == source.rel:
            continue
        for line, names in _imports(source):
            if any(name == target or name.startswith(target + ".") for name in names):
                yield line, entry


def sql_violations(root: Path, registry: Sequence[Entry]) -> list[str]:
    """Every rule broken under root, the package directory, as 'path:line problem' lines."""
    rows = {entry.path: entry for entry in registry}
    violations: list[str] = []
    for path in sorted(root.rglob("*.py")):
        source = _read(root, path)
        allows = rows[source.rel].allows if source.rel in rows else frozenset[Allowance]()
        if source.rel not in ACCESS_PATH and "raw_sql" not in allows:
            violations += [
                f"{source.rel}:{line} {what}: SQL runs only on the store access path or in a registered module"
                for line, what in _sql_uses(source)
            ]
        violations += [
            f"{source.rel}:{line} {what} {name}: only registered modules may"
            for line, name, what in _constructions(source)
            if f"construct:{name}" not in allows
        ]
        violations += [
            f"{source.rel}:{line} imports the registered module {entry.path}, which does not list it as a caller"
            for line, entry in _registered_imports(source, registry)
            if source.rel not in entry.allowed_callers
        ]
    return violations
