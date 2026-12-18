"""The reviewed exceptions to the store's access rules, checked by tests/test_raw_sql.py.

Queries that serve a request belong on the store access path (tests/sql_check.py ACCESS_PATH), in a unit of
work bound to an authenticated CallerPrincipal. The rows below are the other places the check lets run SQL
or build an identity. Adding a row is a reviewed change: it states why the exception is needed, who may call
it, and which tests cover it.

Kept here as well, because they live outside this repository and the check cannot see them: the harness
bench entry point builds an in-process CallerPrincipal for the dedicated bench org only, and its benchmark
reset uses the migration role for that org only. Both are reviewed in the harness repository.
"""

from __future__ import annotations

from tests.sql_check import Entry

REGISTRY: tuple[Entry, ...] = (
    Entry(
        path="config.py",
        allows=frozenset({"raw_sql"}),
        reason=(
            "Imports psycopg only to parse a conninfo string, so DbUrl can check its shape and name the host and"
            " database without the password. It opens no connection and runs no query."
        ),
        allowed_callers=frozenset(
            {
                "infra/postgres/connection.py",
                "infra/postgres/pool.py",
                "adapters/cli.py",
                "adapters/mcp/server.py",
                "infra/upstage/embedder.py",
                "infra/upstage/llm_client.py",
                "infra/upstage/pricing.py",
            }
        ),
        tests=("tests/test_config.py", "tests/test_db_connect.py"),
    ),
    Entry(
        path="adapters/mcp/auth.py",
        allows=frozenset({"construct:CallerPrincipal"}),
        reason=(
            "Token verification: the only place a request's caller is built. org_id, principal_id, kind and"
            " scopes come from the api_tokens row found by the bearer token's digest, team_id and role from the"
            " server's principals registry; no header, tool argument or clientInfo is read."
        ),
        allowed_callers=frozenset({"adapters/mcp/server.py", "adapters/mcp/entry.py"}),
        tests=("tests/test_token_auth.py", "tests/test_mcp_http.py"),
    ),
    Entry(
        path="infra/postgres/connection.py",
        allows=frozenset({"raw_sql"}),
        reason=(
            "Opens a direct connection for the paths that run before or outside a request: applying migrations,"
            " the startup role check and the operator commands. It runs no query itself and keeps the"
            " password out of errors."
        ),
        allowed_callers=frozenset({"adapters/cli.py"}),
        tests=("tests/test_db_connect.py",),
    ),
    Entry(
        path="infra/postgres/operator_registry.py",
        allows=frozenset({"raw_sql"}),
        reason=(
            "The operator writes to principals, tokens and the org seed. They run with the migration role,"
            " because the app role may not insert tokens or change principals, and no request reaches them."
        ),
        allowed_callers=frozenset({"adapters/cli.py"}),
        tests=("tests/test_operator_cli.py",),
    ),
    Entry(
        path="adapters/cli.py",
        allows=frozenset({"raw_sql"}),
        reason=(
            "The dure operator command entry point. It imports psycopg for the connection type and to report a"
            " permission error; the SQL it runs is in infra/postgres/operator_registry.py. It is not mounted on any server."
        ),
        allowed_callers=frozenset(),
        tests=("tests/test_operator_cli.py",),
    ),
    Entry(
        path="infra/postgres/usage_ledger.py",
        allows=frozenset({"raw_sql"}),
        reason=(
            "The ledger sink for paid model calls. A model adapter writes the row after the call, with no caller"
            " in hand, so it cannot be a unit of work bound to one. It inserts one llm_usage_ledger row per call"
            " with the app role, in a transaction of its own; the row's org and scope are those of the call, and"
            " it reads no rows."
        ),
        allowed_callers=frozenset(),
        tests=("tests/test_usage_ledger.py",),
    ),
    Entry(
        path="infra/postgres/migrate.py",
        allows=frozenset({"raw_sql"}),
        reason="Applies sql/ with the migration role. It is not reachable from a request.",
        allowed_callers=frozenset(),
        tests=("tests/test_migrate.py",),
    ),
    Entry(
        path="infra/postgres/role_check.py",
        allows=frozenset({"raw_sql"}),
        reason=(
            "The startup check that the runtime role holds no more power than the app needs. It reads"
            " privilege catalogs only, never rows of any org."
        ),
        allowed_callers=frozenset(),
        tests=("tests/test_db_role.py",),
    ),
    Entry(
        path="infra/postgres/embedding_check.py",
        allows=frozenset({"raw_sql"}),
        reason=(
            "The startup check that every stored revision vector belongs to the configured embedding model. It runs"
            " before any request, so there is no caller to bind a unit of work to. It reads model names and row"
            " counts across all orgs, never a text or a vector."
        ),
        allowed_callers=frozenset(),
        tests=("tests/test_embed_index.py",),
    ),
)
