"""verify_db_role: the startup check that the runtime role is the restricted dure_app role.

It checks effective privileges through has_*_privilege, so a column-level grant counts the same as a
table grant. has_*_privilege does not see privileges a NOINHERIT role (dure_app is one) can reach with
SET ROLE, so any role membership is reported as a problem on its own. For the same reason the login role
must be the checked role: SET ROLE NONE returns to the role that logged in, which nothing else here looks at.
"""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from types import MappingProxyType

from psycopg.rows import dict_row

from dure_mem.errors import DbRoleError
from dure_mem.infra.postgres.connection_type import Connection

# The schema every checked table lives in.
_SCHEMA = "public"

# Append-only ledgers: the app inserts rows but never changes or removes them.
APPEND_ONLY_TABLES = ("releases", "decision_records", "decision_audit_log", "deletion_receipts")

# The oldest server this check runs on, as server_version_num gives it. MAINTAIN came in PostgreSQL 17, and
# has_table_privilege rejects a privilege name the server does not know.
_MIN_SERVER_VERSION_NUM = 170000

# Every table privilege except SELECT, which the app always holds, and UPDATE, which is checked per column.
_TABLE_PRIVILEGES = ("INSERT", "DELETE", "TRUNCATE", "REFERENCES", "TRIGGER", "MAINTAIN")


@dataclass(frozen=True)
class _TablePolicy:
    may: frozenset[str] = frozenset()  # from _TABLE_PRIVILEGES; holding any other one is a problem
    updatable: tuple[str, ...] = ()  # the only columns the app may UPDATE


# Listing what the app may hold, not what it may not, means a privilege nobody thought of is a problem.
_POLICIES: Mapping[str, _TablePolicy] = MappingProxyType(
    {
        **dict.fromkeys(APPEND_ONLY_TABLES, _TablePolicy(may=frozenset({"INSERT"}))),
        "api_tokens": _TablePolicy(updatable=("last_used_at",)),
        "principals": _TablePolicy(),
    }
)


def verify_db_role(conn: Connection) -> None:
    """Raise DbRoleError listing every problem, or return if the connected role is safe to serve requests."""
    # Checked first and on its own: on an older server the privilege queries fail with a driver error.
    if (too_old := _server_version_problem(conn)) is not None:
        raise DbRoleError([too_old])
    attributes = _role_attribute_problems(conn)
    missing = _missing_tables(conn)
    problems: list[str] = [
        *attributes,
        *_login_role_problems(conn),
        *_membership_problems(conn),
        *missing,
        # Privileges cannot be checked on a table that does not exist. A superuser holds every privilege, and
        # listing each one would bury the cause; the other attributes grant no table privilege, so they do not
        # stop the checks.
        *([] if missing or "super" in attributes else _privilege_problems(conn)),
    ]
    if problems:
        raise DbRoleError(problems)


def _server_version_problem(conn: Connection) -> str | None:
    match conn.execute("SELECT current_setting('server_version_num')::int").fetchone():
        case (int() as version,) if version < _MIN_SERVER_VERSION_NUM:
            major, minor = divmod(version, 10000)
            return f"PostgreSQL {_MIN_SERVER_VERSION_NUM // 10000} or later is required, the server runs {major}.{minor}"
        case (int(),):
            return None
        case _:
            return "server version not reported"


def _role_attribute_problems(conn: Connection) -> list[str]:
    with conn.cursor(row_factory=dict_row) as cur:
        row = cur.execute(
            "SELECT rolsuper, rolcreatedb, rolcreaterole, rolbypassrls FROM pg_roles WHERE rolname = current_user"
        ).fetchone()
    if row is None:
        return ["current role not found in pg_roles"]
    return [name.removeprefix("rol") for name, enabled in row.items() if enabled]


def _login_role_problems(conn: Connection) -> list[str]:
    row = conn.execute("SELECT session_user::text WHERE session_user <> current_user").fetchone()
    return [] if row is None else [f"logged in as {row[0]}, not as the checked role"]


def _membership_problems(conn: Connection) -> list[str]:
    # DISTINCT: from PostgreSQL 16 on, a membership granted by two grantors is two rows.
    rows = conn.execute(
        "SELECT DISTINCT r.rolname FROM pg_auth_members m JOIN pg_roles r ON r.oid = m.roleid"
        " WHERE m.member = (SELECT oid FROM pg_roles WHERE rolname = current_user) ORDER BY r.rolname"
    ).fetchall()
    return [f"member of {name}" for (name,) in rows]


def _missing_tables(conn: Connection) -> list[str]:
    rows = conn.execute(
        "SELECT t FROM unnest(%s::text[]) AS t WHERE to_regclass(%s || '.' || t) IS NULL", (list(_POLICIES), _SCHEMA)
    ).fetchall()
    return [f"table {t} is missing" for (t,) in rows]


def _privilege_problems(conn: Connection) -> Iterator[str]:
    for table, policy in _POLICIES.items():
        forbidden = tuple(p for p in _TABLE_PRIVILEGES if p not in policy.may)
        yield from _forbidden_privileges_held(conn, table, forbidden)
        yield from _unexpected_updatable_columns(conn, table, allowed=policy.updatable)


def _forbidden_privileges_held(conn: Connection, table: str, privileges: tuple[str, ...]) -> list[str]:
    found: list[str] = []
    for privilege in privileges:
        row = conn.execute(
            "SELECT has_table_privilege(current_user, %s, %s)", (f"{_SCHEMA}.{table}", privilege)
        ).fetchone()
        if row is not None and row[0]:
            found.append(f"{privilege} on {table}")
    return found


def _unexpected_updatable_columns(conn: Connection, table: str, allowed: tuple[str, ...]) -> list[str]:
    # A table-level UPDATE grant shows up on every column, so this also catches it.
    rows = conn.execute(
        """
        SELECT a.attname FROM pg_attribute a
         WHERE a.attrelid = %s::regclass AND a.attnum > 0 AND NOT a.attisdropped
           AND NOT (a.attname = ANY(%s))
           AND has_column_privilege(current_user, a.attrelid, a.attnum, 'UPDATE')
         ORDER BY a.attnum
        """,
        (f"{_SCHEMA}.{table}", list(allowed)),
    ).fetchall()
    return [f"UPDATE ({row[0]}) on {table}" for row in rows]
