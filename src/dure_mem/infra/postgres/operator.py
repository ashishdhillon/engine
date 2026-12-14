"""Operator writes to the principal registry, tokens and the org seed. These run only with the migration role:
the app role may not insert tokens or change principals (12.2 section 15)."""

from __future__ import annotations

import secrets
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import psycopg

from dure_mem.domain.tokens import (
    DEFAULT_ADMIN_SCOPES,
    Role,
    TokenKind,
    grant_scopes,
    hash_token,
    new_token,
)


class OperatorError(Exception):
    """A request the operator commands refuse. Nothing has been written when this is raised."""


@dataclass(frozen=True)
class Member:
    principal_id: str
    team_id: str
    role: Role


@dataclass(frozen=True)
class TokenRow:
    token_id: str
    principal_id: str
    kind: str
    scopes: list[str]
    expires_at: datetime | None
    revoked_at: datetime | None
    last_used_at: datetime | None
    created_by: str
    created_at: datetime


# Connections here are autocommit, so each `with conn.transaction()` is a real transaction, not a savepoint.
Conn = psycopg.Connection[Any]


def _lock_org(conn: Conn, org_id: str) -> None:
    conn.execute("SELECT pg_advisory_xact_lock(hashtext('dure-operator:' || %s))", (org_id,))


def seed_org(conn: Conn, org_id: str, admin: Member, members: list[Member]) -> str | None:
    """Create the org's principals, its init release and pointer, and the (org, '*') policy row, then issue
    the first admin human token. Returns the token, or None when the org already has exactly this seed.
    A rerun with any difference raises OperatorError and writes nothing."""
    wanted = {m.principal_id: (m.team_id, m.role) for m in [admin, *members]}
    if len(wanted) != len(members) + 1:
        raise OperatorError("a principal id is listed twice")
    with conn.transaction():
        _lock_org(conn, org_id)
        existing = {
            row[0]: (row[1], row[2])
            for row in conn.execute(
                "SELECT principal_id, team_id, role FROM principals WHERE org_id = %s", (org_id,)
            ).fetchall()
        }
        seeded = conn.execute("SELECT 1 FROM release_pointers WHERE org_id = %s", (org_id,)).fetchone()
        if seeded or existing:
            if seeded and existing == wanted:
                return None
            raise OperatorError(f"org {org_id} is already seeded with different values")

        conn.cursor().executemany(
            "INSERT INTO principals (org_id, principal_id, team_id, role) VALUES (%s, %s, %s, %s)",
            [(org_id, pid, team, role) for pid, (team, role) in wanted.items()],
        )
        release = conn.execute(
            "INSERT INTO releases (org_id, release_seq, release_action, decided_by)"
            " VALUES (%s, 0, 'init', %s) RETURNING release_id",
            (org_id, admin.principal_id),
        ).fetchone()
        assert release is not None
        conn.execute(
            "INSERT INTO release_pointers (org_id, current_release_id) VALUES (%s, %s)", (org_id, release[0])
        )
        conn.execute(
            "INSERT INTO scope_policies (org_id, scope_type, owner_id, updated_by) VALUES (%s, 'org', '*', %s)",
            (org_id, admin.principal_id),
        )
        return _insert_token(conn, org_id, admin.principal_id, "human", DEFAULT_ADMIN_SCOPES)


def issue_token(
    conn: Conn, org_id: str, principal_id: str, kind: TokenKind, scopes: frozenset[str] | None
) -> str:
    with conn.transaction():
        _lock_org(conn, org_id)
        row = conn.execute(
            "SELECT role FROM principals WHERE org_id = %s AND principal_id = %s", (org_id, principal_id)
        ).fetchone()
        if row is None:
            raise OperatorError(f"principal {principal_id} is not registered in org {org_id}")
        granted = grant_scopes(kind, row[0], scopes)
        return _insert_token(conn, org_id, principal_id, kind, granted)


def _insert_token(conn: Conn, org_id: str, principal_id: str, kind: TokenKind, scopes: frozenset[str]) -> str:
    token = new_token()
    conn.execute(
        "INSERT INTO api_tokens (token_id, token_hash, org_id, principal_id, kind, scopes, created_by)"
        " VALUES (%s, %s, %s, %s, %s, %s, current_user)",
        ("tok_" + secrets.token_hex(8), hash_token(token), org_id, principal_id, kind, sorted(scopes)),
    )
    return token


def list_tokens(conn: Conn, org_id: str, principal_id: str | None = None) -> list[TokenRow]:
    rows = conn.execute(
        "SELECT token_id, principal_id, kind, scopes, expires_at, revoked_at, last_used_at, created_by, created_at"
        " FROM api_tokens WHERE org_id = %s AND (%s::text IS NULL OR principal_id = %s)"
        " ORDER BY created_at, token_id",
        (org_id, principal_id, principal_id),
    ).fetchall()
    return [TokenRow(*row) for row in rows]


def revoke_token(conn: Conn, org_id: str, token_id: str) -> None:
    with conn.transaction():
        row = conn.execute(
            "UPDATE api_tokens SET revoked_at = now()"
            " WHERE org_id = %s AND token_id = %s AND revoked_at IS NULL RETURNING token_id",
            (org_id, token_id),
        ).fetchone()
        if row is None:
            raise OperatorError(f"no active token {token_id} in org {org_id}")


def set_role(conn: Conn, org_id: str, principal_id: str, role: Role) -> None:
    with conn.transaction():
        row = conn.execute(
            "UPDATE principals SET role = %s WHERE org_id = %s AND principal_id = %s RETURNING principal_id",
            (role, org_id, principal_id),
        ).fetchone()
        if row is None:
            raise OperatorError(f"principal {principal_id} is not registered in org {org_id}")
