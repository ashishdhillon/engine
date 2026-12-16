"""Operator writes to the principal registry, tokens and the org seed. These run only with the migration role:
the app role may not insert tokens or change principals."""

from __future__ import annotations

import secrets
from collections import Counter
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
from types import MappingProxyType
from typing import Any, LiteralString

import psycopg
from psycopg.pq import TransactionStatus
from psycopg.rows import kwargs_row

from dure_mem.domain.tokens import (
    DEFAULT_ADMIN_SCOPES,
    IssuedToken,
    Role,
    TokenKind,
    grant_scopes,
    scopes_over_cap,
)


class OperatorError(Exception):
    """A request the operator commands refuse. Nothing has been written when this is raised."""


class NotRegisteredError(OperatorError):
    def __init__(self, principal_id: str, org_id: str) -> None:
        super().__init__(f"principal {principal_id} is not registered in org {org_id}")


class NotMigrationRoleError(Exception):
    """The connection's database role is not the migration role, so no operator command may run on it."""


# How long a command waits for any lock it needs (the org's lock, or a row another session is writing) before
# it gives up. Operator commands take milliseconds, so a longer hold is a stuck command or an open session, and
# waiting on would only hang.
LOCK_WAIT = timedelta(seconds=10)


class OrgBusyError(Exception):
    """Another session held a lock the command needs for longer than LOCK_WAIT. Nothing was written."""

    def __init__(self, org_id: str, waited: timedelta) -> None:
        super().__init__(
            f"org {org_id} is busy: another session held a lock this command needs for over"
            f" {waited.total_seconds():g}s; nothing was written, run the command again"
        )


@dataclass(frozen=True)
class Member:
    """A principal the seed creates besides the first admin, with its own team and role."""

    principal_id: str
    team_id: str
    role: Role


# A principal table: principal id -> (team id, role).
Principals = Mapping[str, tuple[str, Role]]


@dataclass(frozen=True)
class OrgSeed:
    """The principals seed-org creates: one first admin and the other members. The first admin's role is
    always admin, and no principal id appears twice."""

    admin_id: str
    admin_team: str
    members: tuple[Member, ...] = ()

    def __post_init__(self) -> None:
        counts = Counter([self.admin_id, *(member.principal_id for member in self.members)])
        repeated = sorted(principal_id for principal_id, count in counts.items() if count > 1)
        if repeated:
            raise OperatorError(f"principal ids listed twice: {', '.join(repeated)}")

    @property
    def principals(self) -> Principals:
        wanted: dict[str, tuple[str, Role]] = {self.admin_id: (self.admin_team, "admin")}
        wanted.update((member.principal_id, (member.team_id, member.role)) for member in self.members)
        return MappingProxyType(wanted)

    def matches(self, current: Principals) -> bool:
        """A rerun is the same seed when the org's principal table is exactly this one. Which admin was named
        first is not stored, so it is not compared."""
        return dict(current) == dict(self.principals)


@dataclass(frozen=True)
class TokenRow:
    """One api_tokens row as the operator commands read it, without the digest. `active` comes from the
    database, which judges expiry by its own clock."""

    token_id: str
    principal_id: str
    kind: TokenKind
    scopes: frozenset[str]
    active: bool
    expires_at: datetime | None
    revoked_at: datetime | None
    last_used_at: datetime | None
    created_by: str
    created_at: datetime

    @classmethod
    def from_row(
        cls,
        *,
        token_id: str,
        principal_id: str,
        kind: TokenKind,
        scopes: list[str],
        active: bool,
        expires_at: datetime | None,
        revoked_at: datetime | None,
        last_used_at: datetime | None,
        created_by: str,
        created_at: datetime,
    ) -> TokenRow:
        # The driver reads text[] as a list; class_row would store it on the row as one.
        return cls(
            token_id=token_id,
            principal_id=principal_id,
            kind=kind,
            scopes=frozenset(scopes),
            active=active,
            expires_at=expires_at,
            revoked_at=revoked_at,
            last_used_at=last_used_at,
            created_by=created_by,
            created_at=created_at,
        )

    def scopes_over_cap(self, role: Role) -> frozenset[str]:
        return scopes_over_cap(self.kind, role, self.scopes)


Conn = psycopg.Connection[Any]

# The audit columns name a principal for a person's decision. Rows the seed writes name the seed instead, so
# the trail never shows the seed as a human decision.
SEED_ACTOR = "seed"

# The one definition of an active token: not revoked and not expired, by the database's clock.
_ACTIVE = "revoked_at IS NULL AND (expires_at IS NULL OR expires_at > now())"
_TOKEN_COLUMNS = (
    f"token_id, principal_id, kind, scopes, ({_ACTIVE}) AS active,"
    " expires_at, revoked_at, last_used_at, created_by, created_at"
)


@dataclass(frozen=True)
class _OrgPrincipals:
    """The `principals` rows of one org: who is registered, on which team, with which role.

    It neither opens a transaction nor takes a lock; OrgOperator runs it inside its own."""

    conn: Conn
    org_id: str

    def table(self) -> Principals:
        rows = self.conn.execute(
            "SELECT principal_id, team_id, role FROM principals WHERE org_id = %s", (self.org_id,)
        ).fetchall()
        return MappingProxyType({principal_id: (team_id, role) for principal_id, team_id, role in rows})

    def is_last_admin(self, principal_id: str) -> bool:
        rows = self.conn.execute(
            "SELECT principal_id FROM principals WHERE org_id = %s AND role = 'admin'", (self.org_id,)
        ).fetchall()
        return {admin for (admin,) in rows} == {principal_id}

    def role_of(self, principal_id: str) -> Role:
        row = self.conn.execute(
            "SELECT role FROM principals WHERE org_id = %s AND principal_id = %s", (self.org_id, principal_id)
        ).fetchone()
        if row is None:
            raise NotRegisteredError(principal_id, self.org_id)
        return row[0]

    def add(self, principals: Principals) -> None:
        with self.conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO principals (org_id, principal_id, team_id, role) VALUES (%s, %s, %s, %s)",
                [(self.org_id, principal_id, team, role) for principal_id, (team, role) in principals.items()],
            )

    def change_role(self, principal_id: str, role: Role) -> None:
        row = self.conn.execute(
            "UPDATE principals SET role = %s WHERE org_id = %s AND principal_id = %s RETURNING principal_id",
            (role, self.org_id, principal_id),
        ).fetchone()
        if row is None:
            raise NotRegisteredError(principal_id, self.org_id)


@dataclass(frozen=True)
class _OrgTokens:
    """The `api_tokens` rows of one org. It stores only a token's digest, so the plaintext exists only in what
    `issue` returns. A token is active by the database's clock, never Python's.

    It neither opens a transaction nor takes a lock; OrgOperator runs it inside its own."""

    conn: Conn
    org_id: str

    def issue(self, principal_id: str, kind: TokenKind, scopes: frozenset[str]) -> str:
        token = IssuedToken.new()
        self.conn.execute(
            "INSERT INTO api_tokens (token_id, token_hash, org_id, principal_id, kind, scopes, created_by)"
            " VALUES (%s, %s, %s, %s, %s, %s, current_user)",
            ("tok_" + secrets.token_hex(8), token.digest, self.org_id, principal_id, kind, sorted(scopes)),
        )
        return token.plaintext

    def revoke(self, token_id: str) -> None:
        row = self.conn.execute(
            "UPDATE api_tokens SET revoked_at = now()"
            " WHERE org_id = %s AND token_id = %s AND revoked_at IS NULL RETURNING token_id",
            (self.org_id, token_id),
        ).fetchone()
        if row is None:
            raise OperatorError(f"no active token {token_id} in org {self.org_id}")

    def listing(self, principal_id: str | None) -> tuple[TokenRow, ...]:
        return self._select(
            "org_id = %(org)s AND (%(principal)s::text IS NULL OR principal_id = %(principal)s)",
            {"org": self.org_id, "principal": principal_id},
        )

    def active_over_cap(self, principal_id: str, role: Role) -> tuple[TokenRow, ...]:
        tokens = self._select(
            f"org_id = %(org)s AND principal_id = %(principal)s AND {_ACTIVE}",
            {"org": self.org_id, "principal": principal_id},
        )
        return tuple(token for token in tokens if token.scopes_over_cap(role))

    def _select(self, condition: LiteralString, params: Mapping[str, object]) -> tuple[TokenRow, ...]:
        with self.conn.cursor(row_factory=kwargs_row(TokenRow.from_row)) as cur:
            cur.execute(
                f"SELECT {_TOKEN_COLUMNS} FROM api_tokens WHERE {condition} ORDER BY created_at, token_id", params
            )
            return tuple(cur.fetchall())


@dataclass(frozen=True)
class _OrgSetup:
    """The rows that make an org exist: its `init` release with the pointer to it, and its org-wide
    `(org, '*')` scope policy. An org is seeded once its release pointer exists.

    It neither opens a transaction nor takes a lock; OrgOperator runs it inside its own."""

    conn: Conn
    org_id: str

    def is_seeded(self) -> bool:
        row = self.conn.execute("SELECT 1 FROM release_pointers WHERE org_id = %s", (self.org_id,)).fetchone()
        return row is not None

    def create_init_release(self) -> None:
        self.conn.execute(
            "WITH init AS ("
            " INSERT INTO releases (org_id, release_seq, release_action, decided_by)"
            " VALUES (%s, 0, 'init', %s) RETURNING release_id)"
            " INSERT INTO release_pointers (org_id, current_release_id) SELECT %s, release_id FROM init",
            (self.org_id, SEED_ACTOR, self.org_id),
        )

    def create_org_policy(self) -> None:
        self.conn.execute(
            "INSERT INTO scope_policies (org_id, scope_type, owner_id, updated_by) VALUES (%s, 'org', '*', %s)",
            (self.org_id, SEED_ACTOR),
        )


@dataclass(frozen=True)
class OrgOperator:
    """The operator commands for one org. It checks the connection at the start of every command, runs each
    command in one transaction under the org's lock, and orders the steps; the rows belong to the principals,
    tokens and setup of the org.

    The connection must be the migration role, in autocommit with no open transaction when a command starts.
    Inside a caller's transaction the command's transaction would only be a savepoint, and the caller's rollback
    could remove a token whose plaintext was already handed out."""

    conn: Conn
    org_id: str

    def seed(self, seed: OrgSeed) -> str | None:
        """Create the org from the seed and issue the first admin's human token. Returns None, and issues no
        token, when the org is already seeded with exactly this principal table. Raises OperatorError when the
        org exists any other way: seeded with another table, or with principals but no init release."""
        with self._locked():
            current = self._principals.table()
            seeded = self._setup.is_seeded()
            if seeded and seed.matches(current):
                return None
            if seeded or current:
                raise OperatorError(f"org {self.org_id} already exists and is not exactly this seed")
            self._principals.add(seed.principals)
            self._setup.create_init_release()
            self._setup.create_org_policy()
            return self._tokens.issue(seed.admin_id, "human", DEFAULT_ADMIN_SCOPES)

    def issue_token(self, principal_id: str, kind: TokenKind, scopes: frozenset[str] | None) -> str:
        with self._locked():
            role = self._principals.role_of(principal_id)
            return self._tokens.issue(principal_id, kind, grant_scopes(kind, role, scopes))

    def list_tokens(self, principal_id: str | None = None) -> tuple[TokenRow, ...]:
        with self._locked():
            if not self._setup.is_seeded():
                raise OperatorError(f"org {self.org_id} does not exist")
            return self._tokens.listing(principal_id)

    def revoke_token(self, token_id: str) -> None:
        with self._locked():
            self._tokens.revoke(token_id)

    def set_role(self, principal_id: str, role: Role) -> tuple[TokenRow, ...]:
        """Change a principal's role and return its active tokens that carry scopes above the new role's cap.
        They are not revoked here: they stay valid until the operator revokes them with revoke_token.
        Demoting the org's last admin raises OperatorError."""
        with self._locked():
            if role != "admin" and self._principals.is_last_admin(principal_id):
                raise OperatorError(
                    f"{principal_id} is the last admin of org {self.org_id}; make another admin first"
                )
            self._principals.change_role(principal_id, role)
            return self._tokens.active_over_cap(principal_id, role)

    @property
    def _principals(self) -> _OrgPrincipals:
        return _OrgPrincipals(self.conn, self.org_id)

    @property
    def _tokens(self) -> _OrgTokens:
        return _OrgTokens(self.conn, self.org_id)

    @property
    def _setup(self) -> _OrgSetup:
        return _OrgSetup(self.conn, self.org_id)

    @contextmanager
    def _locked(self) -> Iterator[None]:
        self._check_connection()
        wait = LOCK_WAIT
        try:
            with self.conn.transaction():
                # READ COMMITTED whatever the connection's or server's default: each statement after the lock must
                # see what the previous holder committed. Under REPEATABLE READ the snapshot is taken by the lock
                # statement, before the wait, so two demotions could each still count the other admin.
                self.conn.execute("SET TRANSACTION ISOLATION LEVEL READ COMMITTED")
                self._limit_lock_waits(wait)
                self._lock_org()
                yield
        except psycopg.errors.LockNotAvailable:
            # Any lock wait in the command, the org lock or a row lock after it. Caught outside the transaction,
            # so the transaction has been rolled back by the time the caller sees this.
            raise OrgBusyError(self.org_id, wait) from None

    def _check_connection(self) -> None:
        # Checked per command rather than once when the operator is built, because a caller can open a
        # transaction on the connection after that.
        if not self.conn.autocommit or self.conn.info.transaction_status != TransactionStatus.IDLE:
            raise ValueError("operator commands need an autocommit connection with no open transaction")
        # Reads need the migration role too, so every command runs with one credential.
        if self.conn.execute("SELECT 1 WHERE has_table_privilege('api_tokens', 'INSERT')").fetchone() is None:
            raise NotMigrationRoleError("the connection's role may not issue tokens")

    def _limit_lock_waits(self, wait: timedelta) -> None:
        # Local to the transaction, so it bounds the org lock and every row lock the command takes after it.
        self.conn.execute("SELECT set_config('lock_timeout', %s, true)", (f"{wait // timedelta(milliseconds=1)}ms",))

    def _lock_org(self) -> None:
        # Serialises every command on one org, so a token is never issued against a role that is being changed
        # at the same time, and set_role's list of tokens over the cap never includes one revoked meanwhile.
        # The key is a 64-bit hash of the org id. Two orgs could still share one; that only makes one wait for
        # the other, never gives a wrong result.
        self.conn.execute("SELECT pg_advisory_xact_lock(hashtextextended('dure-operator:' || %s, 0))", (self.org_id,))
