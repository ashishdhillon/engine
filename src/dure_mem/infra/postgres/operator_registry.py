"""Operator writes to the principal registry, tokens and the org seed. These run only with the migration role:
the app role may not insert tokens or change principals."""

from __future__ import annotations

import secrets
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import LiteralString, cast

import psycopg
from psycopg.pq import TransactionStatus
from psycopg.rows import kwargs_row

from dure_mem.domain.principals import (
    ORG_ID,
    ORG_WIDE_OWNER,
    SEED_ACTOR,
    AlreadyRegisteredError,
    NotRegisteredError,
    OperatorError,
    OrgSeed,
    PrincipalRecord,
    UnknownOrgError,
)
from dure_mem.domain.tokens import (
    DEFAULT_ADMIN_SCOPES,
    IssuedToken,
    Role,
    Scope,
    ScopeError,
    TokenKind,
    grant_scopes,
    parse_scopes,
)
from dure_mem.infra.postgres.connection_type import Connection
from dure_mem.ports.tokens import TokenRecord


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
class TokenListing:
    """A token as the operator commands list it: its record, and whether it is active. Active is judged by the
    database's clock, so it is read with the row rather than computed from the record here."""

    record: TokenRecord
    active: bool

    @classmethod
    # One keyword per column of _TOKEN_COLUMNS: kwargs_row passes the row to it by column name.
    def from_row(  # noqa: PLR0913
        cls,
        *,
        token_id: str,
        org_id: str,
        principal_id: str,
        kind: TokenKind,
        scopes: list[str],
        active: bool,
        expires_at: datetime | None,
        revoked_at: datetime | None,
        last_used_at: datetime | None,
        created_by: str,
        created_at: datetime,
    ) -> TokenListing:
        try:
            parsed = parse_scopes(scopes)
        except ScopeError as e:
            # Still refused as a whole, but the message names the row, so the operator can revoke it by id.
            raise ScopeError(f"token {token_id} has {e}") from None
        record = TokenRecord(
            token_id=token_id,
            org_id=org_id,
            principal_id=principal_id,
            kind=kind,
            scopes=parsed,
            expires_at=expires_at,
            revoked_at=revoked_at,
            last_used_at=last_used_at,
            created_by=created_by,
            created_at=created_at,
        )
        return cls(record, active)


# The one definition of an active token: not revoked and not expired, by the database's clock.
_ACTIVE = "revoked_at IS NULL AND (expires_at IS NULL OR expires_at > now())"
_TOKEN_COLUMNS = (
    f"token_id, org_id, principal_id, kind, scopes, ({_ACTIVE}) AS active,"
    " expires_at, revoked_at, last_used_at, created_by, created_at"
)


@dataclass(frozen=True)
class _OrgPrincipals:
    """The `principals` rows of one org: who is registered, on which team, with which role.

    It neither opens a transaction nor takes a lock; OrgOperator runs it inside its own."""

    conn: Connection
    org_id: str

    def table(self) -> frozenset[PrincipalRecord]:
        with self.conn.cursor(row_factory=kwargs_row(self._record)) as cur:
            cur.execute("SELECT principal_id, team_id, role FROM principals WHERE org_id = %s", (self.org_id,))
            return frozenset(cur.fetchall())

    @staticmethod
    def _record(*, principal_id: str, team_id: str, role: Role) -> PrincipalRecord:
        try:
            return PrincipalRecord(principal_id, team_id, role)
        except ValueError as e:
            # A row written outside these commands; refused with its id rather than as a bug.
            raise OperatorError(f"stored principal {principal_id!r} is not usable: {e}") from None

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
        # The CHECK constraint on principals.role holds it to the Role values.
        return cast(Role, row[0])

    def register(self, principals: Sequence[PrincipalRecord]) -> None:
        """Insert every principal in one statement, or raise AlreadyRegisteredError naming the ids that are
        already in the org. The caller's transaction then rolls back the rows this statement did insert."""
        rows = self.conn.execute(
            "INSERT INTO principals (org_id, principal_id, team_id, role)"
            " SELECT %s, * FROM unnest(%s::text[], %s::text[], %s::text[])"
            " ON CONFLICT (org_id, principal_id) DO NOTHING RETURNING principal_id",
            (
                self.org_id,
                [p.principal_id for p in principals],
                [p.team_id for p in principals],
                [p.role for p in principals],
            ),
        ).fetchall()
        inserted = {principal_id for (principal_id,) in rows}
        existing = sorted(p.principal_id for p in principals if p.principal_id not in inserted)
        if existing:
            raise AlreadyRegisteredError(existing, self.org_id)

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

    conn: Connection
    org_id: str

    def issue(self, principal_id: str, kind: TokenKind, scopes: frozenset[Scope]) -> str:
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

    def listing(self, principal_id: str | None) -> tuple[TokenListing, ...]:
        return self._select(
            "org_id = %(org)s AND (%(principal)s::text IS NULL OR principal_id = %(principal)s)",
            {"org": self.org_id, "principal": principal_id},
        )

    def active_over_cap(self, principal_id: str, role: Role) -> tuple[TokenRecord, ...]:
        tokens = self._select(
            f"org_id = %(org)s AND principal_id = %(principal)s AND {_ACTIVE}",
            {"org": self.org_id, "principal": principal_id},
        )
        return tuple(token.record for token in tokens if token.record.scopes_over_cap(role))

    def _select(self, condition: LiteralString, params: Mapping[str, object]) -> tuple[TokenListing, ...]:
        with self.conn.cursor(row_factory=kwargs_row(TokenListing.from_row)) as cur:
            cur.execute(
                f"SELECT {_TOKEN_COLUMNS} FROM api_tokens WHERE {condition} ORDER BY created_at, token_id", params
            )
            return tuple(cur.fetchall())


@dataclass(frozen=True)
class _OrgSetup:
    """The rows that make an org exist: its `init` release with the pointer to it, and its org-wide scope policy
    (owner ORG_WIDE_OWNER). An org is seeded once its release pointer exists.

    It neither opens a transaction nor takes a lock; OrgOperator runs it inside its own."""

    conn: Connection
    org_id: str

    def is_seeded(self) -> bool:
        row = self.conn.execute("SELECT 1 FROM release_pointers WHERE org_id = %s", (self.org_id,)).fetchone()
        return row is not None

    def require_seeded(self) -> None:
        if not self.is_seeded():
            raise UnknownOrgError(self.org_id)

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
            "INSERT INTO scope_policies (org_id, scope_type, owner_id, updated_by) VALUES (%s, 'org', %s, %s)",
            (self.org_id, ORG_WIDE_OWNER, SEED_ACTOR),
        )


@dataclass(frozen=True)
class OrgOperator:
    """The operator commands for one org. It checks the connection at the start of every command, runs each
    command in one transaction under the org's lock, and orders the steps; the rows belong to the principals,
    tokens and setup of the org.

    The connection must be the migration role, in autocommit with no open transaction when a command starts.
    Inside a caller's transaction the command's transaction would only be a savepoint, and the caller's rollback
    could remove a token whose plaintext was already handed out."""

    conn: Connection
    org_id: str

    def __post_init__(self) -> None:
        ORG_ID.check(self.org_id)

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
            self._principals.register(seed.principals)
            self._setup.create_init_release()
            self._setup.create_org_policy()
            return self._tokens.issue(seed.admin_id, "human", DEFAULT_ADMIN_SCOPES)

    def issue_token(self, principal_id: str, kind: TokenKind, scopes: frozenset[Scope] | None) -> str:
        with self._locked():
            role = self._principals.role_of(principal_id)
            return self._tokens.issue(principal_id, kind, grant_scopes(kind, role, scopes))

    def list_tokens(self, principal_id: str | None = None) -> tuple[TokenListing, ...]:
        """Raises ScopeError naming the token when a stored row holds a scope this version does not know."""
        with self._locked():
            self._setup.require_seeded()
            return self._tokens.listing(principal_id)

    def revoke_token(self, token_id: str) -> None:
        with self._locked():
            self._tokens.revoke(token_id)

    def add_principal(self, principal: PrincipalRecord) -> None:
        """Register a principal in an org that seed has created. It issues no token. Raises OperatorError when the
        org is not seeded or the principal is already registered; a role change goes through set_role."""
        with self._locked():
            self._setup.require_seeded()
            self._principals.register((principal,))

    def set_role(self, principal_id: str, role: Role) -> tuple[TokenRecord, ...]:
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
    def _locked(self) -> Generator[None]:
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
