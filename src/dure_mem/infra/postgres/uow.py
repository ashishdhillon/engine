"""The Postgres store: admission, one pooled connection per transaction, and its repositories."""

import logging
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from typing import Literal, get_args

import psycopg
from psycopg import sql

from dure_mem.domain.models import CallerPrincipal, InternalCapability
from dure_mem.errors import StoreAccessError, StoreError
from dure_mem.infra.postgres.connection_type import Connection
from dure_mem.infra.postgres.pool import Pool
from dure_mem.infra.postgres.read_retry import runs_again
from dure_mem.infra.postgres.repos import PgKnowledge, PgReleases
from dure_mem.infra.postgres.session import Session, store_error

logger = logging.getLogger(__name__)

# The settings a repository may change for one transaction. The caller's org, team and principal reach SQL
# as bind parameters; set_local takes only these names, and its callers must not pass identity as a value.
LocalSetting = Literal["hnsw.iterative_scan"]

# A connection lost while its transaction is starting is replaced once: nothing has run in it yet.
_START_ATTEMPTS = 2


class PgUnitOfWork:
    """What a caller may do inside one transaction. Ending the transaction is not one of them: the store
    commits or rolls back when the block ends."""

    def __init__(self, session: Session, *, internal_capability: InternalCapability | None = None) -> None:
        self._session: Session = session
        self._internal_capability: InternalCapability | None = internal_capability
        self._releases: PgReleases = PgReleases(session)
        self._knowledge: PgKnowledge = PgKnowledge(session)

    @property
    def caller(self) -> CallerPrincipal:
        return self._session.caller

    @property
    def admin_review(self) -> bool:
        return self._session.admin_review

    @property
    def internal_capability(self) -> InternalCapability | None:
        return self._internal_capability

    @property
    def releases(self) -> PgReleases:
        return self._releases

    @property
    def knowledge(self) -> PgKnowledge:
        return self._knowledge

    def commit_release_lock(self) -> int:
        return self._releases.lock_current()

    def set_local(self, name: LocalSetting, value: str) -> str:
        """Set name for this transaction only (SET LOCAL) and return the value now in effect."""
        with self._session.guarded():
            if name not in get_args(LocalSetting):
                raise ValueError(f"{name!r} is not a setting the store sets per request")
            rows = self._session.fetch(
                sql.SQL("SELECT set_config(%(name)s, %(value)s, true) AS value"), {"name": name, "value": value}
            )
            return rows[0]["value"]


def _admit(caller: CallerPrincipal, admin_review: bool, internal_capability: InternalCapability | None) -> None:
    # The type checker already requires a CallerPrincipal; this stops a None or a look-alike at runtime.
    if not isinstance(caller, CallerPrincipal):  # pyright: ignore[reportUnnecessaryIsInstance]
        raise StoreAccessError(  # pyright: ignore[reportUnreachable]
            "a unit of work needs an authenticated CallerPrincipal"
        )
    # An untyped caller could pass tool input such as "false" or 1 straight through; only the bool True counts.
    if not isinstance(admin_review, bool):  # pyright: ignore[reportUnnecessaryIsInstance]
        raise StoreAccessError(  # pyright: ignore[reportUnreachable]
            f"admin_review must be a bool, got {type(admin_review).__name__}"
        )
    if admin_review is True and caller.role != "admin":
        raise StoreAccessError("admin review needs the admin role")
    if internal_capability is None:
        return
    if not isinstance(internal_capability, InternalCapability):  # pyright: ignore[reportUnnecessaryIsInstance]
        raise StoreAccessError(  # pyright: ignore[reportUnreachable]
            "the internal capability must be an InternalCapability"
        )
    if internal_capability.org_id != caller.org_id:
        raise StoreAccessError("the internal capability is for another org")


class PgStore:
    """The StorePort on a connection pool. Admission runs before a connection is taken."""

    def __init__(
        self, pool: Pool, *, transaction_timeout_s: float, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self._pool: Pool = pool
        self._transaction_timeout_s: float = transaction_timeout_s
        self._clock: Callable[[], float] = clock

    @contextmanager
    def write_tx(
        self,
        caller: CallerPrincipal,
        *,
        admin_review: bool = False,
        internal_capability: InternalCapability | None = None,
    ) -> Generator[PgUnitOfWork]:
        _admit(caller, admin_review, internal_capability)
        with self._transaction(caller, admin_review, writing=True, internal_capability=internal_capability) as uow:
            yield uow

    @contextmanager
    def read_tx(self, caller: CallerPrincipal, *, admin_review: bool = False) -> Generator[PgUnitOfWork]:
        """One read-only transaction, run once. A connection lost inside it raises a retryable
        ConnectionLostError; read is the one that runs the block again."""
        _admit(caller, admin_review, None)
        with self._transaction(caller, admin_review, writing=False) as uow:
            yield uow

    def read[T](self, caller: CallerPrincipal, block: Callable[[PgUnitOfWork], T], *, admin_review: bool = False) -> T:
        """Run block in a read-only transaction and return what it returns. When the connection is lost, block runs
        again on a new connection as read_retry.runs_again allows; the last failure is raised."""
        runs = 1
        while True:
            try:
                with self.read_tx(caller, admin_review=admin_review) as uow:
                    return block(uow)
            except StoreError as e:
                if not runs_again(e, runs):
                    raise
                logger.warning("a read lost its connection (run %d); running it again on a new connection", runs)
                runs += 1

    @contextmanager
    def _transaction(
        self,
        caller: CallerPrincipal,
        admin_review: bool,
        *,
        writing: bool,
        internal_capability: InternalCapability | None = None,
    ) -> Generator[PgUnitOfWork]:
        with self._connection(writing) as conn:
            session = Session(
                conn,
                caller,
                admin_review=admin_review,
                writing=writing,
                deadline=self._clock() + self._transaction_timeout_s,
                clock=self._clock,
            )
            try:
                yield PgUnitOfWork(session, internal_capability=internal_capability)
            except BaseException:
                session.abort()
                raise
            session.commit()

    @contextmanager
    def _connection(self, writing: bool) -> Generator[Connection]:
        """A pooled connection with its transaction started. It goes back to the pool when the block ends,
        however it ends, including while the transaction is starting."""
        mode = "SET TRANSACTION READ WRITE" if writing else "SET TRANSACTION READ ONLY"
        for attempt in range(1, _START_ATTEMPTS + 1):
            conn = self._checkout()
            try:
                try:
                    _ = conn.execute(mode)
                except psycopg.Error as e:
                    if conn.broken and attempt < _START_ATTEMPTS:
                        continue
                    # Nothing has run in the transaction, so even a write transaction may be tried again.
                    raise store_error(e, broken=conn.broken, writing=False) from e
                yield conn
                return
            finally:
                self._pool.putconn(conn)

    def _checkout(self) -> Connection:
        try:
            return self._pool.getconn()
        except psycopg.Error as e:
            raise store_error(e, broken=False, writing=False) from e
