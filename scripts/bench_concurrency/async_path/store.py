"""The store on psycopg's AsyncConnectionPool: the same admission, transaction modes, timeouts, SQL and error
translation as the sync PgStore, with every database wait awaited.

Cancellation: the MCP SDK cancels a tool at the request's time limit, and anyio cancellation is level-triggered,
so an await in a cleanup path would be cancelled too. Rolling back and returning a connection to the pool run
under a shielded scope, so a cancelled call cannot leak a connection or leave a transaction open.
"""

import logging
import time
from collections.abc import AsyncGenerator, Callable, Mapping
from contextlib import asynccontextmanager
from dataclasses import asdict

import anyio
import psycopg
from psycopg import sql
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool, PoolTimeout

from dure_mem.config import DbUrl, PoolSettings
from dure_mem.domain.models import CallerPrincipal, KnowledgeRevision
from dure_mem.errors import CommitRefusedError, DbConnectError, StoreError
from dure_mem.infra.postgres.pool import _TCP_KEEPALIVES, _server_timeouts  # pyright: ignore[reportPrivateUsage]
from dure_mem.infra.postgres.repos import (
    _CALLER_SCOPES,  # pyright: ignore[reportPrivateUsage]
    _CURRENT_RELEASE,  # pyright: ignore[reportPrivateUsage]
    _LIVE_AT,  # pyright: ignore[reportPrivateUsage]
    _REVISION_COLUMNS,  # pyright: ignore[reportPrivateUsage]
    _revision,  # pyright: ignore[reportPrivateUsage]
)
from dure_mem.infra.postgres.session import Query, Row, store_error
from dure_mem.infra.postgres.uow import _admit  # pyright: ignore[reportPrivateUsage]
from dure_mem.ports.ledger import LedgerRow
from scripts.bench_concurrency.server import INSERT_LEDGER

log = logging.getLogger(__name__)

type AsyncConnection = psycopg.AsyncConnection[tuple[object, ...]]
type AsyncPool = AsyncConnectionPool[AsyncConnection]

_START_ATTEMPTS = 2  # as PgStore: a connection lost while its transaction starts is replaced once
_ENDED = "this unit of work has ended; open a new transaction"


def new_async_pool(url: str, settings: PoolSettings) -> AsyncPool:
    """The pool as open_pool builds it: same sizes, checkout timeout, keepalives, server timeouts and check. It is
    opened with open_async_pool inside the running event loop."""
    db_url = DbUrl(url)
    if not db_url.is_unambiguous:
        raise DbConnectError(f"cannot connect to {db_url.redacted()}")
    timeouts = _server_timeouts(settings)

    async def configure(conn: AsyncConnection) -> None:
        for name, value in timeouts.items():
            _ = await conn.execute("SELECT set_config(%s, %s, false)", (name, value))
        await conn.commit()

    return AsyncConnectionPool(
        url,
        min_size=settings.min_size,
        max_size=settings.max_size,
        timeout=settings.checkout_timeout_s,
        kwargs=_TCP_KEEPALIVES,
        configure=configure,
        check=AsyncConnectionPool.check_connection,
        open=False,
    )


async def open_async_pool(pool: AsyncPool, settings: PoolSettings, redacted: str) -> None:
    try:
        await pool.open(wait=True, timeout=settings.checkout_timeout_s)
    except PoolTimeout as e:
        await pool.close()
        raise DbConnectError(
            f"cannot connect to {redacted}: no connection within {settings.checkout_timeout_s} s"
        ) from e


async def put_back(pool: AsyncPool, conn: AsyncConnection) -> None:
    with anyio.CancelScope(shield=True):
        await pool.putconn(conn)


async def _checkout(pool: AsyncPool) -> AsyncConnection:
    try:
        return await pool.getconn()
    except psycopg.Error as e:
        raise store_error(e, broken=False, writing=False) from e


class AsyncSession:
    """One transaction's connection, its caller, its deadline and the first failure seen in it, as Session."""

    def __init__(
        self,
        conn: AsyncConnection,
        caller: CallerPrincipal,
        *,
        writing: bool,
        deadline: float,
        clock: Callable[[], float],
    ) -> None:
        self._conn: AsyncConnection | None = conn
        self.caller = caller
        self._writing = writing
        self._deadline = deadline
        self._clock = clock
        self._failure: BaseException | None = None

    async def fetch(self, query: Query, params: Mapping[str, object]) -> list[Row]:
        conn = self._open_conn()
        try:
            if self._clock() > self._deadline:
                raise StoreError("the transaction ran past transaction_timeout; it is rolled back when its block ends")
            async with conn.cursor(row_factory=dict_row) as cur:
                _ = await cur.execute(query, params)
                return await cur.fetchall() if cur.description is not None else []
        except psycopg.Error as e:
            translated = store_error(e, broken=conn.broken, writing=self._writing)
            self._remember(translated)
            raise translated from e
        except BaseException as e:
            self._remember(e)
            raise

    def _remember(self, failure: BaseException) -> None:
        if self._failure is None:
            self._failure = failure

    def _open_conn(self) -> AsyncConnection:
        if self._conn is None:
            raise StoreError(_ENDED)
        return self._conn

    def _end(self) -> AsyncConnection:
        conn = self._open_conn()
        self._conn = None
        return conn

    async def commit(self) -> None:
        conn = self._end()
        if self._failure is not None:
            await _rollback(conn)
            raise CommitRefusedError(
                "a failure inside the transaction was caught, so it was rolled back instead of committed"
            ) from self._failure
        try:
            await conn.commit()
        except psycopg.Error as e:
            raise store_error(e, broken=conn.broken, writing=self._writing) from e

    async def abort(self) -> None:
        await _rollback(self._end())


async def _rollback(conn: AsyncConnection) -> None:
    with anyio.CancelScope(shield=True):
        try:
            await conn.rollback()
        except psycopg.Error as e:
            log.warning("rollback failed (%s); the original error is raised instead", type(e).__name__)


class AsyncUnitOfWork:
    """The reads bench_call makes and the ledger insert, with the SQL of PgReleases, PgKnowledge and the sync
    bench's ledger sink. The bench never asks for admin review, so the scope filter is the caller's scopes."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    def _scope_params(self) -> dict[str, str]:
        caller = self._session.caller
        return {"scope_org": caller.org_id, "scope_team": caller.team_id, "scope_principal": caller.principal_id}

    async def current_release(self) -> int:
        rows = await self._session.fetch(_CURRENT_RELEASE, {"org": self._session.caller.org_id})
        match rows:
            case [row]:
                return row["current_release_id"]
            case _:
                raise StoreError("the caller's org has no release pointer; it has not been seeded")

    async def list_visible(self, release_id: int, *, limit: int) -> list[KnowledgeRevision]:
        query = sql.SQL(
            "SELECT {columns} FROM knowledge_revisions WHERE {scope} AND {live} ORDER BY revision_id LIMIT %(limit)s"
        ).format(columns=_REVISION_COLUMNS, scope=_CALLER_SCOPES, live=_LIVE_AT)
        params = {**self._scope_params(), "release_id": release_id, "limit": limit}
        return [_revision(row) for row in await self._session.fetch(query, params)]

    async def get(self, revision_id: int, release_id: int) -> KnowledgeRevision | None:
        query = sql.SQL(
            "SELECT {columns} FROM knowledge_revisions WHERE revision_id = %(revision_id)s AND {scope} AND {live}"
        ).format(columns=_REVISION_COLUMNS, scope=_CALLER_SCOPES, live=_LIVE_AT)
        params = {**self._scope_params(), "release_id": release_id, "revision_id": revision_id}
        match await self._session.fetch(query, params):
            case [row]:
                return _revision(row)
            case _:
                return None

    async def insert_ledger(self, row: LedgerRow) -> None:
        _ = await self._session.fetch(INSERT_LEDGER, asdict(row))


class AsyncStore:
    """read_tx and write_tx as PgStore has them: admission before a connection is taken, one pooled connection
    per transaction, READ ONLY or READ WRITE, commit when the block ends, rollback when it raises."""

    def __init__(
        self, pool: AsyncPool, *, transaction_timeout_s: float, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self._pool = pool
        self._transaction_timeout_s = transaction_timeout_s
        self._clock = clock

    @asynccontextmanager
    async def read_tx(self, caller: CallerPrincipal) -> AsyncGenerator[AsyncUnitOfWork]:
        _admit(caller, False, None)
        async with self._transaction(caller, writing=False) as uow:
            yield uow

    @asynccontextmanager
    async def write_tx(self, caller: CallerPrincipal) -> AsyncGenerator[AsyncUnitOfWork]:
        _admit(caller, False, None)
        async with self._transaction(caller, writing=True) as uow:
            yield uow

    @asynccontextmanager
    async def _transaction(self, caller: CallerPrincipal, *, writing: bool) -> AsyncGenerator[AsyncUnitOfWork]:
        async with self._connection(writing) as conn:
            deadline = self._clock() + self._transaction_timeout_s
            session = AsyncSession(conn, caller, writing=writing, deadline=deadline, clock=self._clock)
            try:
                yield AsyncUnitOfWork(session)
            except BaseException:
                await session.abort()
                raise
            await session.commit()

    @asynccontextmanager
    async def _connection(self, writing: bool) -> AsyncGenerator[AsyncConnection]:
        mode = "SET TRANSACTION READ WRITE" if writing else "SET TRANSACTION READ ONLY"
        for attempt in range(1, _START_ATTEMPTS + 1):
            conn = await _checkout(self._pool)
            try:
                try:
                    _ = await conn.execute(mode)
                except psycopg.Error as e:
                    if conn.broken and attempt < _START_ATTEMPTS:
                        continue
                    raise store_error(e, broken=conn.broken, writing=False) from e
                yield conn
                return
            finally:
                await put_back(self._pool, conn)
