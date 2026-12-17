"""The app role's connection pool."""

from __future__ import annotations

from typing import Any

import psycopg
from psycopg_pool import ConnectionPool, PoolTimeout

from dure_mem.config import DbUrl, PoolSettings
from dure_mem.errors import DbConnectError

Pool = ConnectionPool[psycopg.Connection[Any]]


def _server_timeouts(settings: PoolSettings) -> dict[str, str]:
    """The Postgres timeout settings each pooled connection gets, in the whole milliseconds the server takes."""
    seconds = {
        "lock_timeout": settings.lock_timeout_s,
        "statement_timeout": settings.statement_timeout_s,
        "idle_in_transaction_session_timeout": settings.idle_in_transaction_timeout_s,
    }
    return {name: f"{round(value * 1000)}ms" for name, value in seconds.items()}


# A dead network path leaves a socket read blocked, and no server timeout reaches it. Keepalives probe an idle
# connection after 30 s, every 10 s, 3 times; tcp_user_timeout drops one whose sent data stays unacknowledged
# for 60 s, where the platform supports it.
_TCP_KEEPALIVES: dict[str, Any] = {
    "keepalives": 1,
    "keepalives_idle": 30,
    "keepalives_interval": 10,
    "keepalives_count": 3,
    "tcp_user_timeout": 60_000,
}


def open_pool(url: str, settings: PoolSettings) -> Pool:
    """Open the pool and wait for min_size connections, or raise DbConnectError naming the server but not the
    password. Each connection gets TCP keepalives and the server timeouts when it is created; the pool checks
    a connection when it is checked out and replaces it if it is dead, before any transaction starts on it."""
    db_url = DbUrl(url)
    # Refused before the pool tries to connect, so neither this error nor the pool's warnings show a string that
    # libpq may have split inside the password, or quote one it cannot parse.
    if not db_url.is_unambiguous:
        raise DbConnectError(f"cannot connect to {db_url.redacted()}")

    timeouts = _server_timeouts(settings)

    def configure(conn: psycopg.Connection[Any]) -> None:
        for name, value in timeouts.items():
            _ = conn.execute("SELECT set_config(%s, %s, false)", (name, value))
        conn.commit()

    pool: Pool = ConnectionPool(
        url,
        min_size=settings.min_size,
        max_size=settings.max_size,
        timeout=settings.checkout_timeout_s,
        kwargs=_TCP_KEEPALIVES,
        configure=configure,
        check=ConnectionPool.check_connection,
        open=False,
    )
    try:
        pool.open(wait=True, timeout=settings.checkout_timeout_s)
    except PoolTimeout as e:
        pool.close()
        # The pool logs why each attempt failed; the timeout itself carries no server detail or secret.
        raise DbConnectError(
            f"cannot connect to {db_url.redacted()}: no connection within {settings.checkout_timeout_s} s"
        ) from e
    return pool
