"""Transaction safety: lost connections, caught failures, rollback errors and per-request settings."""

from __future__ import annotations

import contextlib
import logging
import time
from typing import Any, NoReturn

import psycopg
import pytest
from psycopg_pool import ConnectionPool

from dure_mem.config import PoolSettings
from dure_mem.errors import (
    CommitRefusedError,
    LockTimeoutError,
    StoreError,
    StoreUnavailableError,
)
from dure_mem.infra.postgres.connection_type import Connection
from dure_mem.infra.postgres.pool import Pool
from dure_mem.infra.postgres.session import Session
from dure_mem.infra.postgres.uow import PgStore
from tests.store_db import (
    ONE_CONNECTION,
    Seeded,
    caller,
    open_store,
    pointer_locked,
    terminate_app_connections,
)


def test_connection_dropped_before_commit_of_a_write_tx_is_not_retryable(seeded: Seeded) -> None:
    # The block ends normally, so the loss surfaces at COMMIT.
    with (
        open_store(seeded.db.app_url) as (store, _),
        pytest.raises(StoreUnavailableError) as caught,
        store.write_tx(caller()) as uow,
    ):
        uow.commit_release_lock()
        terminate_app_connections(seeded.db.migrator_url, seeded.db.name)

    assert caught.value.retryable is False


def test_connection_dropped_inside_a_write_tx_block_is_not_retryable(seeded: Seeded) -> None:
    # The next repository call inside the block meets the loss, through the guarded path.
    with (
        open_store(seeded.db.app_url) as (store, _),
        pytest.raises(StoreUnavailableError) as caught,
        store.write_tx(caller()) as uow,
    ):
        uow.commit_release_lock()
        terminate_app_connections(seeded.db.migrator_url, seeded.db.name)
        _ = uow.releases.current_id()

    assert caught.value.retryable is False


def test_dropped_connection_inside_read_tx_is_retryable(seeded: Seeded) -> None:
    with (
        open_store(seeded.db.app_url) as (store, _),
        pytest.raises(StoreUnavailableError) as caught,
        store.read_tx(caller()) as uow,
    ):
        release = uow.releases.current_id()
        terminate_app_connections(seeded.db.migrator_url, seeded.db.name)
        _ = uow.knowledge.list_visible(release, limit=10)

    assert caught.value.retryable is True


@pytest.mark.parametrize("kind", ["read", "write"])
def test_dropped_idle_connection_is_replaced_before_the_next_transaction(seeded: Seeded, kind: str) -> None:
    with open_store(seeded.db.app_url) as (store, _):
        with store.read_tx(caller()) as uow:
            _ = uow.releases.current_id()
        terminate_app_connections(seeded.db.migrator_url, seeded.db.name)

        tx = store.read_tx if kind == "read" else store.write_tx
        with tx(caller()) as uow:
            release = uow.releases.current_id()

    assert release > 0


def test_connection_lost_before_the_transaction_starts_gets_one_more_attempt(seeded: Seeded) -> None:
    # No check on checkout, so the dead connection reaches the store and only its own retry can recover.
    pool: Pool = ConnectionPool(seeded.db.app_url, min_size=1, max_size=1, timeout=5.0, open=True)
    with pool:
        store = PgStore(pool, transaction_timeout_s=60.0)
        with store.read_tx(caller()) as uow:
            _ = uow.releases.current_id()
        terminate_app_connections(seeded.db.migrator_url, seeded.db.name)

        with store.read_tx(caller()) as uow:
            release = uow.releases.current_id()

    assert release > 0


def test_commit_is_refused_after_a_caught_database_failure(seeded: Seeded) -> None:
    with open_store(seeded.db.app_url) as (store, _), pointer_locked(seeded.db.migrator_url, "acme-org"):  # noqa: SIM117
        with pytest.raises(CommitRefusedError) as caught, store.write_tx(caller()) as uow:
            with contextlib.suppress(LockTimeoutError):
                uow.commit_release_lock()

    assert isinstance(caught.value.__cause__, LockTimeoutError)


SHORT_TRANSACTION = PoolSettings(
    min_size=1, max_size=1, checkout_timeout_s=2.0, lock_timeout_s=0.2, transaction_timeout_s=0.3
)


def test_a_statement_after_the_transaction_timeout_is_refused(seeded: Seeded) -> None:
    # Each statement is short, so only a limit on the whole transaction stops it holding the release lock.
    settings = SHORT_TRANSACTION
    with (
        open_store(seeded.db.app_url, settings) as (store, _),
        pytest.raises(StoreError, match=r"^the transaction ran past transaction_timeout") as caught,
        store.write_tx(caller()) as uow,
    ):
        _ = uow.commit_release_lock()
        time.sleep(0.4)
        _ = uow.releases.current_id()

    assert caught.value.retryable is False


def test_a_caught_transaction_timeout_still_refuses_the_commit(seeded: Seeded) -> None:
    settings = SHORT_TRANSACTION
    with (
        open_store(seeded.db.app_url, settings) as (store, _),
        pytest.raises(CommitRefusedError),
        store.write_tx(caller()) as uow,
    ):
        _ = uow.commit_release_lock()
        time.sleep(0.4)
        with contextlib.suppress(StoreError):
            _ = uow.releases.current_id()


def test_commit_is_refused_after_a_caught_failure_outside_the_database(seeded: Seeded) -> None:
    with (
        open_store(seeded.db.app_url) as (store, _),
        pytest.raises(CommitRefusedError) as caught,
        store.write_tx(caller()) as uow,
    ):
        release = uow.releases.current_id()
        with contextlib.suppress(ValueError):
            _ = uow.knowledge.list_visible(release, limit=0)

    assert isinstance(caught.value.__cause__, ValueError)


def test_rollback_error_does_not_hide_the_original_error(
    seeded: Seeded, caplog: pytest.LogCaptureFixture
) -> None:
    with open_store(seeded.db.app_url) as (store, _), pointer_locked(seeded.db.migrator_url, "acme-org"):  # noqa: SIM117
        with caplog.at_level(logging.WARNING), pytest.raises(LockTimeoutError), store.write_tx(caller()) as uow:
            try:
                uow.commit_release_lock()
            finally:
                terminate_app_connections(seeded.db.migrator_url, seeded.db.name)

    assert "rollback failed" in caplog.text


def test_set_local_applies_inside_the_transaction(seeded: Seeded) -> None:
    with open_store(seeded.db.app_url) as (store, _), store.read_tx(caller()) as uow:
        applied = uow.set_local("hnsw.iterative_scan", "relaxed_order")

    assert applied == "relaxed_order"


def test_set_local_value_is_gone_on_the_next_checkout(seeded: Seeded) -> None:
    with open_store(seeded.db.app_url, ONE_CONNECTION) as (store, pool):
        # Using the vector type loads pgvector in this session, so the setting has its real default, "off".
        with pool.connection() as conn:
            _ = conn.execute("SELECT NULL::vector")
        with store.read_tx(caller()) as uow:
            _ = uow.set_local("hnsw.iterative_scan", "relaxed_order")

        with pool.connection() as conn:
            row = conn.execute("SELECT current_setting('hnsw.iterative_scan')").fetchone()

    assert row == ("off",)


POOL_ROLLBACK_WARNING = "rolling back returned connection"


def test_a_unit_of_work_cannot_be_used_after_its_block(seeded: Seeded) -> None:
    with open_store(seeded.db.app_url, ONE_CONNECTION) as (store, _):
        with store.read_tx(caller()) as stale:
            pass

        with store.write_tx(caller("globex-org", "alice")), pytest.raises(StoreError, match="ended"):
            stale.commit_release_lock()


def test_repositories_cannot_be_used_after_the_block(seeded: Seeded) -> None:
    with open_store(seeded.db.app_url) as (store, _):
        with store.read_tx(caller()) as stale:
            releases = stale.releases

        with pytest.raises(StoreError, match="ended"):
            _ = releases.current_id()


def test_an_interrupt_while_starting_returns_the_connection(
    seeded: Seeded, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = PoolSettings(min_size=1, max_size=1, checkout_timeout_s=0.5, lock_timeout_s=0.2)
    real_execute = psycopg.Connection.execute

    # Stands in for Connection.execute: SET TRANSACTION is interrupted, any other call is passed through as is.
    def interrupted(
        self: Connection, query: Any, *args: Any, **kwargs: Any  # pyright: ignore[reportExplicitAny]
    ) -> Any:  # pyright: ignore[reportExplicitAny]
        if str(query).startswith("SET TRANSACTION"):
            raise KeyboardInterrupt
        return real_execute(self, query, *args, **kwargs)

    with open_store(seeded.db.app_url, settings) as (store, _):
        with monkeypatch.context() as patch:
            patch.setattr(psycopg.Connection, "execute", interrupted)
            with pytest.raises(KeyboardInterrupt), store.read_tx(caller()):
                pass

        with store.read_tx(caller()) as uow:
            release = uow.releases.current_id()

    assert release > 0


def test_a_failure_at_commit_leaves_as_a_store_error(store: PgStore, monkeypatch: pytest.MonkeyPatch) -> None:
    def deferred_check_fails(self: Connection) -> None:
        raise psycopg.errors.CheckViolation("confirm release has no decision record")

    with pytest.raises(StoreError) as caught, store.write_tx(caller()) as uow:
        uow.commit_release_lock()
        monkeypatch.setattr(psycopg.Connection, "commit", deferred_check_fails)

    assert (type(caught.value), caught.value.sqlstate) == (StoreError, "23514")


def test_a_closed_pool_gives_a_store_error_that_is_not_retryable(seeded: Seeded) -> None:
    with open_store(seeded.db.app_url) as (store, pool):
        pool.close()

        with pytest.raises(StoreUnavailableError) as caught, store.read_tx(caller()):
            pass

    assert caught.value.retryable is False


def test_commit_is_refused_after_a_caught_interrupt(store: PgStore, monkeypatch: pytest.MonkeyPatch) -> None:
    def interrupted(self: Session, query: object, params: object) -> NoReturn:
        raise KeyboardInterrupt

    with pytest.raises(CommitRefusedError), store.write_tx(caller()) as uow:
        monkeypatch.setattr(Session, "fetch", interrupted)
        with contextlib.suppress(KeyboardInterrupt):
            _ = uow.releases.current_id()
        monkeypatch.undo()


@pytest.mark.parametrize("failure", [ValueError, KeyboardInterrupt], ids=["exception", "interrupt"])
def test_the_store_rolls_back_before_returning_the_connection(
    seeded: Seeded, caplog: pytest.LogCaptureFixture, failure: type[BaseException]
) -> None:
    with (
        open_store(seeded.db.app_url) as (store, _),
        caplog.at_level(logging.WARNING, logger="psycopg.pool"),
        pytest.raises(failure),
        store.write_tx(caller()) as uow,
    ):
        uow.commit_release_lock()
        raise failure

    assert POOL_ROLLBACK_WARNING not in caplog.text


def test_a_refused_commit_rolls_back_before_returning_the_connection(
    seeded: Seeded, caplog: pytest.LogCaptureFixture
) -> None:
    with (
        open_store(seeded.db.app_url) as (store, _),
        caplog.at_level(logging.WARNING, logger="psycopg.pool"),
        pytest.raises(CommitRefusedError),
        store.write_tx(caller()) as uow,
    ):
        uow.commit_release_lock()
        with contextlib.suppress(ValueError):
            _ = uow.knowledge.list_visible(uow.releases.current_id(), limit=0)

    assert POOL_ROLLBACK_WARNING not in caplog.text


def test_the_pool_check_replaces_a_dead_idle_connection_at_checkout(seeded: Seeded) -> None:
    with open_store(seeded.db.app_url, ONE_CONNECTION) as (store, pool):
        with store.read_tx(caller()) as uow:
            _ = uow.releases.current_id()
        terminate_app_connections(seeded.db.migrator_url, seeded.db.name)
        _ = pool.pop_stats()

        with store.read_tx(caller()) as uow:
            _ = uow.releases.current_id()

        # One checkout: the store's own retry was not needed.
        assert pool.pop_stats().get("requests_num") == 1
