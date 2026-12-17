"""The connection pool: its settings, one connection per transaction, its timeouts and connect failures."""

from __future__ import annotations

import logging
import math
import time
import traceback
from collections.abc import Callable
from dataclasses import replace

import psycopg
import pytest
from psycopg import conninfo

from dure_mem.config import DbSettings, DbUrl, OperatorSettings, PoolSettings
from dure_mem.errors import DbConnectError, LockTimeoutError, StoreUnavailableError
from dure_mem.infra.postgres.pool import open_pool
from tests.db import DbUnderTest
from tests.store_db import Seeded, caller, open_store, pointer_locked

SECRET = "s3cret-Pa55word-xyz"


def test_pool_settings_defaults() -> None:
    settings = PoolSettings()

    assert (
        settings.min_size,
        settings.max_size,
        settings.checkout_timeout_s,
        settings.lock_timeout_s,
        settings.statement_timeout_s,
        settings.idle_in_transaction_timeout_s,
        settings.transaction_timeout_s,
    ) == (1, 10, 5.0, 5.0, 30.0, 30.0, 60.0)


@pytest.mark.parametrize(
    ("field", "overrides"),
    [
        ("min_size", {"min_size": 3, "max_size": 2}),
        ("min_size", {"min_size": -1}),
        ("max_size", {"max_size": 0}),
        ("checkout_timeout_s", {"checkout_timeout_s": math.nan}),
        ("checkout_timeout_s", {"checkout_timeout_s": 0.0}),
        ("lock_timeout_s", {"lock_timeout_s": math.inf}),
        ("lock_timeout_s", {"lock_timeout_s": -1.0}),
        ("lock_timeout_s", {"lock_timeout_s": 0.0004}),
        ("lock_timeout_s", {"lock_timeout_s": 2_147_483.648}),
        ("statement_timeout_s", {"statement_timeout_s": math.nan}),
        ("statement_timeout_s", {"statement_timeout_s": 0.0004}),
        ("statement_timeout_s", {"statement_timeout_s": 2_147_483.648}),
        ("statement_timeout_s", {"statement_timeout_s": 5.0, "lock_timeout_s": 5.0}),
        ("idle_in_transaction_timeout_s", {"idle_in_transaction_timeout_s": math.inf}),
        ("idle_in_transaction_timeout_s", {"idle_in_transaction_timeout_s": 0.0}),
        ("idle_in_transaction_timeout_s", {"idle_in_transaction_timeout_s": 2_147_483.648}),
        ("transaction_timeout_s", {"transaction_timeout_s": math.nan}),
        ("transaction_timeout_s", {"transaction_timeout_s": 0.0}),
    ],
    ids=[
        "min-over-max",
        "negative-min",
        "zero-max",
        "nan-checkout",
        "zero-checkout",
        "inf-lock",
        "negative-lock",
        "lock-below-1ms",
        "lock-above-int-max-ms",
        "nan-statement",
        "statement-below-1ms",
        "statement-above-int-max-ms",
        "statement-not-above-lock",
        "inf-idle",
        "zero-idle",
        "idle-above-int-max-ms",
        "nan-transaction",
        "zero-transaction",
    ],
)
def test_pool_settings_reject_a_bad_value(field: str, overrides: dict[str, float]) -> None:
    with pytest.raises(ValueError, match=field):
        _ = replace(PoolSettings(), **overrides)


@pytest.mark.parametrize(
    "overrides",
    [
        {"lock_timeout_s": 0.001},
        {"statement_timeout_s": 2_147_483.647},
        {"lock_timeout_s": 0.001, "statement_timeout_s": 0.002},
        {"idle_in_transaction_timeout_s": 0.001},
        {"idle_in_transaction_timeout_s": 2_147_483.647},
    ],
    ids=["lock-1ms", "statement-int-max-ms", "statement-1ms-above-lock", "idle-1ms", "idle-int-max-ms"],
)
def test_pool_settings_accept_the_server_timeouts_at_their_limits(overrides: dict[str, float]) -> None:
    settings = replace(PoolSettings(), **overrides)

    assert {name: getattr(settings, name) for name in overrides} == overrides


def test_every_pool_connection_has_the_server_timeouts(fresh_db: DbUnderTest) -> None:
    pool = open_pool(fresh_db.app_url, PoolSettings(min_size=2, max_size=2))
    names = ("lock_timeout", "statement_timeout", "idle_in_transaction_session_timeout")
    try:
        with pool.connection() as first, pool.connection() as second:
            values = [
                conn.execute("SELECT array_agg(current_setting(n)) FROM unnest(%s::text[]) AS n", (list(names),))
                .fetchone()
                for conn in (first, second)
            ]
    finally:
        pool.close()

    assert values == [(["5s", "30s", "30s"],), (["5s", "30s", "30s"],)]


def test_a_statement_past_statement_timeout_fails(seeded: Seeded) -> None:
    settings = PoolSettings(min_size=1, max_size=1, lock_timeout_s=0.1, statement_timeout_s=0.2)
    pool = open_pool(seeded.db.app_url, settings)
    try:
        with pytest.raises(psycopg.errors.QueryCanceled), pool.connection() as conn:
            _ = conn.execute("SELECT pg_sleep(2)")
    finally:
        pool.close()


def test_a_stalled_write_tx_loses_the_release_lock_after_the_idle_timeout(seeded: Seeded) -> None:
    # The first write takes the release lock and then stalls with its transaction open. The server ends its
    # session after the idle timeout, so the second write gets the lock within its lock_timeout.
    settings = PoolSettings(
        min_size=2, max_size=2, checkout_timeout_s=2.0, lock_timeout_s=2.0, idle_in_transaction_timeout_s=0.2
    )
    with (
        open_store(seeded.db.app_url, settings) as (store, _),
        pytest.raises(StoreUnavailableError) as caught,
        store.write_tx(caller()) as stalled,
    ):
        stalled.commit_release_lock()
        time.sleep(0.5)
        with store.write_tx(caller()) as next_write:
            next_write.commit_release_lock()

    assert caught.value.retryable is False


def test_a_password_that_is_not_utf8_is_refused_without_echoing_it() -> None:
    # %FF decodes to a byte that is not UTF-8; the driver's UnicodeDecodeError would carry the password bytes.
    url = f"postgresql://dure_app:%FF{SECRET}@127.0.0.1:5432/dure"

    with pytest.raises(DbConnectError) as caught:
        _ = open_pool(url, PoolSettings())

    shown = [str(caught.value), repr(caught.value), "".join(traceback.format_exception(caught.value))]
    assert [text for text in shown if SECRET in text] == []


def _db_settings(url: DbUrl) -> DbSettings:
    return DbSettings(app=url)


def _operator_settings(url: DbUrl) -> OperatorSettings:
    return OperatorSettings(migrator=url)


@pytest.mark.parametrize(
    ("settings", "env"),
    [(_db_settings, "DURE_DB_URL"), (_operator_settings, "DURE_MIGRATOR_DB_URL")],
    ids=["db", "operator"],
)
def test_settings_refuse_a_password_that_is_not_utf8_without_echoing_it(
    settings: Callable[[DbUrl], object], env: str
) -> None:
    # The driver fails to decode %FF with a UnicodeDecodeError whose .object holds the password bytes; DbUrl
    # must turn that into its placeholder, in the settings error and in its own repr.
    url = DbUrl(f"postgresql://dure_app:%FF{SECRET}@127.0.0.1:5432/dure")

    with pytest.raises(ValueError) as caught:
        settings(url)

    assert str(caught.value) == f"{env} is not a usable database url: <unparseable database url>"
    assert SECRET not in "".join(traceback.format_exception(caught.value))
    assert repr(url) == "DbUrl('<unparseable database url>')"


def test_every_pool_connection_has_tcp_keepalives(fresh_db: DbUnderTest) -> None:
    # A dead network path would otherwise leave a socket read blocked with no limit.
    pool = open_pool(fresh_db.app_url, PoolSettings(min_size=1, max_size=1))
    try:
        with pool.connection() as conn:
            params = conn.info.get_parameters()
    finally:
        pool.close()

    names = ("keepalives", "keepalives_idle", "keepalives_interval", "keepalives_count", "tcp_user_timeout")
    assert {name: params.get(name) for name in names} == {
        "keepalives": "1",
        "keepalives_idle": "30",
        "keepalives_interval": "10",
        "keepalives_count": "3",
        "tcp_user_timeout": "60000",
    }


def test_connection_returns_to_the_pool_when_the_transaction_ends(seeded: Seeded) -> None:
    settings = PoolSettings(min_size=1, max_size=1, checkout_timeout_s=0.5, lock_timeout_s=0.2)
    with open_store(seeded.db.app_url, settings) as (store, _):
        for _ in range(3):
            with store.read_tx(caller()) as uow:
                _ = uow.releases.current_id()
            with store.write_tx(caller()) as uow:
                uow.commit_release_lock()


def test_checkout_timeout_raises_a_retryable_store_error(seeded: Seeded) -> None:
    settings = PoolSettings(min_size=1, max_size=1, checkout_timeout_s=0.2, lock_timeout_s=0.2)
    with open_store(seeded.db.app_url, settings) as (store, pool), pool.connection():  # noqa: SIM117
        with pytest.raises(StoreUnavailableError) as caught, store.read_tx(caller()):
            pass

    assert caught.value.retryable is True


def test_lock_wait_past_lock_timeout_rolls_back_with_lock_timeout(seeded: Seeded) -> None:
    with open_store(seeded.db.app_url) as (store, _), pointer_locked(seeded.db.migrator_url, "acme-org"):  # noqa: SIM117
        with pytest.raises(LockTimeoutError), store.write_tx(caller()) as uow:
            uow.commit_release_lock()


def test_pool_connect_failure_hides_the_password(
    fresh_db: DbUnderTest, caplog: pytest.LogCaptureFixture
) -> None:
    url = conninfo.make_conninfo(fresh_db.app_url, password=SECRET)
    assert SECRET in url

    with caplog.at_level(logging.DEBUG), pytest.raises(DbConnectError) as caught:
        _ = open_pool(url, PoolSettings(checkout_timeout_s=0.5))

    shown = [str(caught.value), repr(caught.value), "".join(traceback.format_exception(caught.value)), caplog.text]
    assert [text for text in shown if SECRET in text] == []


def test_open_pool_refuses_an_unparseable_url_without_echoing_it() -> None:
    url = f"postgresql://dure_app:{SECRET}@[::1"

    with pytest.raises(DbConnectError) as caught:
        _ = open_pool(url, PoolSettings())

    assert SECRET not in str(caught.value)


@pytest.mark.parametrize("prefix", ["pw@", "pw/", "123/"], ids=["at-sign", "slash", "slash-after-digits"])
def test_a_password_with_an_unescaped_separator_is_hidden(
    fresh_db: DbUnderTest, caplog: pytest.LogCaptureFixture, prefix: str
) -> None:
    # Written unescaped on purpose: libpq then splits the URL inside the password. After "123/" the port it
    # reads is a valid number, so only the database name shows the split.
    parts = conninfo.conninfo_to_dict(fresh_db.app_url)
    url = f"postgresql://dure_app:{prefix}{SECRET}@{parts['host']}:{parts['port']}/{parts['dbname']}"
    assert SECRET in "".join(str(v) for v in conninfo.conninfo_to_dict(url).values() if v is not None)

    with caplog.at_level(logging.DEBUG), pytest.raises(DbConnectError) as caught:
        _ = open_pool(url, PoolSettings(checkout_timeout_s=0.5))

    shown = [str(caught.value), repr(caught.value), "".join(traceback.format_exception(caught.value)), caplog.text]
    assert [text for text in shown if SECRET in text] == []


@pytest.mark.parametrize(
    ("url", "named"),
    [
        ("postgresql://dure_app:pw@[::1]:1/dure", "dure_app@::1:1/dure"),
        ("postgresql://dure_app:pw@/dure?host=/nonexistent-socket-dir", "dure_app@/nonexistent-socket-dir"),
        ("postgresql://app%40corp.com:pw@127.0.0.1:1/dure", "app@corp.com@127.0.0.1:1/dure"),
        ("postgresql://app:pw@127.0.0.1:1,%2Fnonexistent-socket-dir/dure", "app@127.0.0.1,/nonexistent-socket-dir:1,/dure"),
        ("postgresql://app:pw@%2Fnonexistent-socket-dir,127.0.0.1:1/dure", "app@/nonexistent-socket-dir,127.0.0.1:,1/dure"),
    ],
    ids=["ipv6-host", "socket-directory", "encoded-at-in-user", "default-port-last", "default-port-first"],
)
def test_a_valid_url_is_not_taken_for_a_split_url(url: str, named: str) -> None:
    with pytest.raises(DbConnectError) as caught:
        _ = open_pool(url, PoolSettings(checkout_timeout_s=0.2))

    assert named in str(caught.value)
