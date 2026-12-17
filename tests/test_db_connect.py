"""The database password never reaches an exception, a traceback or a log line."""

from __future__ import annotations

import traceback

import psycopg
import pytest
from psycopg import conninfo

from dure_mem.config import DbSettings, DbUrl
from dure_mem.errors import DbConnectError
from dure_mem.infra.postgres.connection import connect
from tests.db import DbUnderTest

SECRET = "s3cret-Pa55word-xyz"


def _assert_hidden(text: str) -> None:
    assert SECRET not in text


def test_wrong_password_does_not_leak(fresh_db: DbUnderTest) -> None:
    url = conninfo.make_conninfo(fresh_db.app_url, password=SECRET)
    with pytest.raises(DbConnectError) as caught:
        connect(url)
    err = caught.value
    assert "password authentication failed" in str(err)
    assert err.__suppress_context__
    _assert_hidden(str(err))
    _assert_hidden(repr(err))
    _assert_hidden("".join(traceback.format_exception(err)))


def test_a_password_that_matches_a_word_does_not_garble_the_message(fresh_db: DbUnderTest) -> None:
    # The user name appears in libpq's message, so a wrong password equal to it must not be masked there.
    url = conninfo.make_conninfo(fresh_db.app_url, password="dure_app")
    with pytest.raises(DbConnectError) as caught:
        connect(url)
    assert 'for user "dure_app"' in str(caught.value)


@pytest.mark.parametrize(
    "url", ["postgresql://localhost/%FF", "postgresql://app:%FF@localhost/dure"], ids=["dbname", "password"]
)
def test_connect_refuses_a_percent_escape_that_is_not_utf8(url: str) -> None:
    # The driver's own parse raises UnicodeDecodeError, not a psycopg error; checking that first keeps the case real.
    with pytest.raises(UnicodeDecodeError):
        conninfo.conninfo_to_dict(url)
    with pytest.raises(DbConnectError) as caught:
        connect(url)
    assert str(caught.value) == "cannot connect to <unparseable database url>"


def test_url_the_driver_echoes_does_not_leak() -> None:
    # A malformed IPv6 host makes libpq quote the whole URL, password included. Checking that first keeps
    # this test meaningful if a later psycopg stops echoing it.
    url = f"postgresql://dure_app:{SECRET}@[bad"
    with pytest.raises(psycopg.ProgrammingError, match=SECRET):
        psycopg.connect(url)
    with pytest.raises(DbConnectError) as caught:
        connect(url)
    _assert_hidden(str(caught.value))
    _assert_hidden("".join(traceback.format_exception(caught.value)))


def test_settings_repr_and_redacted_url_hide_the_password() -> None:
    url = DbUrl(f"postgresql://dure_app:{SECRET}@db.internal:5432/dure")
    settings = DbSettings(app=url)
    _assert_hidden(repr(settings))
    _assert_hidden(str(settings))
    assert url.redacted() == "dure_app@db.internal:5432/dure"


def test_connect_refuses_a_url_split_inside_the_password() -> None:
    url = "postgresql://app:pa@ss@db.invalid:5432/dure"
    # libpq reads the host as ss@db.invalid and its own message names it; checking that first keeps the case real.
    with pytest.raises(psycopg.OperationalError, match=r"ss@db\.invalid"):
        psycopg.connect(url, connect_timeout=1)
    with pytest.raises(DbConnectError) as caught:
        connect(url)
    assert str(caught.value) == (
        "cannot connect to <ambiguous database url: percent-encode @, / and ? anywhere in the url>"
    )
