"""The database password never reaches an exception, a traceback or a log line."""

from __future__ import annotations

import logging
import traceback

import psycopg
import pytest
from psycopg import conninfo

from dure_mem.config import DbSettings, redact_url
from dure_mem.errors import DbConnectError
from dure_mem.infra.postgres.connection import connect
from tests.db import DbUnderTest

SECRET = "s3cret-Pa55word-xyz"


def _assert_hidden(text: str) -> None:
    assert SECRET not in text


def test_wrong_password_does_not_leak(fresh_db: DbUnderTest, caplog: pytest.LogCaptureFixture) -> None:
    url = conninfo.make_conninfo(fresh_db.app_url, password=SECRET)
    logger = logging.getLogger("dure_mem.test")
    with caplog.at_level(logging.DEBUG), pytest.raises(DbConnectError) as caught:
        try:
            connect(url)
        except DbConnectError:
            logger.exception("startup failed")
            raise
    err = caught.value
    assert "password authentication failed" in str(err)
    assert err.__cause__ is None
    assert err.__context__ is None or err.__suppress_context__
    _assert_hidden(str(err))
    _assert_hidden(repr(err))
    _assert_hidden("".join(traceback.format_exception(err)))
    _assert_hidden(caplog.text)


def test_a_password_that_matches_a_word_does_not_garble_the_message(fresh_db: DbUnderTest) -> None:
    # The user name appears in libpq's message, so a wrong password equal to it must not be masked there.
    url = conninfo.make_conninfo(fresh_db.app_url, password="dure_app")
    with pytest.raises(DbConnectError) as caught:
        connect(url)
    assert 'for user "dure_app"' in str(caught.value)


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


def test_settings_repr_and_redact_hide_the_password() -> None:
    url = f"postgresql://dure_app:{SECRET}@db.internal:5432/dure"
    settings = DbSettings(app_url=url)
    _assert_hidden(repr(settings))
    _assert_hidden(str(settings))
    assert redact_url(url) == "dure_app@db.internal:5432/dure"
