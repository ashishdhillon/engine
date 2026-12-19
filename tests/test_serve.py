"""dure-serve: it builds the app on Postgres with the settings from the environment, hands uvicorn the app object
(so one process) on the loopback bind, and stops before serving when a setting or the database role is wrong."""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, cast

import psycopg
import pytest
import uvicorn
from fastapi import FastAPI
from fastapi.testclient import TestClient
from psycopg_pool import PoolTimeout

from dure_mem.adapters import cli
from dure_mem.adapters.mcp import server
from dure_mem.config import MIGRATOR_URL_ENV
from dure_mem.domain.tokens import IssuedToken
from dure_mem.infra.postgres import role_check
from tests.db import DbUnderTest
from tests.mcp_http_client import INITIALIZE, post

SERVE_ENV = (
    "DURE_DB_URL",
    "DURE_PORT",
    "DURE_ALLOWED_HOSTS",
    "DURE_ALLOWED_ORIGINS",
    "DURE_MAX_REQUEST_BODY_BYTES",
    "DURE_REQUEST_TIME_LIMIT_S",
    "WEB_CONCURRENCY",
)
# The dure_app password the test databases use.
APP_PASSWORD = "dure-app-test-password"


@dataclass
class FakeUvicorn:
    """Stands in for uvicorn.run: records each call and, while the app is "running", sends it requests."""

    exercise: Callable[[FastAPI], None] = lambda _app: None
    calls: list[tuple[tuple[object, ...], dict[str, object]]] = field(default_factory=list)

    def run(self, *args: object, **kwargs: object) -> None:
        self.calls.append((args, kwargs))
        app = args[0]
        assert isinstance(app, FastAPI)
        self.exercise(app)


@pytest.fixture
def env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    for name in SERVE_ENV:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


@pytest.fixture
def fake_uvicorn(monkeypatch: pytest.MonkeyPatch) -> FakeUvicorn:
    fake = FakeUvicorn()
    monkeypatch.setattr(uvicorn, "run", fake.run)
    return fake


def issue_admin_token(db: DbUnderTest, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> str:
    monkeypatch.setenv(MIGRATOR_URL_ENV, db.migrator_url)
    assert cli.main(["seed-org", "--org", "acme", "--admin", "ada", "--team", "core"]) == 0
    token = capsys.readouterr().out.strip().splitlines()[-1]
    monkeypatch.delenv(MIGRATOR_URL_ENV)  # the serving process never has it
    return token


# Platforms that set WEB_CONCURRENCY for every process; uvicorn reads it unless workers is passed.
@pytest.mark.parametrize("web_concurrency", [None, "2", ""], ids=["unset", "two", "empty"])
def test_serve_runs_one_process_on_the_loopback_bind_with_the_settings(
    fresh_db: DbUnderTest,
    env: pytest.MonkeyPatch,
    fake_uvicorn: FakeUvicorn,
    capsys: pytest.CaptureFixture[str],
    web_concurrency: str | None,
) -> None:
    token = issue_admin_token(fresh_db, env, capsys)
    if web_concurrency is not None:
        env.setenv("WEB_CONCURRENCY", web_concurrency)
    env.setenv("DURE_DB_URL", fresh_db.app_url)
    env.setenv("DURE_PORT", "8123")
    env.setenv("DURE_ALLOWED_HOSTS", "mem.example.com")
    statuses: dict[str, int] = {}

    def exercise(app: FastAPI) -> None:
        with TestClient(app, base_url="https://mem.example.com") as client:
            statuses["token"] = post(client, INITIALIZE, token).status_code
            statuses["no token"] = post(client, INITIALIZE, None).status_code
            statuses["other host"] = post(client, INITIALIZE, token, Host="evil.example").status_code

    fake_uvicorn.exercise = exercise
    assert server.main([]) == 0
    [(args, kwargs)] = fake_uvicorn.calls
    # An app object, not an import string: uvicorn starts worker processes only from an import string.
    assert isinstance(args[0], FastAPI)
    assert kwargs == {
        "host": "127.0.0.1",
        "port": 8123,
        "access_log": False,
        "proxy_headers": False,
        "server_header": False,
        "workers": 1,
    }
    assert statuses == {"token": 200, "no token": 401, "other host": 421}
    # The real uvicorn, given these arguments, plans one worker whatever WEB_CONCURRENCY says.
    assert uvicorn.Config(args[0], **cast(dict[str, Any], kwargs)).workers == 1  # pyright: ignore[reportExplicitAny]


def test_serve_checks_the_token_against_the_database_on_each_request(
    fresh_db: DbUnderTest, env: pytest.MonkeyPatch, fake_uvicorn: FakeUvicorn, capsys: pytest.CaptureFixture[str]
) -> None:
    token = issue_admin_token(fresh_db, env, capsys)
    env.setenv("DURE_DB_URL", fresh_db.app_url)
    statuses: list[int] = []

    def exercise(app: FastAPI) -> None:
        with TestClient(app, base_url="http://127.0.0.1:8000") as client:
            statuses.append(post(client, INITIALIZE, token).status_code)
            env.setenv(MIGRATOR_URL_ENV, fresh_db.migrator_url)
            token_id = _token_id(fresh_db, token)
            assert cli.main(["token", "revoke", "--org", "acme", "--token-id", token_id]) == 0
            statuses.append(post(client, INITIALIZE, token).status_code)

    fake_uvicorn.exercise = exercise
    assert server.main([]) == 0
    assert statuses == [200, 401]


def _token_id(db: DbUnderTest, token: str) -> str:
    with psycopg.connect(db.migrator_url) as conn:
        row = conn.execute("SELECT token_id FROM api_tokens WHERE token_hash = %s", (IssuedToken.digest_of(token),)).fetchone()
    assert row is not None
    return str(row[0])


@pytest.mark.parametrize(
    ("variable", "value"),
    [("DURE_DB_URL", ""), ("DURE_PORT", "0"), ("DURE_ALLOWED_HOSTS", "Mem.example.com")],
    ids=["no-db-url", "port", "host"],
)
def test_serve_stops_with_exit_2_on_a_bad_setting_and_names_it(
    env: pytest.MonkeyPatch, fake_uvicorn: FakeUvicorn, capsys: pytest.CaptureFixture[str], variable: str, value: str
) -> None:
    env.setenv("DURE_DB_URL", "postgresql://dure_app@127.0.0.1:1/dure")
    env.setenv(variable, value)
    assert server.main([]) == 2
    assert variable in capsys.readouterr().err
    assert fake_uvicorn.calls == []


def test_serve_stops_with_exit_3_when_the_database_cannot_be_reached(
    env: pytest.MonkeyPatch, fake_uvicorn: FakeUvicorn, capsys: pytest.CaptureFixture[str]
) -> None:
    env.setenv("DURE_DB_URL", "postgresql://dure_app:s3cret-pw@127.0.0.1:1/dure?connect_timeout=1")
    assert server.main([]) == 3
    err = capsys.readouterr().err
    assert "cannot connect" in err
    assert "s3cret-pw" not in err
    assert fake_uvicorn.calls == []


@pytest.mark.parametrize(
    "failure",
    [psycopg.OperationalError("server closed the connection: host secret-detail"), PoolTimeout("no connection")],
    ids=["driver", "pool-timeout"],
)
def test_serve_stops_with_exit_3_when_the_role_check_cannot_run(
    fresh_db: DbUnderTest,
    env: pytest.MonkeyPatch,
    fake_uvicorn: FakeUvicorn,
    capsys: pytest.CaptureFixture[str],
    failure: psycopg.Error,
) -> None:
    def fail(conn: object) -> None:
        raise failure

    env.setenv("DURE_DB_URL", fresh_db.app_url)
    env.setattr(role_check, "verify_db_role", fail)
    assert server.main([]) == 3
    err = capsys.readouterr().err
    assert "cannot check the database role on dure_app@" in err
    assert f"({type(failure).__name__})" in err
    assert "secret-detail" not in err
    assert APP_PASSWORD not in err
    assert fake_uvicorn.calls == []


def test_serve_stops_with_exit_2_on_a_role_that_is_not_dure_app(
    fresh_db: DbUnderTest, env: pytest.MonkeyPatch, fake_uvicorn: FakeUvicorn, capsys: pytest.CaptureFixture[str]
) -> None:
    env.setenv("DURE_DB_URL", fresh_db.migrator_url)
    assert server.main([]) == 2
    assert "unsafe database role" in capsys.readouterr().err
    assert fake_uvicorn.calls == []


def test_serve_help_lists_each_exit_status(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        _ = server.main(["--help"])
    out = capsys.readouterr().out
    assert "  0  stopped" in out
    assert "  2  usage error, a missing or invalid setting, or a role that is not dure_app" in out
    assert "  3  the database could not be reached, or the role check could not run" in out


def test_serve_has_no_option_to_start_more_processes(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        _ = server.main(["--workers", "2"])
    assert "unrecognized arguments: --workers 2" in capsys.readouterr().err
