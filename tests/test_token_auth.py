"""Bearer token verification, the generic 401 and the security log, with the in-memory store."""

from __future__ import annotations

import hashlib
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from typing import Annotated

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient
from starlette.requests import Request
from starlette.websockets import WebSocketDisconnect

from dure_mem.adapters.mcp.auth import MAX_TOKEN_LENGTH, AuthFailure, caller_of
from dure_mem.adapters.mcp.entry import DureMCPServer
from dure_mem.adapters.mcp.server import create_app
from dure_mem.domain.models import CallerPrincipal
from dure_mem.domain.principals import PrincipalRecord
from dure_mem.domain.tokens import IssuedToken, Scope
from dure_mem.errors import StoreUnavailableError
from dure_mem.ports.tokens import TokenMatch
from tests.auth_world import NOW, MemoryAudit, MemoryTokenStore, World
from tests.untyped import untyped_caller


def reason_of(world: World, headers: list[str]) -> str:
    with pytest.raises(AuthFailure) as e:
        _ = world.verifier.verify(headers)
    return e.value.reason


def test_valid_token_gives_identity_from_the_token_row_and_the_principals_registry(world: World):
    token = world.issue(kind="human")
    caller = world.verifier.verify([f"Bearer {token}"])
    assert caller == CallerPrincipal("org-1", "alice", "team-a", "reviewer", "human", frozenset({"memory:read"}))


REVIEWER_SCOPES: frozenset[Scope] = frozenset({"memory:read", "memory:write:team", "memory:decide", "memory:retract"})


def test_a_token_within_its_role_cap_keeps_all_its_scopes(world: World):
    token = world.issue(kind="human", scopes=REVIEWER_SCOPES)
    assert world.verifier.verify([f"Bearer {token}"]).scopes == REVIEWER_SCOPES


def test_a_demotion_takes_the_scopes_above_the_new_cap_from_the_next_request(world: World):
    token = world.issue(kind="human", scopes=REVIEWER_SCOPES)
    world.store.add_principal("org-1", PrincipalRecord("alice", "team-a", "member"))
    assert world.verifier.verify([f"Bearer {token}"]).scopes == {"memory:read", "memory:write:team"}


def test_store_keys_tokens_by_their_digest_only(world: World):
    token = world.issue()
    match = world.store.find_token(IssuedToken.digest_of(token))
    assert match is not None
    assert token not in repr(match)


def test_an_issued_token_keeps_its_plaintext_out_of_its_repr():
    token = IssuedToken.new()
    assert token.plaintext.startswith("dure_")
    assert token.plaintext not in repr(token)


def test_an_issued_token_digest_is_what_the_verifier_looks_up():
    # The one place the digest rule is written out: every other test reaches it through IssuedToken.digest_of.
    token = IssuedToken.new()
    assert token.digest == hashlib.sha256(token.plaintext.encode()).digest()


def test_an_issued_token_cannot_carry_the_digest_of_another_token():
    assert IssuedToken("dure_plain").digest == IssuedToken.digest_of("dure_plain")
    with pytest.raises(TypeError):
        _ = IssuedToken("dure_plain", b"not-the-digest")  # pyright: ignore[reportCallIssue]


GOOD_CALLER: dict[str, object] = {
    "org_id": "org-1",
    "principal_id": "alice",
    "team_id": "team-a",
    "role": "reviewer",
    "token_kind": "agent",
    "scopes": frozenset({"memory:read"}),
}


@pytest.mark.parametrize(
    ("field", "value", "problem"),
    [
        ("org_id", "", "org id must not be blank"),
        ("principal_id", "  ", "principal id must not be blank"),
        ("team_id", None, "team id must be a string, got NoneType"),
        ("role", "owner", "role 'owner' is not one of"),
        ("token_kind", "robot", "token_kind 'robot' is not one of"),
        ("scopes", {"memory:read"}, "scopes must be a frozenset of known scopes"),
        ("scopes", frozenset({1}), "scopes must be a frozenset of known scopes"),
        ("scopes", frozenset({"memory:read", "memory:everything"}), "scopes must be a frozenset of known scopes"),
    ],
)
def test_a_caller_principal_refuses_invalid_fields(field: str, value: object, problem: str):
    with pytest.raises(ValueError, match=problem):
        _ = untyped_caller(**{**GOOD_CALLER, field: value})


def test_a_caller_principal_reports_every_problem_at_once():
    fields = {**GOOD_CALLER, "org_id": "", "principal_id": "", "team_id": ""}
    with pytest.raises(
        ValueError, match="org id must not be blank; principal id must not be blank; team id must not be blank"
    ):
        _ = untyped_caller(**fields)


class CountingStore:
    def __init__(self, inner: MemoryTokenStore) -> None:
        self.inner: MemoryTokenStore = inner
        self.lookups: int = 0

    def find_token(self, token_hash: bytes) -> TokenMatch | None:
        self.lookups += 1
        return self.inner.find_token(token_hash)



def test_an_overlong_token_is_refused_before_the_store_is_asked(world: World):
    store = CountingStore(world.store)
    world.verifier.store = store
    assert reason_of(world, ["Bearer " + "a" * (MAX_TOKEN_LENGTH + 1)]) == "TOKEN_INVALID"
    assert store.lookups == 0
    assert reason_of(world, ["Bearer " + "a" * MAX_TOKEN_LENGTH]) == "TOKEN_INVALID"
    assert store.lookups == 1


@pytest.mark.parametrize(
    ("headers", "reason"),
    [
        ([], "TOKEN_MISSING"),
        (["Basic YWxpY2U6cHc="], "TOKEN_MISSING"),
        (["Bearer"], "TOKEN_INVALID"),
        (["Bearer two words"], "TOKEN_INVALID"),
        (["Bearer " + "x" * 600], "TOKEN_INVALID"),
        (["Bearer dure_not-issued"], "TOKEN_INVALID"),
    ],
)
def test_bad_headers_are_rejected_with_their_reason(world: World, headers: list[str], reason: str):
    assert reason_of(world, headers) == reason


def test_two_authorization_headers_are_rejected(world: World):
    token = world.issue()
    assert reason_of(world, [f"Bearer {token}", f"Bearer {token}"]) == "TOKEN_INVALID"


def test_scheme_is_case_insensitive(world: World):
    token = world.issue()
    assert world.verifier.verify([f"bearer {token}"]).principal_id == "alice"


def test_revocation_applies_from_the_next_request(world: World):
    token = world.issue()
    _ = world.verifier.verify([f"Bearer {token}"])
    world.store.revoke(world.token_id_of(token), NOW)
    assert reason_of(world, [f"Bearer {token}"]) == "TOKEN_REVOKED"


def test_an_expired_token_is_token_invalid(world: World):
    token = world.issue(expires_at=NOW + timedelta(hours=1))
    world.now = NOW + timedelta(hours=1)
    assert reason_of(world, [f"Bearer {token}"]) == "TOKEN_INVALID"


def test_a_null_expiry_never_expires(world: World):
    token = world.issue(expires_at=None)
    world.now = NOW + timedelta(days=3650)
    assert world.verifier.verify([f"Bearer {token}"]).principal_id == "alice"


def test_an_expiry_without_a_time_zone_is_token_invalid_not_a_crash(world: World):
    token = world.issue(expires_at=datetime(2030, 1, 1))  # naive, so it cannot be compared with the clock
    assert reason_of(world, [f"Bearer {token}"]) == "TOKEN_INVALID"


def test_token_whose_principal_is_not_registered_is_rejected(world: World):
    token = world.issue(principal_id="ghost")
    assert reason_of(world, [f"Bearer {token}"]) == "TOKEN_INVALID"


def app_with_whoami(world: World) -> FastAPI:
    app = create_app(world.verifier, DureMCPServer(MemoryAudit()))

    @app.get("/whoami")
    def whoami(caller: Annotated[CallerPrincipal, Depends(caller_of)]) -> dict[str, str]:
        return {"principal_id": caller.principal_id, "team_id": caller.team_id, "role": caller.role}

    return app


@pytest.mark.parametrize("reason", ["TOKEN_MISSING", "TOKEN_INVALID", "TOKEN_REVOKED"])
def test_every_failure_gets_the_same_generic_401(world: World, reason: str):
    revoked = world.issue()
    world.store.revoke(world.token_id_of(revoked), NOW)
    headers = {
        "TOKEN_MISSING": {},
        "TOKEN_INVALID": {"Authorization": "Bearer dure_forged"},
        "TOKEN_REVOKED": {"Authorization": f"Bearer {revoked}"},
    }[reason]
    response = TestClient(app_with_whoami(world)).get("/whoami", headers=headers)
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    assert response.text == '{"error":"unauthorized"}'


def test_the_reason_and_token_id_are_in_the_security_log_message(world: World, caplog: pytest.LogCaptureFixture):
    caplog.set_level(logging.WARNING, logger="dure_mem.security")
    revoked = world.issue()
    token_id = world.token_id_of(revoked)
    world.store.revoke(token_id, NOW)
    _ = TestClient(app_with_whoami(world)).get("/whoami", headers={"Authorization": f"Bearer {revoked}"})
    [record] = caplog.records
    assert "TOKEN_REVOKED" in record.getMessage()
    assert f"token_id={token_id}" in record.getMessage()


@pytest.mark.parametrize("kind", ["revoked", "forged"])
def test_the_security_log_never_holds_token_text(world: World, caplog: pytest.LogCaptureFixture, kind: str):
    caplog.set_level(logging.WARNING, logger="dure_mem.security")
    token = world.issue() if kind == "revoked" else "dure_forged"
    if kind == "revoked":
        world.store.revoke(world.token_id_of(token), NOW)
    _ = TestClient(app_with_whoami(world)).get("/whoami", headers={"Authorization": f"Bearer {token}"})
    [record] = caplog.records  # the token reached the log path
    assert token not in f"{record.getMessage()} {record.__dict__}"


class BrokenStore:
    def find_token(self, token_hash: bytes) -> TokenMatch | None:
        raise RuntimeError('connection to server at "db.internal" failed')



def test_a_failing_token_store_is_a_generic_500_and_a_security_log_entry(
    world: World, caplog: pytest.LogCaptureFixture
):
    caplog.set_level(logging.ERROR, logger="dure_mem.security")
    world.verifier.store = BrokenStore()
    response = TestClient(app_with_whoami(world)).get("/whoami", headers={"Authorization": "Bearer dure_x"})
    assert response.status_code == 500
    assert response.json() == {"error": "internal"}
    [record] = caplog.records
    assert record.exc_info is not None


class BusyStore:
    def __init__(self, retryable: bool) -> None:
        self.retryable: bool = retryable

    def find_token(self, token_hash: bytes) -> TokenMatch | None:
        raise StoreUnavailableError("no database connection became free in time", retryable=self.retryable)


def test_a_busy_token_store_is_a_503_and_one_warning_without_a_traceback(
    world: World, caplog: pytest.LogCaptureFixture
):
    caplog.set_level(logging.WARNING, logger="dure_mem.security")
    world.verifier.store = BusyStore(retryable=True)
    response = TestClient(app_with_whoami(world)).get("/whoami", headers={"Authorization": "Bearer dure_x"})
    assert (response.status_code, response.json()) == (503, {"error": "unavailable"})
    [record] = caplog.records
    assert (record.levelno, record.exc_info) == (logging.WARNING, None)
    assert record.getMessage() == "auth check unavailable: no database connection became free in time path='/whoami'"


def test_a_lost_connection_that_cannot_be_retried_stays_a_500_with_a_traceback(
    world: World, caplog: pytest.LogCaptureFixture
):
    caplog.set_level(logging.ERROR, logger="dure_mem.security")
    world.verifier.store = BusyStore(retryable=False)
    response = TestClient(app_with_whoami(world)).get("/whoami", headers={"Authorization": "Bearer dure_x"})
    assert (response.status_code, response.json()) == (500, {"error": "internal"})
    [record] = caplog.records
    assert record.exc_info is not None


# A path that, written to the log as-is, would add a line that looks like the server's own.
FORGED_PATH = "/%0Aauth rejected: TOKEN_REVOKED token_id=tok-1 path=/mcp"


@pytest.mark.parametrize("store", ["working", "broken"])
def test_a_newline_in_the_path_cannot_forge_a_security_log_line(
    world: World, caplog: pytest.LogCaptureFixture, store: str
):
    caplog.set_level(logging.WARNING, logger="dure_mem.security")
    if store == "broken":
        world.verifier.store = BrokenStore()
    _ = TestClient(app_with_whoami(world)).get(FORGED_PATH, headers={"Authorization": "Bearer dure_x"})
    [record] = caplog.records
    message = record.getMessage()
    assert "\n" not in message
    assert r"path='/\nauth rejected" in message  # the newline is written escaped


class SlowStore:
    """Blocks in find_token until released, like a database call that hangs."""

    def __init__(self, inner: MemoryTokenStore) -> None:
        self.inner: MemoryTokenStore = inner
        self.entered: threading.Event = threading.Event()
        self.release: threading.Event = threading.Event()

    def find_token(self, token_hash: bytes) -> TokenMatch | None:
        self.entered.set()
        _ = self.release.wait(3)
        return self.inner.find_token(token_hash)



def test_a_slow_token_store_does_not_hold_up_other_requests(world: World):
    store = SlowStore(world.store)
    world.verifier.store = store
    # One client, so both requests share one event loop, as they do in a server.
    with TestClient(create_app(world.verifier, DureMCPServer(MemoryAudit()))) as client, ThreadPoolExecutor(1) as pool:
        slow = pool.submit(client.get, "/mcp", headers={"Authorization": "Bearer dure_x"})
        assert store.entered.wait(3)
        started = time.monotonic()
        assert client.get("/healthz").status_code == 200
        assert time.monotonic() - started < 1
        store.release.set()
        assert slow.result().status_code == 401


def test_client_sent_team_and_role_are_ignored(world: World):
    token = world.issue()
    client = TestClient(app_with_whoami(world))
    response = client.get(
        "/whoami?team_id=team-b&role=admin",
        headers={"Authorization": f"Bearer {token}", "X-Team-Id": "team-b", "X-Role": "admin"},
    )
    assert response.status_code == 200
    assert response.json() == {"principal_id": "alice", "team_id": "team-a", "role": "reviewer"}


@pytest.mark.parametrize("path", ["/openapi.json", "/docs", "/redoc"])
def test_schema_pages_are_not_served(world: World, path: str):
    client = TestClient(create_app(world.verifier, DureMCPServer(MemoryAudit())))
    response = client.get(path, headers={"Authorization": f"Bearer {world.issue()}"})
    assert response.status_code == 404


@pytest.mark.parametrize("path", ["/healthz/", "/healthz/x", "/healthzz", "//healthz"])
def test_only_the_exact_public_path_skips_the_token(world: World, path: str):
    client = TestClient(create_app(world.verifier, DureMCPServer(MemoryAudit())))
    assert client.get(path).status_code == 401


def test_a_websocket_handshake_is_refused(world: World):
    client = TestClient(create_app(world.verifier, DureMCPServer(MemoryAudit())))
    with pytest.raises(WebSocketDisconnect) as e, client.websocket_connect(
        "/healthz", headers={"Authorization": f"Bearer {world.issue()}"}
    ):
        pass
    assert e.value.code == 1008


def test_caller_of_refuses_a_request_that_did_not_pass_the_middleware():
    request = Request({"type": "http", "method": "GET", "path": "/", "headers": [], "query_string": b""})
    with pytest.raises(TypeError):
        _ = caller_of(request)
