"""The HTTP boundary of a team deployment behind a TLS reverse proxy: the deployment Host and Origin are served and
any other gets 421 or 403, the request body and the request time are bounded, and no log holds token text."""

import json
import logging
import time
from collections.abc import Iterator

import anyio
import pytest
from fastapi.testclient import TestClient
from mcp.server.mcpserver import Context
from starlette.types import Message, Receive, Scope, Send

from dure_mem.adapters.mcp.entry import READ, TOOL_RULES, DureMCPServer, tool_caller
from dure_mem.adapters.mcp.server import MCP_PATH, create_app
from dure_mem.adapters.mcp.time_limit import RequestTimeLimitMiddleware
from dure_mem.config import ServerSettings
from dure_mem.ports.tokens import TokenMatch
from tests.auth_world import NOW, MemoryAudit, MemoryTokenStore, World
from tests.mcp_http_client import HEADERS, INITIALIZE, post, rpc

DEPLOYMENT = "mem.example.com"
DEPLOYED = ServerSettings(allowed_hosts=(DEPLOYMENT,), allowed_origins=(f"https://{DEPLOYMENT}",))
SLOW_TOOL_S = 5.0
# A request that must succeed gets a limit well above its run time, so it does not fail on a loaded machine.
TIME_LIMIT_S = 1.0
# Runs past TIME_LIMIT_S, then records that it finished.
OVERRUN_S = TIME_LIMIT_S + 0.5


def boundary_mcp(finished: set[str] | None = None) -> DureMCPServer:
    """finished: the names of the overrunning tools that ran to their end."""
    done = set[str]() if finished is None else finished
    tools = ("whoami", "echo", "slow", "sync_overrun", "async_overrun")
    mcp = DureMCPServer(MemoryAudit(), {**TOOL_RULES, **dict.fromkeys(tools, READ)})

    @mcp.tool()
    def whoami(ctx: Context) -> dict[str, str]:
        return {"principal": tool_caller(ctx).principal_id}

    @mcp.tool()
    def echo(text: str, ctx: Context) -> dict[str, int]:
        return {"length": len(text)}

    @mcp.tool()
    async def slow(ctx: Context) -> dict[str, str]:
        await anyio.sleep(SLOW_TOOL_S)
        return {"done": "yes"}

    @mcp.tool()
    def sync_overrun(ctx: Context) -> dict[str, str]:
        time.sleep(OVERRUN_S)
        done.add("sync_overrun")
        return {}

    @mcp.tool()
    async def async_overrun(ctx: Context) -> dict[str, str]:
        await anyio.sleep(OVERRUN_S)
        done.add("async_overrun")
        return {}

    return mcp


def serve(world: World, settings: ServerSettings, finished: set[str] | None = None) -> TestClient:
    # The proxy forwards the deployment name as the Host header; TestClient sends the host of base_url.
    app = create_app(world.verifier, boundary_mcp(finished), settings)
    return TestClient(app, base_url=f"https://{DEPLOYMENT}")


@pytest.fixture
def deployed(world: World) -> Iterator[TestClient]:
    with serve(world, DEPLOYED) as client:
        yield client


def test_the_deployment_host_is_served(deployed: TestClient, world: World) -> None:
    assert post(deployed, INITIALIZE, world.issue()).status_code == 200


def test_without_allowed_hosts_the_deployment_host_gets_421(world: World) -> None:
    """Why the setting exists: on the loopback bind the SDK accepts only loopback Host headers."""
    with serve(world, ServerSettings()) as client:
        assert post(client, INITIALIZE, world.issue()).status_code == 421


def test_another_host_gets_421(deployed: TestClient, world: World) -> None:
    assert post(deployed, INITIALIZE, world.issue(), Host="evil.example").status_code == 421


def test_a_loopback_host_gets_421_once_deployment_hosts_are_set(deployed: TestClient, world: World) -> None:
    assert post(deployed, INITIALIZE, world.issue(), Host="127.0.0.1:8000").status_code == 421


def test_get_on_the_mcp_route_is_405_and_opens_no_event_stream(time_limited: TestClient, world: World) -> None:
    """Without the refusal, the stream stays open until the time limit cuts it."""
    headers = {"Accept": "text/event-stream", "Authorization": f"Bearer {world.issue()}"}
    response = time_limited.get(MCP_PATH, headers=headers)
    assert (response.status_code, response.headers["allow"]) == (405, "POST")
    assert "text/event-stream" not in response.headers.get("content-type", "")


def test_the_deployment_origin_is_served(deployed: TestClient, world: World) -> None:
    assert post(deployed, INITIALIZE, world.issue(), Origin=f"https://{DEPLOYMENT}").status_code == 200


@pytest.mark.parametrize("origin", ["https://evil.example", f"http://{DEPLOYMENT}"])
def test_another_origin_gets_403(deployed: TestClient, world: World, origin: str) -> None:
    assert post(deployed, INITIALIZE, world.issue(), Origin=origin).status_code == 403


BODY_LIMIT = 2048


def echo_body(size: int) -> bytes:
    """A tools/call body of exactly size bytes."""
    empty = json.dumps(rpc("tools/call", {"name": "echo", "arguments": {"text": ""}}, 3)).encode()
    body = json.dumps(rpc("tools/call", {"name": "echo", "arguments": {"text": "x" * (size - len(empty))}}, 3)).encode()
    assert len(body) == size
    return body


@pytest.mark.parametrize(("size", "status"), [(BODY_LIMIT, 200), (BODY_LIMIT + 1, 413)], ids=["at-limit", "over-limit"])
def test_the_body_limit_reaches_the_mcp_route(world: World, size: int, status: int) -> None:
    settings = ServerSettings(allowed_hosts=(DEPLOYMENT,), max_request_body_bytes=BODY_LIMIT)
    headers = dict(HEADERS, Authorization=f"Bearer {world.issue()}")
    with serve(world, settings) as client:
        assert client.post(MCP_PATH, content=echo_body(size), headers=headers).status_code == status


@pytest.fixture
def time_limited(world: World) -> Iterator[TestClient]:
    with serve(world, ServerSettings(allowed_hosts=(DEPLOYMENT,), request_time_limit_s=TIME_LIMIT_S)) as client:
        yield client


def test_a_request_over_the_time_limit_gets_504(time_limited: TestClient, world: World) -> None:
    started = time.monotonic()
    response = post(time_limited, rpc("tools/call", {"name": "slow", "arguments": {}}, 3), world.issue())
    assert (response.status_code, response.json()) == (504, {"error": "timeout"})
    assert time.monotonic() - started < SLOW_TOOL_S / 2


def test_a_request_under_the_time_limit_is_served(time_limited: TestClient, world: World) -> None:
    response = post(time_limited, rpc("tools/call", {"name": "whoami", "arguments": {}}, 3), world.issue())
    assert response.json()["result"]["structuredContent"] == {"principal": "alice"}


def test_the_time_limit_is_logged_with_the_path(
    time_limited: TestClient, world: World, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING, logger="dure_mem.http")
    _ = post(time_limited, rpc("tools/call", {"name": "slow", "arguments": {}}, 3), world.issue())
    assert [r.getMessage() for r in caplog.records if r.name == "dure_mem.http"] == [
        "request time limit reached: limit_s=1.0 path='/mcp'"
    ]


def call_overrunning(world: World, tool: str) -> tuple[int, set[str]]:
    """Call tool under TIME_LIMIT_S and return the status and, once the tool's own run time has passed, which
    overrunning tools finished."""
    finished: set[str] = set()
    with serve(world, ServerSettings(allowed_hosts=(DEPLOYMENT,), request_time_limit_s=TIME_LIMIT_S), finished) as c:
        status = post(c, rpc("tools/call", {"name": tool, "arguments": {}}, 3), world.issue()).status_code
        time.sleep(OVERRUN_S + 0.5)
    return status, finished


def test_a_sync_tool_keeps_running_after_the_504_and_its_effect_happens(world: World) -> None:
    """The limit ends the wait, not the work: a sync tool runs in a worker thread of the MCP session, outside the
    request's cancel scope, so a write it makes can still commit after the caller got 504."""
    assert call_overrunning(world, "sync_overrun") == (504, {"sync_overrun"})


def test_an_async_tool_is_cancelled_at_the_limit(world: World) -> None:
    assert call_overrunning(world, "async_overrun") == (504, set())


class SlowTokenStore:
    """Takes LOOKUP_S for every lookup, like a token store waiting on the database."""

    def __init__(self, inner: MemoryTokenStore) -> None:
        self.inner: MemoryTokenStore = inner

    def find_token(self, token_hash: bytes) -> TokenMatch | None:
        time.sleep(LOOKUP_S)
        return self.inner.find_token(token_hash)


BEARER_LIMIT_S = 0.3
LOOKUP_S = BEARER_LIMIT_S + 0.5


def test_the_time_limit_wraps_the_bearer_check(world: World) -> None:
    """A slow token lookup counts against the limit. The lookup runs in a worker thread, so the 504 comes when it
    returns; with the limit inside the bearer check the same request would be served."""
    world.verifier.store = SlowTokenStore(world.store)
    settings = ServerSettings(allowed_hosts=(DEPLOYMENT,), request_time_limit_s=BEARER_LIMIT_S)
    with serve(world, settings) as client:
        assert post(client, INITIALIZE, world.issue()).status_code == 504


def test_a_response_already_started_is_not_answered_twice() -> None:
    """Once the status line is out, a 504 cannot follow; the response ends unfinished instead."""

    async def started_then_stalls(scope: Scope, receive: Receive, send: Send) -> None:
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await anyio.sleep(SLOW_TOOL_S)

    sent: list[Message] = []

    async def collect(message: Message) -> None:
        sent.append(message)

    async def receive() -> Message:
        return {"type": "http.request", "body": b"", "more_body": False}

    async def run() -> None:
        middleware = RequestTimeLimitMiddleware(started_then_stalls, limit_s=TIME_LIMIT_S)
        await middleware({"type": "http", "path": "/mcp", "headers": []}, receive, collect)

    anyio.run(run)
    assert sent == [{"type": "http.response.start", "status": 200, "headers": []}]


def test_no_log_record_holds_token_text(world: World, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    valid = world.issue()
    revoked = world.issue()
    world.store.revoke(world.token_id_of(revoked), NOW)
    forged = "dure_forged0123456789abcdefghijklmnopqrstuvwxyz"
    settings = ServerSettings(
        allowed_hosts=(DEPLOYMENT,), max_request_body_bytes=BODY_LIMIT, request_time_limit_s=TIME_LIMIT_S
    )
    with serve(world, settings) as client:
        _ = post(client, INITIALIZE, valid)
        _ = post(client, rpc("tools/call", {"name": "whoami", "arguments": {}}, 3), valid)
        _ = post(client, INITIALIZE, forged)
        _ = post(client, INITIALIZE, revoked)
        _ = post(client, INITIALIZE, valid, Host="evil.example")
        _ = post(client, INITIALIZE, valid, Origin="https://evil.example")
        _ = client.post(MCP_PATH, content=echo_body(BODY_LIMIT + 1), headers=dict(HEADERS, Authorization=f"Bearer {valid}"))
        _ = post(client, rpc("tools/call", {"name": "slow", "arguments": {}}, 3), valid)
    logged = "\n".join(f"{r.name} {r.getMessage()} {r.exc_text or ''}" for r in caplog.records)
    # The requests reached the log paths that see a token or a header: auth, the Host and Origin check, the limit.
    assert "auth rejected: TOKEN_INVALID" in logged
    assert "auth rejected: TOKEN_REVOKED" in logged
    assert "Invalid Host header" in logged
    assert "Invalid Origin header" in logged
    assert "request time limit reached" in logged
    for token in (valid, revoked, forged):
        assert token not in logged
