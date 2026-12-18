"""Requests to the MCP route as a client sends them, shared by the MCP HTTP tests."""

from __future__ import annotations

from fastapi.testclient import TestClient
from httpx2 import Response

from dure_mem.adapters.mcp.server import MCP_PATH

HEADERS = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}


def rpc(method: str, params: dict[str, object], id_: int = 1) -> dict[str, object]:
    return {"jsonrpc": "2.0", "id": id_, "method": method, "params": params}


INITIALIZE = rpc(
    "initialize",
    {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "admin-impersonator", "version": "1"}},
)


def post(client: TestClient, body: dict[str, object], token: str | None, **extra: str) -> Response:
    headers = dict(HEADERS, **extra)
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    return client.post(MCP_PATH, json=body, headers=headers)
