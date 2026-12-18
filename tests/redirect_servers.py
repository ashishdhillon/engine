"""Two local HTTP servers for redirect tests: an API that answers every POST with a redirect to the other one."""

from __future__ import annotations

import http.server
import threading
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import override


@dataclass
class RedirectServers:
    api_port: int
    seen_elsewhere: list[str | None]  # the Authorization header of each request the other server got


@contextmanager
def serving_redirects(code: int) -> Generator[RedirectServers]:
    seen: list[str | None] = []

    class Elsewhere(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            seen.append(self.headers.get("Authorization"))
            self.send_response(200)
            self.end_headers()

        do_POST = do_GET

        @override
        def log_message(self, format: str, *args: object) -> None:
            pass

    other = http.server.HTTPServer(("127.0.0.1", 0), Elsewhere)

    class Api(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            # Read the whole body before answering. Answering first can reset the connection while the client still
            # writes, and the call then fails for that reason, whether or not the redirect would have been followed.
            _ = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            self.send_response(code)
            self.send_header("Location", f"http://127.0.0.1:{other.server_port}{self.path}")
            self.end_headers()

        @override
        def log_message(self, format: str, *args: object) -> None:
            pass

    api = http.server.HTTPServer(("127.0.0.1", 0), Api)
    for server in (other, api):
        threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield RedirectServers(api.server_port, seen)
    finally:
        for server in (other, api):
            server.shutdown()
            server.server_close()
