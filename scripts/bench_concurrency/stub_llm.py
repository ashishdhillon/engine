"""A fake Solar chat completions server, run as its own process so the engine's calls cross a real socket.

Each request waits a latency drawn from the profile and answers a Solar-shaped chat completion whose content is
an empty extraction. With --rate-429 a share of requests is answered 429 at once, with Retry-After: 1 and the
X-Upstage-RateLimit-Retry-After header the transport reads. A request whose client hangs up before the answer ends
there and is logged as 499. With --tls-cert and --tls-key it serves HTTPS. Every request's start, end, status and
bench request id go to a CSV log.

    uv run python -m scripts.bench_concurrency.stub_llm --port 18469 --profile long --log stub.csv \
        --cpu-log stub_cpu.csv
"""

import argparse
import asyncio
import csv
import json
import random
import re
import time
from collections.abc import AsyncGenerator, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TextIO

import anyio
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from dure_mem.infra.upstage.llm_client import PINNED_MODEL_ID
from scripts.bench_concurrency.cpu import CpuRecorder
from scripts.bench_concurrency.latency import PROFILES, LatencyProfile

# The engine sends the bench request id inside the prompt text; see server.py.
REQUEST_ID = re.compile(rb"bench request ([A-Za-z0-9-]{1,64})")
EMPTY_EXTRACTION = json.dumps({"claims": [], "unclaimed_sentences": []})
LOG_COLUMNS = ("request_id", "start", "end", "status", "drawn_s")
FLUSH_INTERVAL_S = 1.0
HUNG_UP = 499  # logged for a request whose client closed the connection before the answer
OUTPUT_TOKENS = 12


def request_id_of(body: bytes) -> str:
    match = REQUEST_ID.search(body)
    return match.group(1).decode() if match else ""


def completion(number: int, prompt_bytes: int) -> dict[str, object]:
    """A chat completion in the shape Solar answers with."""
    prompt_tokens = prompt_bytes // 4
    return {
        "id": f"chatcmpl-bench-{number}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": PINNED_MODEL_ID,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": EMPTY_EXTRACTION},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": OUTPUT_TOKENS,
            "total_tokens": prompt_tokens + OUTPUT_TOKENS,
        },
    }


class StubLlm:
    def __init__(self, profile: LatencyProfile, rate_429: float, rng: random.Random, log: TextIO) -> None:
        self._profile = profile
        self._rate_429 = rate_429
        self._rng = rng
        self._log = csv.writer(log)
        self._log_file = log
        self._pending: list[tuple[str, float, float, int, float]] = []
        self._count = 0
        self._log.writerow(LOG_COLUMNS)

    async def chat(self, request: Request) -> JSONResponse:
        start = time.time()
        body = await request.body()
        rid = request_id_of(body)
        self._count += 1
        if self._rng.random() < self._rate_429:
            self._pending.append((rid, start, time.time(), 429, 0.0))
            retry_at = f"{time.time() + 1:.3f}"
            headers = {"Retry-After": "1", "X-Upstage-RateLimit-Retry-After-Requests": retry_at}
            return JSONResponse({"error": {"message": "rate limited"}}, status_code=429, headers=headers)
        drawn = self._profile.draw(self._rng)
        if not await _answered_within(request, drawn):
            # The client hung up first, as a cancelled async call does: nothing more is sent or billed.
            self._pending.append((rid, start, time.time(), HUNG_UP, drawn))
            return JSONResponse({}, status_code=HUNG_UP)
        self._pending.append((rid, start, time.time(), 200, drawn))
        return JSONResponse(completion(self._count, len(body)))

    def flush(self) -> None:
        rows, self._pending = self._pending, []
        self._log.writerows(rows)
        self._log_file.flush()

    async def flush_every_second(self) -> None:
        while True:
            await asyncio.sleep(FLUSH_INTERVAL_S)
            self.flush()


async def _answered_within(request: Request, seconds: float) -> bool:
    """Waits the drawn latency; False as soon as the client closes the connection instead."""
    with anyio.move_on_after(seconds):
        while (await request.receive())["type"] != "http.disconnect":
            pass
        return False
    return True


def build_app(stub: StubLlm) -> Starlette:
    @asynccontextmanager
    async def lifespan(_app: Starlette) -> AsyncGenerator[None]:
        flusher = asyncio.create_task(stub.flush_every_second())
        try:
            yield
        finally:
            flusher.cancel()
            stub.flush()

    async def healthz(_request: Request) -> JSONResponse:
        return JSONResponse({"status": "ok"})

    return Starlette(
        routes=[Route("/v1/chat/completions", stub.chat, methods=["POST"]), Route("/healthz", healthz)],
        lifespan=lifespan,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="stub_llm", description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--profile", choices=sorted(PROFILES), required=True)
    parser.add_argument("--rate-429", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--cpu-log", type=Path, required=True, help="this process's CPU time, once a second")
    parser.add_argument("--tls-cert", type=Path, help="serve HTTPS with this certificate (PEM)")
    parser.add_argument("--tls-key", type=Path, help="and this key (PEM)")
    args = parser.parse_args(argv)

    with args.log.open("w", newline="", encoding="utf-8") as log, CpuRecorder(args.cpu_log):
        stub = StubLlm(PROFILES[args.profile], args.rate_429, random.Random(args.seed), log)
        uvicorn.run(
            build_app(stub),
            host="127.0.0.1",
            port=args.port,
            access_log=False,
            log_level="warning",
            ssl_certfile=args.tls_cert,
            ssl_keyfile=args.tls_key,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
