"""Instrumentation that lives in the bench server process only.

- Gauges count what is waiting or running now (slot waiters, running tools, open HTTP requests).
- The event log records each bench request's phases by request id, with wall-clock times so they can be joined
  with the load generator's and the stub's logs.
- A sampler thread writes one row per second: OS threads, RSS and CPU time of the process, pool stats, gauges, the
  anyio thread limiter, event-loop lag, the app role's connections in pg_stat_activity, and the loop hooks' counts
  of worker-thread hand-offs and slow callbacks (loop_hooks.py).
- ProbeApp wraps the whole ASGI app: it sets anyio's thread limit, runs the loop-lag probe for the server's
  lifetime, and logs each request's arrival and response status.

The sampler is a plain thread and the lag probe a task, so neither takes a token from the thread limiter it
measures.
"""

import contextvars
import csv
import os
import resource
import subprocess
import sys
import threading
import time
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import anyio
import anyio.to_thread
import psycopg
from starlette.datastructures import Headers
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from scripts.bench_concurrency.cpu import cpu_times
from scripts.bench_concurrency.loop_hooks import LoopHooks

SAMPLE_INTERVAL_S = 1.0
LAG_INTERVAL_S = 0.05
BENCH_ID_HEADER = "x-bench-id"
EVENT_COLUMNS = ("request_id", "event", "t", "value")
SAMPLE_COLUMNS = (
    "t",
    "os_threads",
    "rss_bytes",
    "max_rss_bytes",
    "py_threads",
    "pool_size",
    "pool_available",
    "pool_waiting",
    "slots_waiting",
    "slots_holding",
    "tools_running",
    "http_open",
    "limiter_borrowed",
    "limiter_waiting",
    "loop_lag_max_ms",
    "pg_active",
    "pg_idle_in_tx",
    "pg_total",
    "cpu_user_s",
    "cpu_sys_s",
    "to_thread_calls",
    "executor_calls",
    "slow_callbacks",
    "slowest_callback_ms",
)

# The bench request id of the HTTP request being served, for code that runs in its worker threads.
REQUEST_ID: contextvars.ContextVar[str] = contextvars.ContextVar("bench_request_id", default="")


class Gauge:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._value = 0

    @property
    def value(self) -> int:
        return self._value

    @contextmanager
    def counted(self) -> Generator[None]:
        with self._lock:
            self._value += 1
        try:
            yield
        finally:
            with self._lock:
                self._value -= 1


class EventLog:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._events: list[tuple[str, str, float, float | None]] = []

    def mark(self, request_id: str, event: str, value: float | None = None) -> None:
        """value: a duration in seconds for the events that carry one (slot_wait, stub_attempt, retry_wait)."""
        if not request_id:
            return
        moment = time.time()
        with self._lock:
            self._events.append((request_id, event, moment, value))

    def drain(self) -> list[tuple[str, str, float, float | None]]:
        with self._lock:
            events, self._events = self._events, []
        return events


@dataclass
class LoopStats:
    """Written by the lag probe task on the event loop, read by the sampler thread."""

    lags_ms: list[float] = field(default_factory=list)
    limiter_borrowed: float = 0
    limiter_waiting: int = 0


def max_rss_bytes() -> int:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024  # Linux reports KiB


def os_threads_and_rss(pid: int) -> tuple[int, int]:
    """The process's OS thread count and resident set size in bytes."""
    status = Path(f"/proc/{pid}/status")
    if status.exists():
        fields = dict(line.split(":", 1) for line in status.read_text().splitlines() if ":" in line)
        return int(fields["Threads"]), int(fields["VmRSS"].split()[0]) * 1024
    threads = subprocess.run(["ps", "-M", "-p", str(pid)], capture_output=True, text=True, check=True).stdout
    rss = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True, check=True).stdout
    return len(threads.splitlines()) - 1, int(rss.strip()) * 1024


_PG_ACTIVITY = """SELECT count(*) FILTER (WHERE state = 'active'),
                         count(*) FILTER (WHERE state LIKE 'idle in transaction%%'),
                         count(*)
                    FROM pg_stat_activity
                   WHERE usename = current_user AND datname = current_database() AND pid <> pg_backend_pid()"""


class PoolStats(Protocol):
    """psycopg_pool's sync and async pools both report their stats this way."""

    def get_stats(self) -> dict[str, int]: ...


@dataclass
class Probes:
    out_dir: Path
    db_url: str
    pool: PoolStats
    hooks: LoopHooks = field(default_factory=LoopHooks)
    slots_waiting: Gauge = field(default_factory=Gauge)
    slots_holding: Gauge = field(default_factory=Gauge)
    tools_running: Gauge = field(default_factory=Gauge)
    http_open: Gauge = field(default_factory=Gauge)
    events: EventLog = field(default_factory=EventLog)
    loop: LoopStats = field(default_factory=LoopStats)
    _stop: threading.Event = field(default_factory=threading.Event)

    def start_sampler(self) -> threading.Thread:
        thread = threading.Thread(target=self._sample_forever, name="bench-sampler", daemon=True)
        thread.start()
        return thread

    def stop_sampler(self, thread: threading.Thread) -> None:
        self._stop.set()
        thread.join(timeout=5)

    def _sample_forever(self) -> None:
        with (
            (self.out_dir / "samples.csv").open("w", newline="", encoding="utf-8") as samples_file,
            (self.out_dir / "events.csv").open("w", newline="", encoding="utf-8") as events_file,
            (self.out_dir / "loop_lag.csv").open("w", newline="", encoding="utf-8") as lag_file,
            psycopg.connect(self.db_url, autocommit=True) as conn,
        ):
            samples, events, lags = csv.writer(samples_file), csv.writer(events_file), csv.writer(lag_file)
            samples.writerow(SAMPLE_COLUMNS)
            events.writerow(EVENT_COLUMNS)
            lags.writerow(("t", "lag_ms"))
            while not self._stop.wait(SAMPLE_INTERVAL_S):
                now = time.time()
                lag_ms, self.loop.lags_ms = self.loop.lags_ms, []
                samples.writerow(self._sample(now, lag_ms, conn))
                events.writerows(self.events.drain())
                lags.writerows((now, f"{lag:.3f}") for lag in lag_ms)
                for file in (samples_file, events_file, lag_file):
                    file.flush()
            events.writerows(self.events.drain())

    def _sample(self, now: float, lag_ms: list[float], conn: psycopg.Connection) -> tuple[object, ...]:
        os_threads, rss = os_threads_and_rss(os.getpid())
        stats = self.pool.get_stats()
        row = conn.execute(_PG_ACTIVITY).fetchone()
        pg_active, pg_idle_in_tx, pg_total = row if row is not None else (0, 0, 0)
        return (
            f"{now:.3f}",
            os_threads,
            rss,
            max_rss_bytes(),
            threading.active_count(),
            stats.get("pool_size", 0),
            stats.get("pool_available", 0),
            stats.get("requests_waiting", 0),
            self.slots_waiting.value,
            self.slots_holding.value,
            self.tools_running.value,
            self.http_open.value,
            self.loop.limiter_borrowed,
            self.loop.limiter_waiting,
            f"{max(lag_ms, default=0.0):.3f}",
            pg_active,
            pg_idle_in_tx,
            pg_total,
            *(f"{seconds:.4f}" for seconds in cpu_times()),
            self.hooks.to_thread_calls,
            self.hooks.executor_calls,
            self.hooks.slow_callbacks,
            f"{self.hooks.slowest_callback_s * 1000:.1f}",
        )

    async def probe_loop(self) -> None:
        """Measures how late a short sleep wakes up, and reads the thread limiter, every LAG_INTERVAL_S."""
        limiter = anyio.to_thread.current_default_thread_limiter()
        while True:
            started = time.perf_counter()
            await anyio.sleep(LAG_INTERVAL_S)
            self.loop.lags_ms.append(max(0.0, (time.perf_counter() - started - LAG_INTERVAL_S) * 1000))
            self.loop.limiter_borrowed = limiter.borrowed_tokens
            self.loop.limiter_waiting = limiter.statistics().tasks_waiting


class ProbeApp:
    """The outermost ASGI layer of the bench server."""

    def __init__(self, app: ASGIApp, probes: Probes, thread_limit: int, hooks: LoopHooks) -> None:
        """hooks: installed already; the sampler reports its counters."""
        self.app = app
        self.probes = probes
        self.thread_limit = thread_limit
        probes.hooks = hooks

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "lifespan":
            await self._lifespan(scope, receive, send)
            return
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        request_id = Headers(scope=scope).get(BENCH_ID_HEADER, "")
        token = REQUEST_ID.set(request_id)
        self.probes.events.mark(request_id, "arrival")
        send_marked = self._marking_send(send, request_id)
        try:
            with self.probes.http_open.counted():
                await self.app(scope, receive, send_marked)
        finally:
            self.probes.events.mark(request_id, "response_end")
            REQUEST_ID.reset(token)

    def _marking_send(self, send: Send, request_id: str) -> Send:
        async def marking_send(message: Message) -> None:
            if message["type"] == "http.response.start":
                self.probes.events.mark(request_id, f"status_{message['status']}")
            await send(message)

        return marking_send

    async def _lifespan(self, scope: Scope, receive: Receive, send: Send) -> None:
        anyio.to_thread.current_default_thread_limiter().total_tokens = self.thread_limit
        sampler = self.probes.start_sampler()
        try:
            async with anyio.create_task_group() as group:
                group.start_soon(self.probes.probe_loop)
                await self.app(scope, receive, send)
                group.cancel_scope.cancel()
        finally:
            self.probes.stop_sampler(sampler)
