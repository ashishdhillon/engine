"""Proof hooks for the event loop, installed in the bench server process (sync and async alike):

- every anyio.to_thread.run_sync call and every loop.run_in_executor submission is counted, so a run shows how many
  worker-thread hand-offs it made;
- every event-loop callback is timed, and one that runs 50 ms or longer is counted and logged, as asyncio's debug
  mode does with slow_callback_duration, without debug mode's other overhead.

The counters are read by the sampler thread; ints and floats are replaced whole, so a read never sees half a value.
"""

import asyncio
import asyncio.base_events
import asyncio.events
import logging
import time
from collections.abc import Awaitable, Callable
from typing import cast

import anyio.to_thread

log = logging.getLogger("bench.loop")

SLOW_CALLBACK_S = 0.05


class LoopHooks:
    def __init__(self, slow_callback_s: float = SLOW_CALLBACK_S) -> None:
        self.slow_callback_s = slow_callback_s
        self.to_thread_calls = 0
        self.executor_calls = 0
        self.slow_callbacks = 0
        self.slowest_callback_s = 0.0

    def install(self) -> None:
        """Wraps the three entry points for the rest of the process. Call once, before the server starts."""
        self._wrap_to_thread()
        self._wrap_executor()
        self._wrap_handle()

    def _wrap_to_thread(self) -> None:
        original = cast(Callable[..., Awaitable[object]], anyio.to_thread.run_sync)

        async def counted_run_sync(*args: object, **kwargs: object) -> object:
            self.to_thread_calls += 1
            return await original(*args, **kwargs)

        anyio.to_thread.run_sync = counted_run_sync

    def _wrap_executor(self) -> None:
        original = cast(Callable[..., object], asyncio.base_events.BaseEventLoop.run_in_executor)

        def counted_run_in_executor(loop: asyncio.base_events.BaseEventLoop, *args: object) -> object:
            self.executor_calls += 1
            return original(loop, *args)

        asyncio.base_events.BaseEventLoop.run_in_executor = counted_run_in_executor  # pyright: ignore[reportAttributeAccessIssue]

    def _wrap_handle(self) -> None:
        original: Callable[[asyncio.events.Handle], None] = asyncio.events.Handle._run

        def timed_run(handle: asyncio.events.Handle) -> None:
            started = time.perf_counter()
            try:
                original(handle)
            finally:
                took = time.perf_counter() - started
                if took >= self.slow_callback_s:
                    self.slow_callbacks += 1
                    self.slowest_callback_s = max(self.slowest_callback_s, took)
                    log.warning("Executing %s took %.3f seconds", handle, took)

        asyncio.events.Handle._run = timed_run  # pyright: ignore[reportAttributeAccessIssue]
