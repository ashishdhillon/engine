"""The async bench path's own rules (scripts/bench_concurrency/async_path): slots that hold no thread, the send's
retry and classification rules, the ledger row of a call cancelled while its request is out, and the loop hooks
that prove the path takes no worker thread. No server or database."""

import json
import subprocess
import sys
import textwrap
from collections.abc import Callable, Coroutine
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

import anyio
import httpx2
import pytest

from dure_mem.config import LlmSettings
from dure_mem.domain.models import ScopeRef
from dure_mem.errors import LlmUnavailableError
from dure_mem.infra.upstage.llm_client import hmac_sha256
from dure_mem.infra.upstage.transport import Answered, NeverSent, SentAndLost
from dure_mem.ports.ledger import LedgerRow
from scripts.bench_concurrency.async_path.llm import AsyncCallSlots, AsyncSolarLlm, Flight, Post, send_async
from scripts.bench_concurrency.probes import PoolStats, Probes
from scripts.bench_concurrency.stub_llm import completion

pytestmark = pytest.mark.anyio

URL = "http://stub.test/v1/chat/completions"
NO_POOL = cast(PoolStats, cast(object, None))  # nothing here reads the pool


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def probes(tmp_path: Path) -> Probes:
    return Probes(out_dir=tmp_path, db_url="", pool=NO_POOL)


def _client(handler: Callable[[httpx2.Request], Coroutine[None, None, httpx2.Response]]) -> httpx2.AsyncClient:
    return httpx2.AsyncClient(transport=httpx2.MockTransport(handler))


def _now() -> datetime:
    return datetime.now(UTC)


def _answer() -> httpx2.Response:
    return httpx2.Response(200, json=completion(1, 100))


async def test_slots_queue_callers_on_the_loop_and_record_how_long_each_waited(probes: Probes) -> None:
    slots = AsyncCallSlots(per_org=1, per_key=1, probes=probes)
    release = anyio.Event()

    async def call(request_id: str) -> None:
        async with slots.hold("o", request_id):
            await release.wait()

    async with anyio.create_task_group() as group:
        group.start_soon(call, "c1-0")
        await anyio.sleep(0.01)
        group.start_soon(call, "c2-0")
        await anyio.sleep(0.01)
        assert (probes.slots_holding.value, probes.slots_waiting.value) == (1, 1)
        release.set()
    waits = [(rid, value) for rid, event, _, value in probes.events.drain() if event == "slot_wait"]
    assert [rid for rid, _ in waits] == ["c1-0", "c2-0"]
    assert (waits[1][1] or 0) > 0.005


async def test_a_call_cancelled_while_it_waits_for_a_slot_still_records_the_wait(probes: Probes) -> None:
    slots = AsyncCallSlots(per_org=1, per_key=1, probes=probes)
    async with slots.hold("o", "c1-0"):
        with anyio.move_on_after(0.02):
            async with slots.hold("o", "c2-0"):
                pytest.fail("got a slot that was held")
    assert probes.slots_waiting.value == 0
    assert ("c2-0", "slot_wait") in [(rid, event) for rid, event, _, _ in probes.events.drain()]


async def test_send_retries_after_a_429_then_reads_the_answer(probes: Probes) -> None:
    statuses = iter([429, 200])

    async def handler(request: httpx2.Request) -> httpx2.Response:
        return _answer() if next(statuses) == 200 else httpx2.Response(429)

    post = Post(_client(handler), URL, {}, b"{}", 5.0)
    outcome = await send_async(post, clock=_now, probes=probes, request_id="c1-0", flight=Flight())
    assert isinstance(outcome, Answered)
    names = [event for _, event, _, _ in probes.events.drain()]
    assert names == ["stub_attempt", "retry_wait", "stub_attempt"]


@pytest.mark.parametrize(
    ("error", "expected"),
    [(httpx2.ConnectError("refused"), NeverSent), (httpx2.ReadTimeout("no answer"), SentAndLost)],
)
async def test_send_classifies_a_failure_as_the_sync_transport_does(
    probes: Probes, error: Exception, expected: type
) -> None:
    async def handler(request: httpx2.Request) -> httpx2.Response:
        raise error

    flight = Flight()
    outcome = await send_async(
        Post(_client(handler), URL, {}, b"{}", 5.0), clock=_now, probes=probes, request_id="c1-0", flight=flight
    )
    assert isinstance(outcome, expected)
    assert flight.out is False


def _llm(handler: Callable[[httpx2.Request], Coroutine[None, None, httpx2.Response]], probes: Probes) -> AsyncSolarLlm:
    settings = LlmSettings(api_key="k", budget_usd=1.0, max_concurrent_per_org=1, max_concurrent_per_key=1)
    return AsyncSolarLlm(settings, prompt_hmac=hmac_sha256(b"k"), client=_client(handler), probes=probes)


async def test_an_answered_call_writes_its_ledger_row_after_its_slot_is_released(probes: Probes) -> None:
    async def handler(request: httpx2.Request) -> httpx2.Response:
        return _answer()

    rows: list[LedgerRow] = []
    llm = _llm(handler, probes)

    async def ledger(row: LedgerRow) -> None:
        assert probes.slots_holding.value == 0
        rows.append(row)

    claims, _, _ = await llm.extract_claims_async(
        "bench request c1-0", scope=ScopeRef("o", "personal", "p"), request_id="c1-0", ledger=ledger
    )
    assert claims == []
    assert len(rows) == 1
    assert rows[0].usd_is_estimate is False  # charged from the reported usage


async def test_a_call_cancelled_while_its_request_is_out_is_charged_and_keeps_its_ledger_row(probes: Probes) -> None:
    async def handler(request: httpx2.Request) -> httpx2.Response:
        await anyio.sleep_forever()
        raise AssertionError("unreachable")

    rows: list[LedgerRow] = []
    llm = _llm(handler, probes)

    async def ledger(row: LedgerRow) -> None:
        await anyio.sleep(0.01)  # an await inside the shielded write still completes
        rows.append(row)

    with anyio.move_on_after(0.05) as scope:
        _ = await llm.extract_claims_async(
            "bench request c1-0", scope=ScopeRef("o", "personal", "p"), request_id="c1-0", ledger=ledger
        )
    assert scope.cancelled_caught
    assert len(rows) == 1
    assert rows[0].usd_is_estimate is True  # the reservation, as for a lost send
    assert llm.spent_usd > 0
    assert probes.slots_holding.value == 0


async def test_a_call_cancelled_while_it_waits_for_a_slot_writes_no_ledger_row(probes: Probes) -> None:
    async def handler(request: httpx2.Request) -> httpx2.Response:
        return _answer()

    rows: list[LedgerRow] = []
    llm = _llm(handler, probes)

    async def ledger(row: LedgerRow) -> None:
        rows.append(row)

    async with llm._async_slots.hold("o", "holder"):  # pyright: ignore[reportPrivateUsage]
        with anyio.move_on_after(0.02):
            _ = await llm.extract_claims_async(
                "bench request c1-0", scope=ScopeRef("o", "personal", "p"), request_id="c1-0", ledger=ledger
            )
    assert rows == []
    assert llm.spent_usd == 0


async def test_a_failing_ledger_sink_does_not_replace_the_answer(probes: Probes) -> None:
    async def handler(request: httpx2.Request) -> httpx2.Response:
        return _answer()

    async def ledger(row: LedgerRow) -> None:
        raise RuntimeError("database down")

    claims, _, _ = await _llm(handler, probes).extract_claims_async(
        "bench request c1-0", scope=ScopeRef("o", "personal", "p"), request_id="c1-0", ledger=ledger
    )
    assert claims == []


async def test_an_error_status_is_an_llm_failure_and_not_billed(probes: Probes) -> None:
    async def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(301, headers={"Location": "https://elsewhere.test/"})

    rows: list[LedgerRow] = []

    async def ledger(row: LedgerRow) -> None:
        rows.append(row)

    with pytest.raises(LlmUnavailableError, match="HTTP 301"):
        _ = await _llm(handler, probes).extract_claims_async(
            "bench request c1-0", scope=ScopeRef("o", "personal", "p"), request_id="c1-0", ledger=ledger
        )
    assert rows == []


def test_loop_hooks_count_thread_hand_offs_and_slow_callbacks() -> None:
    script = textwrap.dedent(
        """
        import asyncio, json, time
        import anyio.to_thread
        from scripts.bench_concurrency.loop_hooks import LoopHooks

        hooks = LoopHooks()
        hooks.install()

        slow = []

        async def main():
            await anyio.to_thread.run_sync(lambda: None)
            await asyncio.get_running_loop().run_in_executor(None, lambda: None)
            await asyncio.sleep(0)
            before = hooks.slow_callbacks  # a busy machine may make other callbacks slow; count only this one
            time.sleep(0.06)  # blocks the loop for the rest of this callback
            await asyncio.sleep(0)
            slow.append(hooks.slow_callbacks - before)

        asyncio.run(main())
        print(json.dumps([hooks.to_thread_calls, hooks.executor_calls, slow[0]]))
        """
    )
    repo = Path(__file__).resolve().parents[1]
    done = subprocess.run([sys.executable, "-c", script], cwd=repo, capture_output=True, text=True, check=True)
    to_thread, executor, slow = json.loads(done.stdout.strip().splitlines()[-1])
    assert to_thread == 1
    assert executor >= 1  # anyio may use the loop's executor too; the direct call is one of them
    assert slow == 1
