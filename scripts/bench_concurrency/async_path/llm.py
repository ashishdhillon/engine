"""The Solar call awaited: async CallSlots, an httpx transport with the same retry and classification rules as
transport.send, and AsyncSolarLlm, which reuses SolarLlm's request building, billing and budget unchanged.

Order, as SolarLlm._call: the request (price band and reservation estimate) is built first, then the org slot and a
key slot are taken, then the reservation, the send, the settlement, and the ledger row once the slots are released.

Cancellation (the request's time limit cancels the tool): a call cancelled while a request is out may already be
billed by the provider, so it is charged its reservation, as a lost send is, and its ledger row is written under a
shielded scope. A call cancelled while it waits for a slot or between 429 retries sent nothing billable and writes
no row.
"""

import logging
import time
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, replace
from datetime import datetime
from http import HTTPStatus

import anyio
import httpx2

from dure_mem.config import LlmSettings
from dure_mem.domain.models import ScopeRef
from dure_mem.errors import LlmUnavailableError
from dure_mem.infra.upstage.answers import content_object, extract_result
from dure_mem.infra.upstage.llm_client import (
    PINNED_MODEL_ID,
    SolarLlm,
    _PendingRow,  # pyright: ignore[reportPrivateUsage]
)
from dure_mem.infra.upstage.prompts import EXTRACT_PROMPT, Prompt, as_data
from dure_mem.infra.upstage.transport import (
    MAX_RETRIES,
    ErrorStatus,
    NeverSent,
    Outcome,
    RateLimited,
    SentAndLost,
    _read_200,  # pyright: ignore[reportPrivateUsage]
    backoff_seconds,
)
from dure_mem.ports.ledger import LedgerRow
from dure_mem.ports.llm import ExtractedClaimDraft, LlmCallMeta
from scripts.bench_concurrency.probes import Probes

log = logging.getLogger(__name__)

# Failures while connecting or writing the request: it never arrived whole, as urllib's URLError is classified.
# Any other transport failure happened while waiting for or reading the answer: it may have been billed.
_NEVER_SENT = (httpx2.ConnectError, httpx2.ConnectTimeout, httpx2.WriteError, httpx2.WriteTimeout, httpx2.PoolTimeout)

type AsyncLedgerSink = Callable[[LedgerRow], Awaitable[None]]


class AsyncCallSlots:
    """CallSlots on anyio semaphores: the org's slot, then a key slot, with the same limits. A waiting call holds
    no thread. Everything runs on one event loop, so the org table needs no lock."""

    def __init__(self, *, per_org: int, per_key: int, probes: Probes) -> None:
        self._per_org = per_org
        self._org_slots: dict[str, anyio.Semaphore] = {}
        self._key_slot = anyio.Semaphore(per_key)
        self._probes = probes

    @asynccontextmanager
    async def hold(self, org_id: str, request_id: str) -> AsyncGenerator[None]:
        org_slot = self._org_slots.setdefault(org_id, anyio.Semaphore(self._per_org))
        async with AsyncExitStack() as slots:
            waited_from = time.perf_counter()
            try:
                with self._probes.slots_waiting.counted():
                    _ = await slots.enter_async_context(org_slot)
                    _ = await slots.enter_async_context(self._key_slot)
            finally:
                # Also when the call is cancelled while it waits: that time was spent waiting for a slot.
                self._probes.events.mark(request_id, "slot_wait", time.perf_counter() - waited_from)
            self._probes.events.mark(request_id, "slot_acquired")
            try:
                with self._probes.slots_holding.counted():
                    yield
            finally:
                self._probes.events.mark(request_id, "slot_released")


@dataclass
class Flight:
    """Whether a request is out right now, so a cancellation can tell a possibly billed call from one that sent
    nothing. A cancellation while connecting counts as out: the rule leans toward charging."""

    out: bool = False


@dataclass(frozen=True)
class Post:
    client: httpx2.AsyncClient
    url: str
    headers: Mapping[str, str]
    body: bytes
    timeout: float


async def send_async(
    post: Post, *, clock: Callable[[], datetime], probes: Probes, request_id: str, flight: Flight
) -> Outcome:
    """transport.send awaited: up to MAX_RETRIES retries after a 429, waiting backoff_seconds each time."""
    attempt = 0
    while True:
        sent = time.perf_counter()
        flight.out = True  # stays set if the call is cancelled during the send
        try:
            resp = await post.client.post(post.url, content=post.body, headers=dict(post.headers), timeout=post.timeout)
        except _NEVER_SENT as e:
            flight.out = False
            return NeverSent(e)
        except httpx2.TransportError as e:
            flight.out = False
            return SentAndLost(e)
        finally:
            probes.events.mark(request_id, "stub_attempt", time.perf_counter() - sent)
        flight.out = False
        if resp.status_code != HTTPStatus.TOO_MANY_REQUESTS or attempt == MAX_RETRIES:
            break
        wait = backoff_seconds(dict(resp.headers.items()), attempt, clock())
        probes.events.mark(request_id, "retry_wait", wait)
        await anyio.sleep(wait)
        attempt += 1
    match resp.status_code:
        case HTTPStatus.OK:
            return _read_200(resp.content)
        case HTTPStatus.TOO_MANY_REQUESTS:
            return RateLimited()
        case status:
            return ErrorStatus(status, resp.content)


def _unused_sync_ledger(row: LedgerRow) -> None:
    raise RuntimeError("the async path writes its ledger rows through AsyncSolarLlm")


def _unused_sync_transport(*_args: object) -> object:
    raise RuntimeError("the async path sends through httpx")


class AsyncSolarLlm(SolarLlm):
    """SolarLlm's request, billing, budget and model-id checks, with the slots, the send and the ledger write
    awaited. One httpx client per process, so connections to the provider are reused."""

    def __init__(
        self,
        settings: LlmSettings,
        *,
        prompt_hmac: Callable[[bytes], bytes],
        client: httpx2.AsyncClient,
        probes: Probes,
    ) -> None:
        super().__init__(
            settings,
            prompt_hmac=prompt_hmac,
            ledger=_unused_sync_ledger,
            transport=_unused_sync_transport,  # pyright: ignore[reportArgumentType]
        )
        self._client = client
        self._probes = probes
        self._async_slots = AsyncCallSlots(
            per_org=settings.max_concurrent_per_org, per_key=settings.max_concurrent_per_key, probes=probes
        )

    async def extract_claims_async(
        self, raw_text: str, *, scope: ScopeRef, request_id: str, ledger: AsyncLedgerSink
    ) -> tuple[list[ExtractedClaimDraft], list[str], LlmCallMeta]:
        data, meta = await self._call_async(EXTRACT_PROMPT, as_data({"text": raw_text}), scope, request_id, ledger)
        claims, unclaimed = extract_result(data)
        return claims, unclaimed, meta

    async def _call_async(
        self, prompt: Prompt, user: str, scope: ScopeRef, request_id: str, ledger: AsyncLedgerSink
    ) -> tuple[Mapping[str, object], LlmCallMeta]:
        request = self._request(prompt, user, scope, None)
        pending = _PendingRow()
        flight = Flight()
        headers = {"Authorization": f"Bearer {self._settings.api_key}", "Content-Type": "application/json"}
        post = Post(self._client, self._url, headers, request.body, self._settings.timeout)
        try:
            async with self._async_slots.hold(scope.org_id, request_id):
                with self._budget.reserve(request.reservation_usd) as held:
                    try:
                        outcome = await send_async(
                            post, clock=self._clock, probes=self._probes, request_id=request_id, flight=flight
                        )
                    except anyio.get_cancelled_exc_class():
                        if flight.out:
                            pending.row, _ = self._record(request, held, request.reservation, PINNED_MODEL_ID)
                        raise
                    answer, meta = self._bill(request, held, pending, outcome)
        finally:
            if pending.row is not None:
                with anyio.CancelScope(shield=True):
                    await self._write_ledger_async(ledger, pending.row)
        if answer.finish_reason == "length":
            raise LlmUnavailableError("invalid_response", f"output truncated at max_tokens={self._settings.max_tokens}")
        return content_object(answer.content), meta

    async def _write_ledger_async(self, ledger: AsyncLedgerSink, row: LedgerRow) -> None:
        """As SolarLlm._write_ledger: a failing sink is logged by class name and does not replace the answer."""
        try:
            await ledger(row)
        except Exception as e:  # noqa: BLE001 - any sink failure; only its class name is logged
            log.error("LLM ledger write failed: %s (%s)", replace(row, prompt_hmac=b""), type(e).__name__)
