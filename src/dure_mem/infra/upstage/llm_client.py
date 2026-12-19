"""Solar mini 4.5 behind LlmPort.

SolarLlm runs one call: it builds the request, takes the concurrency slots, reserves the budget at the price band
in force then, sends through transport.send, charges what the outcome may have cost, and writes the call's ledger row
once the slots are released.
The limits and the budget are per SolarLlm instance and live in process memory: a second process has its own, and a
restart counts the budget from zero again.
Not owned here: writing llm_usage_ledger to Postgres (the injected `ledger` sink does that)
and moving a record to judging_pending (the pipeline does that on LlmUnavailableError).
A sink that raises is logged with the row (without its prompt HMAC) and the exception's class name, and the call
still returns its answer or raises its LlmUnavailableError: the call is paid and already counted in the budget.
"""

import json
import logging
import threading
import time
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime

from dure_mem.config import LlmSettings
from dure_mem.domain.models import ScopeRef
from dure_mem.errors import LlmUnavailableError
from dure_mem.infra.upstage.answers import content_object, extract_result, judge_result
from dure_mem.infra.upstage.pricing import (
    BudgetGuard,
    PriceBand,
    Reservation,
    Usage,
    cost_usd,
    price_at,
)
from dure_mem.infra.upstage.prompts import EXTRACT_PROMPT, JUDGE_PROMPT, Prompt, as_data
from dure_mem.infra.upstage.slots import CallSlots
from dure_mem.infra.upstage.transport import (
    MAX_RETRIES,
    Answered,
    ErrorStatus,
    HttpResponse,
    NeverSent,
    Outcome,
    RateLimited,
    SentAndLost,
    Transport,
    Unreadable,
    send,
    urllib_transport,
)
from dure_mem.ports.ledger import LedgerRow, LedgerSink
from dure_mem.ports.llm import (
    ExistingKnowledgeBrief,
    ExtractedClaimDraft,
    LlmCallMeta,
    LlmComparisonResult,
)

log = logging.getLogger(__name__)

# version_tag names this id. Each call's meta names the id the response returned, which is the one that answered.
PINNED_MODEL_ID = "solar-mini-4-5-261203"


@dataclass(frozen=True)
class _Request:
    """One call as it is sent and billed, built in one place so the sent, hashed and estimated text cannot differ."""

    prompt: Prompt
    scope: ScopeRef
    record_id: int | None
    payload: str = field(repr=False)  # estimated from; derives from the source text
    body: bytes = field(repr=False)  # payload encoded once: what is sent and what prompt_hmac hashed
    reservation: Usage  # held against the budget during the call; charged when the provider may have billed it
    prompt_hmac: bytes = field(repr=False)  # of body, computed before the send, so a failing hash costs nothing


@dataclass(frozen=True)
class _Held:
    """The price band a call is billed at and its reservation at that band, both taken once the call holds its slots."""

    band: PriceBand
    reservation: Reservation


@dataclass
class _PendingRow:
    """The one ledger row a call may produce, held until SolarLlm._ledger_after writes it."""

    row: LedgerRow | None = None


class ModelIdWarnings:
    """Logs once per model id when an answer comes from a model other than the pinned one."""

    def __init__(self, pinned: str) -> None:
        self._pinned = pinned
        self._lock = threading.Lock()
        self._seen: set[str] = set()

    def note(self, model_id: str) -> None:
        if model_id == self._pinned:
            return
        with self._lock:
            first = model_id not in self._seen
            self._seen.add(model_id)
        if first:
            log.warning("LLM answered with model %s, not the pinned %s", model_id, self._pinned)


class SolarLlm:
    """LlmPort on Upstage Solar mini 4.5 (OpenAI-compatible chat completions).

    Synchronous: an async caller runs it in a worker thread (for example `anyio.to_thread.run_sync`).
    """

    # Everything after settings is a keyword-only collaborator that a test can replace.
    def __init__(  # noqa: PLR0913
        self,
        settings: LlmSettings,
        *,
        prompt_hmac: Callable[[bytes], bytes],
        ledger: LedgerSink = lambda row: None,
        transport: Transport = urllib_transport,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        now = clock()
        if now.tzinfo is None:
            raise ValueError("clock must return a timezone-aware datetime")
        _ = price_at(now)  # a price table with a gap fails here, at startup, not on the first call
        self._settings = settings
        self._url = settings.base_url.rstrip("/") + "/chat/completions"
        self._budget = BudgetGuard(settings.budget_usd)
        self._prompt_hmac = prompt_hmac  # keyed hash of the request body, so the prompt itself is never stored
        self._ledger = ledger
        self._transport = transport
        self._clock = clock
        self._sleep = sleep
        self._slots = CallSlots(per_org=settings.max_concurrent_per_org, per_key=settings.max_concurrent_per_key)
        self._model_id_warnings = ModelIdWarnings(PINNED_MODEL_ID)

    @property
    def model(self) -> str:
        return self._settings.model

    @property
    def budget_usd(self) -> float | None:
        return self._budget.cap_usd

    @property
    def spent_usd(self) -> float:
        return self._budget.spent_usd

    @property
    def reserved_usd(self) -> float:
        return self._budget.reserved_usd

    @property
    def version_tag(self) -> str:
        """The configured pinned id and both prompt ids. A call's meta names the model id that actually answered."""
        return f"{PINNED_MODEL_ID}@{EXTRACT_PROMPT.id}+{JUDGE_PROMPT.id}"

    def extract_claims(
        self, raw_text: str, *, previous_text: str | None, scope: ScopeRef, record_id: int | None = None
    ) -> tuple[list[ExtractedClaimDraft], list[str], LlmCallMeta]:
        texts = {"text": raw_text} if previous_text is None else {"previous_text": previous_text, "text": raw_text}
        data, meta = self._call(EXTRACT_PROMPT, as_data(texts), scope, record_id)
        claims, unclaimed = extract_result(data)
        return claims, unclaimed, meta

    def compare_claim(
        self,
        candidate: ExtractedClaimDraft,
        existing: Sequence[ExistingKnowledgeBrief],
        *,
        scope: ScopeRef,
        record_id: int | None = None,
    ) -> tuple[LlmComparisonResult, LlmCallMeta]:
        user = as_data({"candidate": asdict(candidate), "existing": [asdict(e) for e in existing]})
        data, meta = self._call(JUDGE_PROMPT, user, scope, record_id)
        return judge_result(data, {e.revision_id for e in existing}), meta

    def _call(
        self, prompt: Prompt, user: str, scope: ScopeRef, record_id: int | None
    ) -> tuple[Mapping[str, object], LlmCallMeta]:
        request = self._request(prompt, user, scope, record_id)
        # Exits run in reverse: the reservation is settled, then the slots are released, then the ledger row is
        # written, so a slow sink holds no slot. The slots come before the reservation: a call queued behind its own
        # org's 429s, or waiting for a free key slot, holds no reservation that could push another call over the cap.
        # That wait can cross a price change, so the band is read with the reservation, after the slots.
        with (
            self._ledger_after() as pending,
            self._slots.hold(scope.org_id),
            self._reserve_at_current_band(request) as held,
        ):
            outcome = send(self._post(request.body), sleep=self._sleep, clock=self._clock)
            answer, meta = self._bill(request, held, pending, outcome)
        if answer.finish_reason == "length":
            raise LlmUnavailableError("invalid_response", f"output truncated at max_tokens={self._settings.max_tokens}")
        return content_object(answer.content), meta

    @contextmanager
    def _reserve_at_current_band(self, request: _Request) -> Generator[_Held]:
        """Reads the price band now and holds the request's reservation at it until the block exits."""
        band = price_at(self._clock())
        with self._budget.reserve(cost_usd(band, request.reservation)) as reservation:
            yield _Held(band, reservation)

    @contextmanager
    def _ledger_after(self) -> Generator[_PendingRow]:
        """Writes the call's ledger row, if it has one, once the block exits, also when it exits by an error.

        A sink that raises is logged and does not replace the call's answer or its LlmUnavailableError.
        """
        pending = _PendingRow()
        try:
            yield pending
        finally:
            if pending.row is not None:
                self._write_ledger(pending.row)

    def _write_ledger(self, row: LedgerRow) -> None:
        try:
            self._ledger(row)
        except Exception as e:  # noqa: BLE001 - any sink failure; only its class name is logged
            # The call is paid and already counted in the budget. Raising would drop a paid answer, invite a
            # second paid retry, and replace LlmUnavailableError, the one failure the port promises.
            # Only the class name is logged: a database error can repeat the failing row, HMAC included.
            log.error("LLM ledger write failed: %s (%s)", replace(row, prompt_hmac=b""), type(e).__name__)

    def _bill(
        self, request: _Request, held: _Held, pending: _PendingRow, outcome: Outcome
    ) -> tuple[Answered, LlmCallMeta]:
        """Charges what the outcome may have cost, and raises for every outcome but an answer."""
        match outcome:
            case NeverSent(cause):
                raise LlmUnavailableError("llm_error", type(cause).__name__) from cause
            case RateLimited():
                raise LlmUnavailableError("llm_rate_limited", f"429 after {MAX_RETRIES} retries")
            case ErrorStatus(status, body):
                # The body tells a bad key from a schema rejection, so it goes to the log only.
                log.warning("LLM HTTP %d: %s", status, body[:200].decode(errors="replace"))
                raise LlmUnavailableError("llm_error", f"HTTP {status}")
            case SentAndLost(cause):
                # The provider may have finished and billed it, so charge the reservation.
                pending.row, _ = self._record(request, held, request.reservation, PINNED_MODEL_ID)
                raise LlmUnavailableError("llm_error", type(cause).__name__) from cause
            case Unreadable(problem):
                # A 200 was still paid for.
                pending.row, _ = self._record(request, held, request.reservation, PINNED_MODEL_ID)
                raise LlmUnavailableError("invalid_response", problem)
            case Answered() as answer:
                model_id = PINNED_MODEL_ID if answer.model_id is None else answer.model_id
                self._model_id_warnings.note(model_id)
                usage = (
                    answer.usage if answer.usage is not None else Usage.estimated(request.payload, len(answer.content))
                )
                pending.row, meta = self._record(request, held, usage, model_id)
                return answer, meta

    def _request(self, prompt: Prompt, user: str, scope: ScopeRef, record_id: int | None) -> _Request:
        message = {
            "model": self._settings.model,
            "messages": [{"role": "system", "content": prompt.system}, {"role": "user", "content": user}],
            "max_tokens": self._settings.max_tokens,
            "temperature": 0,
            # No logprobs and no reasoning_effort: confidence is verbalized, and the answer must not vary with effort.
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": prompt.schema_name, "strict": True, "schema": prompt.schema},
            },
        }
        payload = json.dumps(message, ensure_ascii=False)
        body = payload.encode()
        return _Request(
            prompt=prompt,
            scope=scope,
            record_id=record_id,
            payload=payload,
            body=body,
            reservation=Usage.estimated(payload, self._settings.max_tokens),
            # The body as it is sent, with no label in front, unlike the content and quote digests: it is a JSON
            # object, so it starts with "{" and never with one of their labels.
            prompt_hmac=self._prompt_hmac(body),
        )

    def _post(self, body: bytes) -> Callable[[], HttpResponse]:
        """One POST of body to the chat completions endpoint, ready to be sent and resent."""
        headers = {"Authorization": f"Bearer {self._settings.api_key}", "Content-Type": "application/json"}
        return lambda: self._transport(self._url, headers, body, self._settings.timeout)

    def _record(
        self, request: _Request, held: _Held, usage: Usage, model_id: str
    ) -> tuple[LedgerRow, LlmCallMeta]:
        """Settles the call against the budget and returns its ledger row and meta."""
        usd = cost_usd(held.band, usage)
        # Settled before the sink runs: while the ledger row is written, the call counts once, not twice.
        self._budget.settle(held.reservation, usd)
        row = LedgerRow(
            org_id=request.scope.org_id,
            scope_type=request.scope.scope_type,
            owner_id=request.scope.owner_id,
            record_id=request.record_id,
            model=model_id,
            purpose=request.prompt.purpose,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cached_tokens=usage.cached_tokens,
            estimated_usd=usd,
            usd_is_estimate=usage.is_estimate,
            price_table_id=held.band.id,
            prompt_hmac=request.prompt_hmac,
        )
        return row, LlmCallMeta(
            f"{model_id}@{request.prompt.id}", usage.input_tokens, usage.output_tokens, usage.cached_tokens, usd
        )
