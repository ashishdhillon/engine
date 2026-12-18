"""Solar Embedding 2 behind EmbedderPort.

SolarEmbedder sends the texts in NFC, the form embed_text_hmac hashes, to the embeddings endpoint, inside a JSON
request body. It cuts them into requests of at most settings.batch_size inputs and at most EMBED_MAX_REQUEST_TOKENS
characters of text, one character counted as one token; a single text longer than that is sent alone, for the
provider to refuse. Each request is one paid call, run like a SolarLlm call: it takes the concurrency slots, reserves
the budget, sends through transport.send, charges what the outcome may have cost, and writes one ledger row with
purpose "embed" once the slots are released.

The budget and the slots are passed in. A caller that passes SolarLlm's pair makes the two clients on one API key
count against one cap and one per-key limit; nothing builds that pair yet.

When a later batch fails, the earlier batches are paid and in the ledger, and the call still raises: the port returns
all the vectors or none.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import cast

from dure_mem.config import EMBED_MAX_REQUEST_TOKENS, EMBED_PASSAGE_MODEL, EMBED_QUERY_MODEL, EmbedSettings
from dure_mem.domain.models import ScopeRef
from dure_mem.domain.text_norm import nfc
from dure_mem.errors import LlmUnavailableError
from dure_mem.infra.upstage.ledger_write import PendingRow, ledger_after
from dure_mem.infra.upstage.model_ids import ModelIdWarnings
from dure_mem.infra.upstage.pricing import (
    EMBED_PRICES,
    BudgetGuard,
    PriceBand,
    Reservation,
    Usage,
    cost_usd,
    price_at,
    reported_count,
)
from dure_mem.infra.upstage.slots import CallSlots
from dure_mem.infra.upstage.transport import (
    MAX_RETRIES,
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
from dure_mem.ports.embedder import EMBEDDING_DIM, EmbedCallMeta, Vector
from dure_mem.ports.ledger import LedgerRow, LedgerSink

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Embedded:
    """A 200 with one valid vector for each input, in input order."""

    vectors: tuple[Vector, ...] = field(repr=False)
    model_id: str | None
    usage: Usage | None  # None when the response has no usable prompt_tokens


# The largest finite float32. pgvector stores each value as a float32, so a larger value cannot be stored.
_FLOAT32_MAX = 3.4028234663852886e38


def _vector(value: object) -> Vector | None:
    """value as a Vector, or None unless it is a list of EMBEDDING_DIM numbers that float32 can hold."""
    if not isinstance(value, list):
        return None
    items = cast("list[object]", value)
    if len(items) != EMBEDDING_DIM:
        return None
    numbers: list[float] = []
    for item in items:
        # abs() <= the float32 maximum is False for NaN and the infinities too, and an int that passes fits a float.
        if isinstance(item, bool) or not isinstance(item, int | float) or not abs(item) <= _FLOAT32_MAX:
            return None
        numbers.append(float(item))
    return tuple(numbers)


def _usage(value: object) -> Usage | None:
    """Input tokens from the response's usage block. An embedding has no output tokens, so only prompt_tokens counts.

    The count is read by reported_count, the chat reader's rule, bounded by the most one request can hold.
    """
    match value:
        case {"prompt_tokens": object() as raw}:
            tokens = reported_count(raw, EMBED_MAX_REQUEST_TOKENS)
            return None if tokens is None else Usage(tokens, 0)
        case _:
            return None


def read_embeddings_200(body: bytes, count: int) -> Embedded | Unreadable:
    """The reader for an embeddings 200 body sent with count inputs.

    Each item names the input it belongs to by its index, so the vectors are put in input order by index, not by
    their place in the list.
    """
    try:
        out = json.loads(body)
    except ValueError as e:
        return Unreadable(f"envelope: {e}")
    envelope = cast("dict[str, object]", out) if isinstance(out, dict) else {}
    data = envelope.get("data")
    if not isinstance(data, list):
        return Unreadable("envelope: no data list")
    items = cast("list[object]", data)
    if len(items) != count:
        return Unreadable(f"{len(items)} embeddings for {count} inputs")
    by_index: dict[int, Vector] = {}
    for item in items:
        entry = cast("dict[str, object]", item) if isinstance(item, dict) else {}
        index = entry.get("index")
        if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < count or index in by_index:
            return Unreadable("an embedding without its own index within the inputs")
        vector = _vector(entry.get("embedding"))
        if vector is None:
            return Unreadable(f"embedding {index} is not {EMBEDDING_DIM} float32 numbers")
        by_index[index] = vector
    model_id = envelope.get("model")
    return Embedded(
        vectors=tuple(by_index[i] for i in range(count)),
        model_id=model_id if isinstance(model_id, str) and model_id else None,
        usage=_usage(envelope.get("usage")),
    )


@dataclass(frozen=True)
class _Request:
    """One embeddings request as it is sent and billed, built in one place so the sent, hashed and estimated text
    cannot differ."""

    model: str
    count: int
    scope: ScopeRef
    record_id: int | None
    payload: str = field(repr=False)  # estimated from; derives from the texts
    body: bytes = field(repr=False)  # payload encoded once: what is sent and what prompt_hmac hashed
    band: PriceBand  # the price when the request starts
    prompt_hmac: bytes = field(repr=False)  # of body, computed before the send, so a failing hash costs nothing

    @property
    def reservation(self) -> Usage:
        """Held against the budget during the request; charged when the provider may have billed it."""
        return Usage.estimated(self.payload, 0)

    @property
    def reservation_usd(self) -> float:
        return cost_usd(self.band, self.reservation)


class SolarEmbedder:
    """EmbedderPort on Upstage Solar Embedding 2.

    Synchronous: an async caller runs it in a worker thread (for example `anyio.to_thread.run_sync`).
    """

    # budget and slots are shared with SolarLlm; the rest after settings are keyword-only collaborators a test can
    # replace.
    def __init__(  # noqa: PLR0913
        self,
        settings: EmbedSettings,
        *,
        budget: BudgetGuard,
        slots: CallSlots,
        prompt_hmac: Callable[[bytes], bytes],
        ledger: LedgerSink = lambda row: None,
        transport: Transport = urllib_transport,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """Pass the budget and slots that SolarLlm uses on the same API key, so both clients count against one cap
        and one per-key limit."""
        now = clock()
        if now.tzinfo is None:
            raise ValueError("clock must return a timezone-aware datetime")
        _ = price_at(now, EMBED_PRICES)  # a price table with a gap fails here, at startup, not on the first call
        self._settings = settings
        self._url = settings.base_url.rstrip("/") + "/embeddings"
        self._budget = budget
        self._slots = slots
        self._prompt_hmac = prompt_hmac  # keyed hash of the request body, so the texts themselves are never stored
        self._ledger = ledger
        self._transport = transport
        self._clock = clock
        self._sleep = sleep
        self._model_id_warnings = {
            model: ModelIdWarnings(model, "Embedder") for model in (EMBED_PASSAGE_MODEL, EMBED_QUERY_MODEL)
        }

    @property
    def passage_model(self) -> str:
        return EMBED_PASSAGE_MODEL

    @property
    def query_model(self) -> str:
        return EMBED_QUERY_MODEL

    def embed_passages(
        self, texts: Sequence[str], *, scope: ScopeRef, record_id: int | None = None
    ) -> tuple[list[Vector], EmbedCallMeta]:
        if isinstance(texts, str):
            # A str is a sequence of its characters, and each one would be sent and paid for as an input.
            raise TypeError("texts must be a sequence of texts, not one string")
        # Every text is normalized before the first request, so a bad one raises before any batch is paid for.
        sent = [nfc(text) for text in texts]
        vectors: list[Vector] = []
        metas: list[EmbedCallMeta] = []
        for batch in self._batches(sent):
            batch_vectors, meta = self._call(self.passage_model, batch, scope, record_id)
            vectors.extend(batch_vectors)
            metas.append(meta)
        if not metas:
            return [], EmbedCallMeta(self.passage_model, 0, 0.0)
        models = sorted({m.model for m in metas})
        if len(models) > 1:
            # The model id is stored with each vector, and vectors of two models are not comparable. Every batch is
            # paid and in the ledger by now.
            raise LlmUnavailableError("invalid_response", f"batches answered by different models: {', '.join(models)}")
        return vectors, EmbedCallMeta(
            models[0], sum(m.input_tokens for m in metas), sum(m.estimated_usd for m in metas)
        )

    def embed_query(self, text: str, *, scope: ScopeRef) -> tuple[Vector, EmbedCallMeta]:
        (vector,), meta = self._call(self.query_model, [nfc(text)], scope, None)
        return vector, meta

    def _batches(self, texts: list[str]) -> Iterator[list[str]]:
        """texts in order, cut into requests within both of the provider's limits.

        Tokens are counted as one per character of the texts. The budget reserves one token per character of the
        whole JSON payload, so it holds a little more than this count. Neither is a bound, so a request close to the
        limit can still be refused, and a single text over the limit is sent alone for the provider to refuse.
        """
        batch: list[str] = []
        tokens = 0
        for text in texts:
            if batch and (len(batch) == self._settings.batch_size or tokens + len(text) > EMBED_MAX_REQUEST_TOKENS):
                yield batch
                batch, tokens = [], 0
            batch.append(text)
            tokens += len(text)
        if batch:
            yield batch

    def _call(
        self, model: str, texts: Sequence[str], scope: ScopeRef, record_id: int | None
    ) -> tuple[tuple[Vector, ...], EmbedCallMeta]:
        request = self._request(model, texts, scope, record_id)
        # The same order as SolarLlm._call: the reservation is settled, the slots are released, then the row is
        # written, and the slots are taken before the reservation.
        with (
            ledger_after(self._ledger, "Embedding") as pending,
            self._slots.hold(scope.org_id),
            self._budget.reserve(request.reservation_usd) as held,
        ):
            outcome = send(
                self._post(request.body),
                read=lambda body: read_embeddings_200(body, request.count),
                sleep=self._sleep,
                clock=self._clock,
            )
            return self._bill(request, held, pending, outcome)

    def _bill(
        self, request: _Request, held: Reservation, pending: PendingRow, outcome: Outcome[Embedded]
    ) -> tuple[tuple[Vector, ...], EmbedCallMeta]:
        """Charges what the outcome may have cost, and raises for every outcome but an answer."""
        match outcome:
            case NeverSent(cause):
                raise LlmUnavailableError("llm_error", type(cause).__name__) from cause
            case RateLimited():
                raise LlmUnavailableError("llm_rate_limited", f"429 after {MAX_RETRIES} retries")
            case ErrorStatus(status, body):
                # The body can quote the input, and a log line is out of reach of a targeted delete, so only its
                # length is logged.
                log.warning("Embedding HTTP %d (%d-byte body)", status, len(body))
                raise LlmUnavailableError("llm_error", f"HTTP {status}")
            case SentAndLost(cause):
                # The provider may have finished and billed it, so charge the reservation.
                pending.row, _ = self._record(request, held, request.reservation, request.model)
                raise LlmUnavailableError("llm_error", type(cause).__name__) from cause
            case Unreadable(problem):
                # A 200 was still paid for.
                pending.row, _ = self._record(request, held, request.reservation, request.model)
                raise LlmUnavailableError("invalid_response", problem)
            case Embedded() as answer:
                model_id = request.model if answer.model_id is None else answer.model_id
                self._model_id_warnings[request.model].note(model_id)
                usage = request.reservation if answer.usage is None else answer.usage
                pending.row, meta = self._record(request, held, usage, model_id)
                return answer.vectors, meta

    def _request(self, model: str, texts: Sequence[str], scope: ScopeRef, record_id: int | None) -> _Request:
        payload = json.dumps({"model": model, "input": list(texts)}, ensure_ascii=False)
        body = payload.encode()
        return _Request(
            model=model,
            count=len(texts),
            scope=scope,
            record_id=record_id,
            payload=payload,
            body=body,
            band=price_at(self._clock(), EMBED_PRICES),
            prompt_hmac=self._prompt_hmac(body),
        )

    def _post(self, body: bytes) -> Callable[[], HttpResponse]:
        """One POST of body to the embeddings endpoint, ready to be sent and resent."""
        headers = {"Authorization": f"Bearer {self._settings.api_key}", "Content-Type": "application/json"}
        return lambda: self._transport(self._url, headers, body, self._settings.timeout)

    def _record(
        self, request: _Request, held: Reservation, usage: Usage, model_id: str
    ) -> tuple[LedgerRow, EmbedCallMeta]:
        """Settles the request against the budget and returns its ledger row and meta."""
        usd = cost_usd(request.band, usage)
        # Settled before the sink runs: while the ledger row is written, the request counts once, not twice.
        self._budget.settle(held, usd)
        row = LedgerRow(
            org_id=request.scope.org_id,
            scope_type=request.scope.scope_type,
            owner_id=request.scope.owner_id,
            record_id=request.record_id,
            model=model_id,
            purpose="embed",
            input_tokens=usage.input_tokens,
            output_tokens=0,
            cached_tokens=0,
            estimated_usd=usd,
            usd_is_estimate=usage.is_estimate,
            price_table_id=request.band.id,
            prompt_hmac=request.prompt_hmac,
        )
        return row, EmbedCallMeta(model_id, usage.input_tokens, usd)
