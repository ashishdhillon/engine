"""The Solar embedding adapter and the hash fake, with a scripted transport (no network, no waiting)."""

from __future__ import annotations

import json
import logging
import math
import re
import threading
import urllib.error
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import cast

import pytest

from dure_mem.config import EMBED_MAX_REQUEST_TOKENS, EmbedSettings, LlmSettings
from dure_mem.domain.models import ScopeRef
from dure_mem.domain.text_norm import SurrogateError, embed_text_hmac
from dure_mem.domain.vectors import FLOAT32_MAX
from dure_mem.errors import LlmUnavailableError
from dure_mem.infra.hash_embedder import HashEmbedder, hash_vector
from dure_mem.infra.upstage import embedder as embedder_module
from dure_mem.infra.upstage.embedder import SolarEmbedder
from dure_mem.infra.upstage.llm_client import SolarLlm, hmac_sha256
from dure_mem.infra.upstage.pricing import BudgetGuard, PriceBand
from dure_mem.infra.upstage.slots import CallSlots
from dure_mem.infra.upstage.transport import HttpResponse, Transport
from dure_mem.ports.embedder import EMBEDDING_DIM, EmbedderPort, Vector
from dure_mem.ports.ledger import LedgerRow
from tests.db import SQL_DIR
from tests.redirect_servers import RedirectServers, serving_redirects

SCOPE = ScopeRef("org-1", "team", "team-a")
NOW = datetime(2026, 12, 17, 3, 0, tzinfo=UTC)
PROMPT_HMAC = hmac_sha256(b"test-hmac-key")
PASSAGE = "solar-embedding-2-passage"
QUERY = "solar-embedding-2-query"
# The non-zero slots of hash_vector("deploys freeze on fridays"), rounded: four terms, each in its own slot.
HASH_GOLDEN = {44: -0.5, 390: 0.5, 645: 0.5, 884: -0.5}


def unit(slot: int) -> list[float]:
    """A vector of EMBEDDING_DIM values with 1.0 at slot, so each input's vector is easy to tell apart."""
    values = [0.0] * EMBEDDING_DIM
    values[slot] = 1.0
    return values


def ok(
    vectors: Sequence[object],
    *,
    indexes: Sequence[int] | None = None,
    model: object = PASSAGE,
    usage: object = None,
    raw: Mapping[str, object] | None = None,
) -> HttpResponse:
    """A 200 answer. indexes default to the vectors' places; usage=None leaves the usage block out."""
    if raw is None:
        order = range(len(vectors)) if indexes is None else indexes
        out: dict[str, object] = {
            "object": "list",
            "data": [{"object": "embedding", "index": i, "embedding": v} for i, v in zip(order, vectors, strict=True)],
        }
        if model is not None:
            out["model"] = model
        if usage is not None:
            out["usage"] = usage
    else:
        out = dict(raw)
    return HttpResponse(200, {}, json.dumps(out).encode())


@dataclass(frozen=True)
class Sent:
    url: str
    headers: dict[str, str]
    body: dict[str, object]
    raw: bytes


class Script:
    """Transport that answers from a list, or from a function of the request, and keeps what it was sent."""

    def __init__(self, *responses: HttpResponse | Exception | Callable[[dict[str, object]], HttpResponse]) -> None:
        self.responses = list(responses)
        self.sent: list[Sent] = []

    def __call__(self, url: str, headers: Mapping[str, str], body: bytes, timeout: float) -> HttpResponse:
        request = json.loads(body)
        self.sent.append(Sent(url, dict(headers), request, body))
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r if isinstance(r, HttpResponse) else r(request)


def echo(request: dict[str, object]) -> HttpResponse:
    """Answers every input with unit(n), where n is the input's number in its text."""
    texts = inputs(request)
    return ok([unit(int(t.split()[-1])) for t in texts], model=request["model"], usage={"prompt_tokens": len(texts)})


def inputs(request: dict[str, object]) -> list[str]:
    return cast("list[str]", request["input"])


def embedder(
    script: Script,
    *,
    cap: float | None = 1.0,
    budget: BudgetGuard | None = None,
    base_url: str = "https://api.upstage.ai/v1",
    batch_size: int = 100,
) -> tuple[SolarEmbedder, list[LedgerRow], list[float]]:
    rows: list[LedgerRow] = []
    sleeps: list[float] = []
    solar = SolarEmbedder(
        EmbedSettings("test-key", base_url=base_url, batch_size=batch_size),
        budget=BudgetGuard(cap) if budget is None else budget,
        slots=CallSlots(per_org=4, per_key=8),
        prompt_hmac=PROMPT_HMAC,
        ledger=rows.append,
        transport=script,
        clock=lambda: NOW,
        sleep=sleeps.append,
    )
    return solar, rows, sleeps


# The port's promises, for both implementations


def solar_for_contract() -> EmbedderPort:
    return embedder(Script(*[echo] * 10))[0]


@pytest.fixture(params=[HashEmbedder, solar_for_contract], ids=["hash", "solar"])
def port(request: pytest.FixtureRequest) -> EmbedderPort:
    make: Callable[[], EmbedderPort] = request.param
    return make()


@dataclass
class Failing:
    """A port whose every call fails, and how many calls it has made."""

    port: EmbedderPort
    calls: Callable[[], int]


def failing_hash() -> Failing:
    fake = HashEmbedder(fail_with="llm_error")
    return Failing(fake, lambda: len(fake.calls))


def failing_solar() -> Failing:
    script = Script(*[HttpResponse(500, {}, b"")] * 10)
    return Failing(embedder(script)[0], lambda: len(script.sent))


@pytest.fixture(params=[failing_hash, failing_solar], ids=["hash", "solar"])
def failing(request: pytest.FixtureRequest) -> Failing:
    make: Callable[[], Failing] = request.param
    return make()


def is_valid(vector: Vector) -> bool:
    return len(vector) == EMBEDDING_DIM and all(math.isfinite(v) for v in vector)


def test_passages_come_back_one_valid_vector_per_text_in_order(port: EmbedderPort):
    texts = ["claim 3", "claim 1", "claim 2"]
    vectors, _ = port.embed_passages(texts, scope=SCOPE)
    assert len(vectors) == 3
    assert all(is_valid(v) for v in vectors)
    assert vectors == [port.embed_passages([t], scope=SCOPE)[0][0] for t in texts]


def test_an_empty_list_gives_no_vectors(port: EmbedderPort):
    vectors, meta = port.embed_passages([], scope=SCOPE)
    assert vectors == []
    assert (meta.input_tokens, meta.estimated_usd) == (0, 0.0)


def test_a_query_gives_one_valid_vector(port: EmbedderPort):
    vector, _ = port.embed_query("query 5", scope=SCOPE)
    assert is_valid(vector)


def test_a_bare_string_as_passages_is_refused(port: EmbedderPort):
    with pytest.raises(TypeError, match="not one string"):
        port.embed_passages("hello", scope=SCOPE)


def test_a_text_with_an_unpaired_surrogate_raises_surrogate_error(port: EmbedderPort):
    with pytest.raises(SurrogateError):
        port.embed_query("private note \ud83d", scope=SCOPE)
    with pytest.raises(SurrogateError):
        port.embed_passages(["text 0", "private note \ud83d"], scope=SCOPE)


def test_a_failing_port_still_answers_an_empty_list_without_a_call(failing: Failing):
    vectors, _ = failing.port.embed_passages([], scope=SCOPE)
    assert vectors == []
    assert failing.calls() == 0


def test_a_failing_port_still_refuses_the_callers_mistakes_before_any_call(failing: Failing):
    with pytest.raises(TypeError, match="not one string"):
        failing.port.embed_passages("hello", scope=SCOPE)
    with pytest.raises(SurrogateError):
        failing.port.embed_passages(["text 0", "private note \ud83d"], scope=SCOPE)
    with pytest.raises(SurrogateError):
        failing.port.embed_query("private note \ud83d", scope=SCOPE)
    assert failing.calls() == 0


def test_a_failing_port_raises_llm_unavailable_for_a_call(failing: Failing):
    with pytest.raises(LlmUnavailableError):
        failing.port.embed_passages(["text 0"], scope=SCOPE)
    with pytest.raises(LlmUnavailableError):
        failing.port.embed_query("query 0", scope=SCOPE)
    assert failing.calls() == 2


def test_every_vector_column_in_the_schema_has_the_port_width():
    widths = {
        int(n)
        for path in sorted(SQL_DIR.glob("*.sql"))
        for n in re.findall(r"\bvector\((\d+)\)", path.read_text(encoding="utf-8"))
    }
    assert widths == {EMBEDDING_DIM}


# HashEmbedder


def test_hash_vector_is_the_same_for_the_same_text_and_has_length_one():
    first = hash_vector("배포는 금요일에 하지 않는다")
    assert first == hash_vector("배포는 금요일에 하지 않는다")
    assert math.isclose(math.sqrt(sum(v * v for v in first)), 1.0)


def test_hash_vector_is_pinned_so_it_is_the_same_in_every_process():
    """hash() is salted per process; SHA-256 is not. A golden value catches a switch to anything that varies."""
    vector = hash_vector("deploys freeze on fridays")
    assert {slot: round(v, 6) for slot, v in enumerate(vector) if v} == HASH_GOLDEN


def test_hash_vectors_of_texts_sharing_terms_are_closer_than_of_texts_sharing_none():
    def cosine(a: str, b: str) -> float:
        return sum(x * y for x, y in zip(hash_vector(a), hash_vector(b), strict=True))

    assert cosine("deploys freeze on fridays", "deploys freeze on thursdays") > cosine(
        "deploys freeze on fridays", "lunch menu for tuesday"
    )


def test_hash_vector_of_a_text_without_terms_is_a_fixed_unit_vector():
    assert hash_vector("") == hash_vector(" !? ") == tuple(unit(0))


def test_hash_embedder_names_its_model_for_both_kinds():
    fake = HashEmbedder()
    assert (fake.passage_model, fake.query_model) == ("hash-1024", "hash-1024")


def test_hash_embedder_fails_like_the_real_port_when_told_to():
    fake = HashEmbedder(fail_with="llm_rate_limited")
    with pytest.raises(LlmUnavailableError) as e:
        fake.embed_passages(["a"], scope=SCOPE)
    assert e.value.reason == "llm_rate_limited"
    assert fake.calls == [("passages", 1)]


# Solar: requests


def test_passages_and_queries_go_to_their_own_model_at_the_embeddings_endpoint():
    script = Script(ok([unit(0)]), ok([unit(1)], model=QUERY))
    solar, _, _ = embedder(script, base_url="https://api.example.test/v1/")
    solar.embed_passages(["a passage"], scope=SCOPE)
    solar.embed_query("a query", scope=SCOPE)
    assert [s.url for s in script.sent] == ["https://api.example.test/v1/embeddings"] * 2
    assert [s.body for s in script.sent] == [
        {"model": PASSAGE, "input": ["a passage"]},
        {"model": QUERY, "input": ["a query"]},
    ]
    assert script.sent[0].headers["Authorization"] == "Bearer test-key"


def test_more_inputs_than_a_batch_are_sent_in_batches_with_one_ledger_row_each():
    script = Script(echo, echo)
    solar, rows, _ = embedder(script)
    texts = [f"text {i}" for i in range(101)]
    vectors, meta = solar.embed_passages(texts, scope=SCOPE, record_id=42)
    assert [len(inputs(s.body)) for s in script.sent] == [100, 1]
    assert vectors == [tuple(unit(i)) for i in range(101)]
    assert [(r.purpose, r.record_id, r.input_tokens, r.output_tokens) for r in rows] == [
        ("embed", 42, 100, 0),
        ("embed", 42, 1, 0),
    ]
    assert meta.input_tokens == 101
    assert meta.estimated_usd == rows[0].estimated_usd + rows[1].estimated_usd


def test_the_batch_size_setting_is_followed():
    script = Script(echo, echo, echo)
    solar, _, _ = embedder(script, batch_size=2)
    solar.embed_passages([f"text {i}" for i in range(5)], scope=SCOPE)
    assert [len(inputs(s.body)) for s in script.sent] == [2, 2, 1]


def test_more_tokens_than_one_request_allows_are_sent_in_batches():
    def text(i: int, length: int) -> str:
        return f"{'x' * (length - 2)} {i}"

    script = Script(echo, echo, echo, echo)
    solar, _, _ = embedder(script)
    half = EMBED_MAX_REQUEST_TOKENS // 2
    vectors, _ = solar.embed_passages([text(0, half), text(1, half), text(2, half + 1), text(3, half)], scope=SCOPE)
    # One token per character: two halves fill a request exactly, and one more character starts the next.
    assert [len(inputs(s.body)) for s in script.sent] == [2, 1, 1]
    assert vectors == [tuple(unit(i)) for i in range(4)]


def test_texts_are_sent_in_nfc_so_the_text_sent_is_the_text_the_cache_key_hashes():
    composed, decomposed = "배포 0", "\u1107\u1162\u1111\u1169 0"
    assert embed_text_hmac(b"k", composed) == embed_text_hmac(b"k", decomposed)
    script = Script(echo, echo, echo)
    solar, _, _ = embedder(script)
    solar.embed_passages([composed], scope=SCOPE)
    solar.embed_passages([decomposed], scope=SCOPE)
    solar.embed_query(decomposed, scope=SCOPE)
    assert [inputs(s.body) for s in script.sent] == [[composed]] * 3
    assert script.sent[0].raw == script.sent[1].raw


def test_korean_text_is_sent_as_utf_8_not_as_escapes():
    """An escaped Hangul syllable is six characters, so ensure_ascii would also grow the reservation six-fold."""
    script = Script(echo)
    solar, _, _ = embedder(script)
    solar.embed_query("배포 0", scope=SCOPE)
    assert "배포 0".encode() in script.sent[0].raw
    assert b"\\u" not in script.sent[0].raw


def test_a_surrogate_in_a_later_text_fails_before_any_batch_is_sent():
    script = Script(echo)
    solar, rows, _ = embedder(script, batch_size=1)
    with pytest.raises(SurrogateError) as e:
        solar.embed_passages(["text 0", "private note \ud83d"], scope=SCOPE)
    assert "private" not in repr(e.value.args)
    assert (script.sent, rows) == ([], [])


# Solar: answers


def test_vectors_are_put_in_input_order_by_their_index():
    solar, _, _ = embedder(Script(ok([unit(2), unit(0), unit(1)], indexes=[2, 0, 1])))
    vectors, _ = solar.embed_passages(["a", "b", "c"], scope=SCOPE)
    assert vectors == [tuple(unit(0)), tuple(unit(1)), tuple(unit(2))]


def test_the_ledger_row_records_the_reported_tokens_and_their_cost():
    solar, rows, _ = embedder(Script(ok([unit(0)], usage={"prompt_tokens": 1000, "total_tokens": 1000})))
    _, meta = solar.embed_passages(["a passage"], scope=SCOPE, record_id=7)
    (row,) = rows
    assert row == LedgerRow(
        org_id="org-1",
        scope_type="team",
        owner_id="team-a",
        record_id=7,
        model=PASSAGE,
        purpose="embed",
        input_tokens=1000,
        output_tokens=0,
        cached_tokens=0,
        estimated_usd=0.00002,
        usd_is_estimate=False,
        price_table_id="solar-embedding-2/list",
        prompt_hmac=PROMPT_HMAC(b'{"model": "solar-embedding-2-passage", "input": ["a passage"]}'),
    )
    assert (meta.model, meta.input_tokens, meta.estimated_usd) == (PASSAGE, 1000, 0.00002)


def test_without_a_usage_block_the_cost_is_estimated_from_the_request_length():
    solar, rows, _ = embedder(Script(ok([unit(0)])))
    solar.embed_passages(["a passage"], scope=SCOPE)
    (row,) = rows
    # One token per character of '{"model": "solar-embedding-2-passage", "input": ["a passage"]}'.
    assert (row.input_tokens, row.usd_is_estimate) == (62, True)


@pytest.mark.parametrize(
    "prompt_tokens",
    [True, -1, "12", EMBED_MAX_REQUEST_TOKENS + 1, 2**31, 10**15, 10**400],
    ids=["bool", "negative", "string", "past-request-limit", "past-int4", "huge", "past-float"],
)
def test_unusable_prompt_tokens_are_charged_as_the_estimate(prompt_tokens: object):
    budget = BudgetGuard(1.0)
    solar, rows, _ = embedder(Script(ok([unit(0)], usage={"prompt_tokens": prompt_tokens})), budget=budget)
    vectors, _ = solar.embed_passages(["a passage"], scope=SCOPE)
    assert vectors == [tuple(unit(0))]
    (row,) = rows
    assert (row.input_tokens, row.usd_is_estimate) == (62, True)
    assert budget.spent_usd == row.estimated_usd > 0


def test_prompt_tokens_at_the_request_limit_are_taken_as_reported():
    usage = {"prompt_tokens": EMBED_MAX_REQUEST_TOKENS}
    solar, rows, _ = embedder(Script(ok([unit(0)], usage=usage)))
    solar.embed_passages(["a passage"], scope=SCOPE)
    assert (rows[0].input_tokens, rows[0].usd_is_estimate) == (EMBED_MAX_REQUEST_TOKENS, False)


def test_an_empty_model_id_is_recorded_as_the_configured_model():
    solar, rows, _ = embedder(Script(ok([unit(0)], model="")))
    _, meta = solar.embed_passages(["a"], scope=SCOPE)
    assert rows[0].model == meta.model == PASSAGE


def test_batches_answered_by_different_models_are_refused_after_each_is_paid():
    script = Script(ok([unit(0)]), ok([unit(1)], model="solar-embedding-2-passage-251201"))
    solar, rows, _ = embedder(script, batch_size=1)
    with pytest.raises(LlmUnavailableError) as e:
        solar.embed_passages(["text 0", "text 1"], scope=SCOPE)
    assert e.value.reason == "invalid_response"
    assert "different models" in str(e.value)
    assert len(rows) == 2


def test_a_middle_batch_answered_by_another_model_is_refused():
    other = "solar-embedding-2-passage-251201"
    script = Script(ok([unit(0)]), ok([unit(1)], model=other), ok([unit(2)]))
    solar, rows, _ = embedder(script, batch_size=1)
    with pytest.raises(LlmUnavailableError) as e:
        solar.embed_passages(["text 0", "text 1", "text 2"], scope=SCOPE)
    assert e.value.reason == "invalid_response"
    assert other in str(e.value)
    assert len(rows) == 3


def test_an_answer_from_another_model_is_recorded_under_that_model_and_warned_once(caplog: pytest.LogCaptureFixture):
    other = "solar-embedding-2-passage-251201"
    script = Script(ok([unit(0)], model=other), ok([unit(0)], model=other))
    solar, rows, _ = embedder(script)
    with caplog.at_level(logging.WARNING):
        solar.embed_passages(["a"], scope=SCOPE)
        _, meta = solar.embed_passages(["b"], scope=SCOPE)
    assert [r.model for r in rows] == [other] * 2
    assert meta.model == other
    assert [r.getMessage() for r in caplog.records if other in r.getMessage()] == [
        f"Embedder answered with model {other}, not the pinned {PASSAGE}"
    ]


@pytest.mark.parametrize(
    ("response", "problem"),
    [
        (HttpResponse(200, {}, b"not json"), "envelope:"),
        (ok([], raw={"object": "list"}), "envelope: no data list"),
        (ok([unit(0)]), "1 embeddings for 2 inputs"),
        (ok([unit(0), unit(1)], indexes=[0, 0]), "an embedding without its own index within the inputs"),
        (ok([unit(0), unit(1)], indexes=[0, 2]), "an embedding without its own index within the inputs"),
        (ok([unit(0), unit(1)], indexes=[0, True]), "an embedding without its own index within the inputs"),
        (ok([unit(0), [1.0] * (EMBEDDING_DIM - 1)]), "embedding 1 has 1023 values, not 1024"),
        (ok([unit(0), [1.0] * (EMBEDDING_DIM + 1)]), "embedding 1 has 1025 values, not 1024"),
        (ok([unit(0), [*unit(0)[:-1], "0.5"]]), "embedding 1 value 1023 is not a number float32 can hold"),
        (ok([unit(0), [*unit(0)[:-1], True]]), "embedding 1 value 1023 is not a number float32 can hold"),
        (ok([unit(0), [*unit(0)[:-1], 10**400]]), "embedding 1 value 1023 is not a number float32 can hold"),
        (ok([unit(0), [*unit(0)[:-1], 1e39]]), "embedding 1 value 1023 is not a number float32 can hold"),
        (ok([unit(0), [*unit(0)[:-1], -1e39]]), "embedding 1 value 1023 is not a number float32 can hold"),
        (ok([unit(0), [0.0] * EMBEDDING_DIM]), "embedding 1 is all zeros once stored as float32"),
        (ok([unit(0), [1e-50] * EMBEDDING_DIM]), "embedding 1 is all zeros once stored as float32"),
        (HttpResponse(200, {}, b"[" * 200_000), "envelope: RecursionError"),
    ],
    ids=[
        "not-json",
        "no-data",
        "count",
        "repeated-index",
        "index-out-of-range",
        "bool-index",
        "short",
        "long",
        "string",
        "bool",
        "int-past-float",
        "past-float32",
        "past-float32-negative",
        "zero",
        "zero-as-float32",
        "too-deep",
    ],
)
def test_an_unreadable_answer_fails_as_invalid_response_and_is_still_charged(response: HttpResponse, problem: str):
    budget = BudgetGuard(1.0)
    solar, rows, _ = embedder(Script(response), budget=budget)
    with pytest.raises(LlmUnavailableError) as e:
        solar.embed_passages(["a", "b"], scope=SCOPE)
    assert e.value.reason == "invalid_response"
    assert problem in str(e.value)
    (row,) = rows
    assert row.usd_is_estimate
    assert budget.spent_usd == row.estimated_usd > 0


def test_a_vector_holding_the_float32_maximum_is_taken():
    vector = [FLOAT32_MAX, -FLOAT32_MAX, *([0.0] * (EMBEDDING_DIM - 2))]
    solar, _, _ = embedder(Script(ok([vector], model=QUERY)))
    got, _ = solar.embed_query("q", scope=SCOPE)
    assert got == tuple(vector)


def test_a_nan_in_a_vector_is_unreadable():
    body = b'{"data": [{"index": 0, "embedding": [NaN' + b", 0.0" * (EMBEDDING_DIM - 1) + b"]}]}"
    solar, _, _ = embedder(Script(HttpResponse(200, {}, body)))
    with pytest.raises(LlmUnavailableError) as e:
        solar.embed_query("q", scope=SCOPE)
    assert e.value.reason == "invalid_response"


# Solar: failures


def test_a_429_is_retried_and_then_answered():
    script = Script(HttpResponse(429, {}, b""), ok([unit(0)], model=QUERY))
    solar, rows, sleeps = embedder(script)
    vector, _ = solar.embed_query("q", scope=SCOPE)
    assert vector == tuple(unit(0))
    assert sleeps == [1.0]
    assert len(rows) == 1


def test_429s_past_the_retries_fail_as_rate_limited_and_cost_nothing():
    solar, rows, sleeps = embedder(Script(*[HttpResponse(429, {}, b"")] * 4))
    with pytest.raises(LlmUnavailableError) as e:
        solar.embed_query("q", scope=SCOPE)
    assert e.value.reason == "llm_rate_limited"
    assert sleeps == [1.0, 2.0, 4.0]
    assert rows == []


def test_an_error_status_fails_as_llm_error_and_costs_nothing():
    solar, rows, _ = embedder(Script(HttpResponse(401, {}, b'{"error": "bad key"}')))
    with pytest.raises(LlmUnavailableError) as e:
        solar.embed_query("q", scope=SCOPE)
    assert (e.value.reason, str(e.value)) == ("llm_error", "llm_error: HTTP 401")
    assert rows == []


def test_an_error_body_that_quotes_the_input_is_not_logged(caplog: pytest.LogCaptureFixture):
    body = b'{"error": {"message": "input too long: private note"}}'
    solar, _, _ = embedder(Script(HttpResponse(400, {}, body)))
    with caplog.at_level(logging.WARNING), pytest.raises(LlmUnavailableError):
        solar.embed_query("private note", scope=SCOPE)
    assert [r.getMessage() for r in caplog.records] == [f"Embedding HTTP 400 ({len(body)}-byte body)"]


def test_a_redirect_status_fails_as_llm_error():
    """urllib_transport turns a 3xx into this response instead of following it; see the LLM's redirect test."""
    solar, rows, _ = embedder(Script(HttpResponse(302, {"Location": "https://elsewhere.test/"}, b"")))
    with pytest.raises(LlmUnavailableError) as e:
        solar.embed_query("q", scope=SCOPE)
    assert e.value.reason == "llm_error"
    assert rows == []


@pytest.fixture(params=[301, 302, 303, 307, 308])
def redirecting_api(request: pytest.FixtureRequest) -> Iterator[RedirectServers]:
    with serving_redirects(request.param) as servers:
        yield servers


def test_a_real_redirect_is_not_followed_so_the_key_stays_on_base_url(redirecting_api: RedirectServers):
    """The real urllib transport, against local servers: a 3xx fails the call and the other host gets nothing."""
    solar = SolarEmbedder(
        EmbedSettings("test-key", base_url=f"http://127.0.0.1:{redirecting_api.api_port}/v1", timeout=5.0),
        budget=BudgetGuard(1.0),
        slots=CallSlots(per_org=1, per_key=1),
        prompt_hmac=PROMPT_HMAC,
    )
    with pytest.raises(LlmUnavailableError) as e:
        solar.embed_query("q", scope=SCOPE)
    assert e.value.reason == "llm_error"
    assert redirecting_api.seen_elsewhere == []


def test_a_request_that_never_arrived_costs_nothing():
    solar, rows, _ = embedder(Script(urllib.error.URLError(ConnectionRefusedError())))
    with pytest.raises(LlmUnavailableError) as e:
        solar.embed_query("q", scope=SCOPE)
    assert e.value.reason == "llm_error"
    assert rows == []
    assert solar._budget.spent_usd == 0.0  # pyright: ignore[reportPrivateUsage]


def test_a_request_lost_after_sending_is_charged_its_estimate():
    budget = BudgetGuard(1.0)
    solar, rows, _ = embedder(Script(ConnectionResetError()), budget=budget)
    with pytest.raises(LlmUnavailableError) as e:
        solar.embed_query("q", scope=SCOPE)
    assert e.value.reason == "llm_error"
    (row,) = rows
    # One token per character of '{"model": "solar-embedding-2-query", "input": ["q"]}'.
    assert (row.model, row.input_tokens, row.usd_is_estimate) == (QUERY, 52, True)
    assert budget.spent_usd == row.estimated_usd > 0


def test_a_later_batch_failing_keeps_the_earlier_batch_paid_and_raises():
    solar, rows, _ = embedder(Script(echo, HttpResponse(500, {}, b"")), batch_size=1)
    with pytest.raises(LlmUnavailableError):
        solar.embed_passages(["text 0", "text 1"], scope=SCOPE)
    assert len(rows) == 1


def test_a_failing_ledger_keeps_the_vectors_and_logs_the_row_without_the_hmac(caplog: pytest.LogCaptureFixture):
    def failing_ledger(row: LedgerRow) -> None:
        raise ConnectionError(row)

    solar = SolarEmbedder(
        EmbedSettings("test-key"),
        budget=BudgetGuard(1.0),
        slots=CallSlots(per_org=1, per_key=1),
        prompt_hmac=PROMPT_HMAC,
        ledger=failing_ledger,
        transport=Script(ok([unit(0)], model=QUERY)),
        clock=lambda: NOW,
    )
    with caplog.at_level(logging.ERROR):
        vector, _ = solar.embed_query("q", scope=SCOPE)
    assert vector == tuple(unit(0))
    (record,) = [r for r in caplog.records if r.levelno == logging.ERROR]
    logged = record.getMessage()
    assert logged.startswith("Embedding ledger write failed: LedgerRow(org_id='org-1'")
    assert "prompt_hmac=b''" in logged
    assert logged.endswith("(ConnectionError)")


# Solar: budget


def test_the_budget_blocks_before_sending():
    script = Script()
    solar, rows, _ = embedder(script, cap=0.0)
    with pytest.raises(LlmUnavailableError) as e:
        solar.embed_query("q", scope=SCOPE)
    assert e.value.reason == "budget_exceeded"
    assert script.sent == []
    assert rows == []


def test_one_budget_counts_the_llm_and_the_embedder_together():
    shared = BudgetGuard(1.0)
    llm = SolarLlm(
        LlmSettings("test-key", budget_usd=1.0),
        prompt_hmac=PROMPT_HMAC,
        budget=shared,
        transport=Script(),
        clock=lambda: NOW,
    )
    solar, _, _ = embedder(Script(ok([unit(0)], model=QUERY, usage={"prompt_tokens": 1000})), budget=shared)
    solar.embed_query("q", scope=SCOPE)
    assert llm.spent_usd == shared.spent_usd == 0.00002


def test_a_price_table_without_a_band_for_now_fails_at_startup(monkeypatch: pytest.MonkeyPatch):
    ended = PriceBand("ended", None, NOW, 0.02, 0.0, 0.0)
    monkeypatch.setattr(embedder_module, "EMBED_PRICES", (ended,))
    with pytest.raises(LookupError, match="no price band covers"):
        SolarEmbedder(
            EmbedSettings("test-key"),
            budget=BudgetGuard(1.0),
            slots=CallSlots(per_org=1, per_key=1),
            prompt_hmac=PROMPT_HMAC,
            clock=lambda: NOW,
        )


# Solar: slots


class Gate:
    """Transport that holds every request until released. The org rides in the input text."""

    def __init__(self) -> None:
        self.release = threading.Event()
        self.arrived = threading.Semaphore(0)

    def __call__(self, url: str, headers: Mapping[str, str], body: bytes, timeout: float) -> HttpResponse:
        self.arrived.release()
        _ = self.release.wait(5)
        # A reported count far below the estimate, so a finished request leaves room for the next reservation.
        return ok([unit(0)], model=QUERY, usage={"prompt_tokens": 1})


def gated(
    transport: Transport,
    slots: CallSlots,
    *,
    budget: BudgetGuard | None = None,
    ledger: Callable[[LedgerRow], None] = lambda row: None,
) -> SolarEmbedder:
    return SolarEmbedder(
        EmbedSettings("test-key"),
        budget=BudgetGuard(None) if budget is None else budget,
        slots=slots,
        prompt_hmac=PROMPT_HMAC,
        ledger=ledger,
        transport=transport,
        clock=lambda: NOW,
    )


def start_queries(solar: SolarEmbedder, orgs: list[str]) -> list[Future[object]]:
    pool = ThreadPoolExecutor(max_workers=len(orgs))
    futures: list[Future[object]] = [
        pool.submit(solar.embed_query, org, scope=ScopeRef(org, "team", "t")) for org in orgs
    ]
    pool.shutdown(wait=False)
    return futures


def test_an_embedding_waits_for_a_free_key_slot():
    gate = Gate()
    solar = gated(gate, CallSlots(per_org=4, per_key=1))
    futures = start_queries(solar, ["org-a", "org-b"])
    assert gate.arrived.acquire(timeout=5)
    assert not gate.arrived.acquire(timeout=0.2)  # org-b waits for the one key slot
    gate.release.set()
    assert [f.exception(timeout=10) for f in futures] == [None, None]


def test_an_embedding_waits_for_a_free_slot_of_its_own_org_only():
    gate = Gate()
    solar = gated(gate, CallSlots(per_org=1, per_key=8))
    futures = start_queries(solar, ["org-a", "org-a"])
    assert gate.arrived.acquire(timeout=5)
    assert not gate.arrived.acquire(timeout=0.2)  # the second org-a request waits for org-a's one slot
    (other,) = start_queries(solar, ["org-b"])
    assert gate.arrived.acquire(timeout=2)  # org-b has a slot of its own; the gate holds the others for 5s
    gate.release.set()
    assert [f.exception(timeout=10) for f in [*futures, other]] == [None, None, None]


def test_an_embedding_waiting_for_a_key_slot_holds_no_reservation():
    """With one key slot and a cap that fits one request at a time, the waiting request reserves nothing, so it is
    not refused and runs once the first is done."""
    probe_budget = BudgetGuard(None)
    reserved: list[float] = []

    def measuring(url: str, headers: Mapping[str, str], body: bytes, timeout: float) -> HttpResponse:
        reserved.append(probe_budget.reserved_usd)
        return ok([unit(0)], model=QUERY)

    _ = gated(measuring, CallSlots(per_org=1, per_key=1), budget=probe_budget).embed_query("org-1", scope=SCOPE)
    (one_request,) = reserved

    gate = Gate()
    budget = BudgetGuard(one_request * 1.5)
    solar = gated(gate, CallSlots(per_org=4, per_key=1), budget=budget)
    futures = start_queries(solar, ["org-1", "org-2"])
    assert gate.arrived.acquire(timeout=5)
    assert not gate.arrived.acquire(timeout=0.2)
    assert budget.reserved_usd == pytest.approx(one_request)
    gate.release.set()
    assert [f.exception(timeout=10) for f in futures] == [None, None]


def test_a_slow_ledger_write_does_not_hold_the_key_slot():
    """The ledger row is written after the slots are released: with one key slot, another org's request is sent
    while the first request's sink is still writing."""
    in_sink = threading.Event()
    leave_sink = threading.Event()
    sent: list[bytes] = []

    def blocking_sink(row: LedgerRow) -> None:
        if row.org_id == "org-a":
            in_sink.set()
            assert leave_sink.wait(5)

    def transport(url: str, headers: Mapping[str, str], body: bytes, timeout: float) -> HttpResponse:
        sent.append(body)
        return ok([unit(0)], model=QUERY)

    solar = gated(transport, CallSlots(per_org=4, per_key=1), ledger=blocking_sink)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(solar.embed_query, "q", scope=ScopeRef("org-a", "team", "t"))
        assert in_sink.wait(5)
        second = pool.submit(solar.embed_query, "q", scope=ScopeRef("org-b", "team", "t"))
        try:
            _ = second.result(timeout=2)
            assert len(sent) == 2
        finally:
            leave_sink.set()
        _ = first.result(timeout=5)


def test_an_llm_call_waits_for_the_key_slot_an_embedding_holds():
    """The LLM and the embedder on one API key share one CallSlots, so they share its per-key limit."""
    shared = CallSlots(per_org=4, per_key=1)
    gate = Gate()
    solar = gated(gate, shared)
    llm_sent = threading.Event()

    def llm_transport(url: str, headers: Mapping[str, str], body: bytes, timeout: float) -> HttpResponse:
        llm_sent.set()
        return HttpResponse(500, {}, b"")

    llm = SolarLlm(
        LlmSettings("test-key", budget_usd=None),
        prompt_hmac=PROMPT_HMAC,
        transport=llm_transport,
        clock=lambda: NOW,
        slots=shared,
    )
    (embedding,) = start_queries(solar, ["org-a"])
    assert gate.arrived.acquire(timeout=5)
    with ThreadPoolExecutor(max_workers=1) as pool:
        call = pool.submit(llm.extract_claims, "text", previous_text=None, scope=ScopeRef("org-b", "team", "t"))
        assert not llm_sent.wait(0.2)  # the LLM call waits for the key slot the embedding holds
        gate.release.set()
        assert llm_sent.wait(5)
        assert isinstance(call.exception(timeout=5), LlmUnavailableError)
    assert embedding.exception(timeout=5) is None


def test_a_clock_without_a_timezone_is_refused():
    with pytest.raises(ValueError, match="timezone-aware"):
        SolarEmbedder(
            EmbedSettings("test-key"),
            budget=BudgetGuard(1.0),
            slots=CallSlots(per_org=1, per_key=1),
            prompt_hmac=PROMPT_HMAC,
            clock=lambda: datetime(2026, 12, 17),  # naive on purpose
        )
