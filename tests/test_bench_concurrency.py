"""The concurrency bench's own logic (scripts/bench_concurrency): the latency profile, the statistics, the matrix,
how answers are classified and judged, and that the stub's answer reads as a Solar answer in the real adapter.
No server, database or network."""

import json
import math
import random
import threading
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import cast

import pytest

from dure_mem.config import LlmSettings
from dure_mem.domain.models import ScopeRef
from dure_mem.infra.postgres.pool import Pool
from dure_mem.infra.upstage.llm_client import SolarLlm, hmac_sha256
from dure_mem.infra.upstage.transport import HttpResponse
from scripts.bench_concurrency.combos import MATRIX, STAGE1, STAGE2, TIME_LIMIT, Combination, by_name
from scripts.bench_concurrency.latency import PROFILES, Z_95, LatencyName, LatencyProfile
from scripts.bench_concurrency.loadgen import classify
from scripts.bench_concurrency.probes import Probes
from scripts.bench_concurrency.report import RunMetrics, Verdict, decision, judge, stage_passes, work_after_504
from scripts.bench_concurrency.run import plan
from scripts.bench_concurrency.server import CountedCallSlots
from scripts.bench_concurrency.stats import median, percentile
from scripts.bench_concurrency.stub_llm import completion, request_id_of

# ---- latency


@pytest.mark.parametrize("name", ["short", "long"])
def test_profile_parameters_give_the_planned_median_and_p95(name: LatencyName) -> None:
    profile = PROFILES[name]
    assert math.exp(profile.mu) == pytest.approx(profile.median_s)
    assert math.exp(profile.mu + Z_95 * profile.sigma) == pytest.approx(profile.p95_s)


def test_profiles_are_the_ones_the_plan_fixes() -> None:
    assert PROFILES["short"] == LatencyProfile(1.5, 3.0)
    assert PROFILES["long"] == LatencyProfile(12.0, 30.0)


def test_draws_follow_the_profile() -> None:
    rng = random.Random(1)
    draws = [PROFILES["long"].draw(rng) for _ in range(20_000)]
    assert percentile(draws, 50) == pytest.approx(12.0, rel=0.03)
    assert percentile(draws, 95) == pytest.approx(30.0, rel=0.05)


@pytest.mark.parametrize(("median_s", "p95_s"), [(3.0, 3.0), (3.0, 1.0), (0.0, 1.0)])
def test_profile_needs_a_positive_median_below_p95(median_s: float, p95_s: float) -> None:
    with pytest.raises(ValueError, match="median < p95"):
        _ = LatencyProfile(median_s, p95_s)


# ---- statistics


def test_percentile_interpolates_between_ranks() -> None:
    assert percentile([4.0, 1.0, 3.0, 2.0], 50) == 2.5
    assert percentile([1.0, 2.0, 3.0, 4.0], 0) == 1.0
    assert percentile([1.0, 2.0, 3.0, 4.0], 100) == 4.0
    assert percentile([1.0, 2.0, 3.0, 4.0, 5.0], 95) == pytest.approx(4.8)


def test_percentile_of_nothing_is_nan() -> None:
    assert math.isnan(percentile([], 95))


@pytest.mark.parametrize("q", [-1.0, 100.5])
def test_percentile_refuses_q_outside_0_to_100(q: float) -> None:
    with pytest.raises(ValueError, match="between 0 and 100"):
        _ = percentile([1.0], q)


def test_median_skips_nan() -> None:
    assert median([3.0, math.nan, 1.0]) == 2.0
    assert math.isnan(median([math.nan]))


# ---- the matrix


def test_matrix_has_the_planned_combinations() -> None:
    assert len(STAGE1) == 6
    assert len(STAGE2) == 16
    assert len(TIME_LIMIT) == 1
    assert {(c.latency, c.per_key, c.threads, c.pool) for c in STAGE1} == {
        ("short", 8, 40, 10),
        ("long", 8, 40, 10),
    }
    assert {c.clients for c in STAGE1} == {20, 80, 200}
    assert {c.latency for c in STAGE2} == {"long"}
    assert {(c.per_key, c.threads, c.pool, c.clients) for c in STAGE2} == {
        (k, t, p, n) for k in (32, 128) for t in (40, 200) for p in (10, 30) for n in (80, 200)
    }
    assert TIME_LIMIT[0].time_limit_s == 5.0
    assert TIME_LIMIT[0].latency == "long"


def test_combination_names_are_unique_and_found_again() -> None:
    combos = [c for stage in MATRIX.values() for c in stage]
    assert len({c.name for c in combos}) == len(combos)
    assert all(by_name(c.name) == c for c in combos)
    assert TIME_LIMIT[0].name == "timelimit-long-k8-t40-p10-c20-tl5"


def test_by_name_refuses_an_unknown_name() -> None:
    with pytest.raises(KeyError):
        _ = by_name("stage3-short")


def test_plan_runs_repeat_major_and_caps_stage2_repeats() -> None:
    runs = plan(["stage1", "stage2", "timelimit"], repeats=3, stage2_repeats=2)
    assert len(runs) == 6 * 3 + 16 * 2 + 1 * 3
    assert [r for _, r in runs[:23]] == [1] * 23  # every combination once before any repeats
    assert all(c.stage != "stage2" for c, r in runs if r == 3)


# ---- the stub as the engine sees it


def test_stub_answer_reads_as_an_empty_extraction_and_carries_the_request_id() -> None:
    bodies: list[bytes] = []

    def transport(url: str, headers: Mapping[str, str], body: bytes, timeout: float) -> HttpResponse:
        bodies.append(body)
        return HttpResponse(200, {}, json.dumps(completion(1, len(body))).encode())

    llm = SolarLlm(LlmSettings(api_key="k", budget_usd=1.0), prompt_hmac=hmac_sha256(b"k"), transport=transport)
    claims, unclaimed, meta = llm.extract_claims(
        "bench request c7-41", previous_text=None, scope=ScopeRef("o", "personal", "p")
    )
    assert (claims, unclaimed) == ([], [])
    assert meta.output_tokens == 12
    assert request_id_of(bodies[0]) == "c7-41"


def test_request_id_of_a_body_without_one_is_empty() -> None:
    assert request_id_of(b'{"messages": []}') == ""


# ---- classifying answers


def _answer(result: dict[str, object]) -> bytes:
    return json.dumps({"jsonrpc": "2.0", "id": 1, "result": result}).encode()


@pytest.mark.parametrize(
    ("status", "body", "expected"),
    [
        (504, b'{"error": "timeout"}', ("http_504", "")),
        (500, b"", ("http_500", "")),
        (200, _answer({"structuredContent": {"llm": "ok"}, "isError": False}), ("ok", "ok")),
        (200, _answer({"structuredContent": {"llm": "llm_error"}}), ("ok", "llm_error")),
        (200, _answer({"isError": True, "structuredContent": {"error_code": "X"}}), ("tool_error", "")),
        (200, b'{"jsonrpc": "2.0", "id": 1, "error": {"code": -32603}}', ("rpc_error", "")),
        (200, b"not json", ("bad_body", "")),
        (200, b"[]", ("bad_body", "")),
        (200, _answer({"structuredContent": {}}), ("bad_body", "")),
    ],
)
def test_classify(status: int, body: bytes, expected: tuple[str, str]) -> None:
    assert classify(status, body) == expected


# ---- judging


def _metrics(**changes: float) -> RunMetrics:
    base = dict.fromkeys(RunMetrics.__dataclass_fields__, 0.0)
    return RunMetrics(**{**base, "peak_rss_mb": 200.0, "work_after_504_max_s": math.nan, **changes})


LONG = by_name("stage1-long-k8-t40-p10-c20")
SHORT = by_name("stage1-short-k8-t40-p10-c20")


def test_p95_passes_up_to_the_stub_p95_plus_one_second() -> None:
    assert judge(LONG, _metrics(p95_s=31.0)).p95_ok
    assert not judge(LONG, _metrics(p95_s=31.01)).p95_ok
    assert judge(SHORT, _metrics(p95_s=4.0)).p95_ok
    assert not judge(SHORT, _metrics(p95_s=4.01)).p95_ok


@pytest.mark.parametrize("field", ["http_500", "http_503", "other_errors"])
def test_any_server_error_fails_the_error_criterion(field: str) -> None:
    assert not judge(SHORT, _metrics(**{field: 1.0})).errors_ok


def test_an_llm_failure_or_a_504_is_not_an_error() -> None:
    assert judge(SHORT, _metrics(llm_failed=5.0, http_504=1.0, work_after_504_max_s=0.0)).errors_ok


def test_rss_passes_up_to_one_gibibyte() -> None:
    assert judge(SHORT, _metrics(peak_rss_mb=1024.0)).rss_ok
    assert not judge(SHORT, _metrics(peak_rss_mb=1024.5)).rss_ok


def test_drain_is_judged_only_when_there_was_a_504() -> None:
    assert judge(SHORT, _metrics()).drain_ok
    assert judge(SHORT, _metrics(http_504=3.0, work_after_504_max_s=10.0)).drain_ok
    assert not judge(SHORT, _metrics(http_504=3.0, work_after_504_max_s=10.5)).drain_ok


def test_work_after_504_runs_to_the_last_work_event() -> None:
    assert work_after_504({"status_200": 1.0, "tool_end": 2.0}) is None
    assert work_after_504({"status_504": 5.0, "tool_end": 17.0, "ledger_end": 17.5}) == 12.5
    # Cancelled before its tool started: nothing ran on.
    assert work_after_504({"auth_end": 0.5, "status_504": 5.0}) == 0.0


PASS = Verdict(True, True, True, True)
FAIL = Verdict(False, True, True, True)


def test_stage1_needs_every_combination() -> None:
    verdicts = dict.fromkeys(STAGE1, PASS)
    assert stage_passes("stage1", verdicts) is True
    assert stage_passes("stage1", {**verdicts, STAGE1[0]: FAIL}) is False
    assert stage_passes("stage1", {c: PASS for c in STAGE1[1:]}) is None


def test_stage2_passes_when_each_group_passes_at_one_thread_limit() -> None:
    raised_only = {c: PASS if c.threads == 200 else FAIL for c in STAGE2}
    assert stage_passes("stage2", raised_only) is True
    one_group_fails: dict[Combination, Verdict] = {
        **raised_only,
        **{c: FAIL for c in STAGE2 if (c.per_key, c.pool, c.clients) == (32, 10, 200)},
    }
    assert stage_passes("stage2", one_group_fails) is False


@pytest.mark.parametrize(
    ("stage1", "stage2", "start"),
    [
        (False, None, "stage 1 fails: build an async prototype"),
        (True, True, "stages 1 and 2 pass: 0.1 stays sync"),
        (True, False, "stage 1 passes and stage 2 degrades"),
        (None, True, "no decision"),
        (True, None, "no decision"),
    ],
)
def test_decision_rule(stage1: bool | None, stage2: bool | None, start: str) -> None:
    assert decision(stage1, stage2).startswith(start)


# ---- counted slots

NO_POOL = cast(Pool, cast(object, None))  # the slots read only the probes' gauges and event log


def test_counted_slots_count_waiters_and_holders(tmp_path: Path) -> None:
    probes = Probes(out_dir=tmp_path, db_url="", pool=NO_POOL)
    slots = CountedCallSlots(per_org=1, per_key=1, probes=probes)
    release = threading.Event()

    def hold_until_released() -> None:
        with slots.hold("o"):
            _ = release.wait(5)

    first = threading.Thread(target=hold_until_released)
    first.start()
    second = threading.Thread(target=hold_until_released)
    _wait_for(lambda: probes.slots_holding.value == 1)
    second.start()
    _wait_for(lambda: probes.slots_waiting.value == 1)
    release.set()
    first.join(5)
    second.join(5)
    assert (probes.slots_waiting.value, probes.slots_holding.value) == (0, 0)


def test_counted_slots_release_when_the_call_raises(tmp_path: Path) -> None:
    probes = Probes(out_dir=tmp_path, db_url="", pool=NO_POOL)
    slots = CountedCallSlots(per_org=1, per_key=1, probes=probes)
    with pytest.raises(RuntimeError), slots.hold("o"):
        raise RuntimeError("call failed")
    with slots.hold("o"):  # the slot came back
        assert probes.slots_holding.value == 1
    assert probes.slots_holding.value == 0


def _wait_for(condition: Callable[[], bool], timeout_s: float = 5.0) -> None:
    deadline = time.monotonic() + timeout_s
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("condition not reached")
        time.sleep(0.01)
