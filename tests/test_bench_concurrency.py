"""The concurrency bench's own logic (scripts/bench_concurrency): the latency profile, the statistics, the matrix,
how answers are classified and judged, and that the stub's answer reads as a Solar answer in the real adapter.
No server, database or network."""

import csv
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
from dure_mem.domain.models import CallerPrincipal, ScopeRef
from dure_mem.infra.postgres.pool import Pool
from dure_mem.infra.upstage.llm_client import SolarLlm, hmac_sha256
from dure_mem.infra.upstage.transport import HttpResponse
from scripts.bench_concurrency.combos import (
    ASYNC_STAGE1,
    ASYNC_STAGE2,
    ASYNC_TIME_LIMIT,
    MATRIX,
    STAGE1,
    STAGE1_RAISED,
    STAGE2,
    TIME_LIMIT,
    TIME_LIMIT_RAISED,
    TLS_ASYNC,
    TLS_SYNC,
    Combination,
    by_name,
)
from scripts.bench_concurrency.compare import rows
from scripts.bench_concurrency.cpu import CpuRecorder, core_percent
from scripts.bench_concurrency.latency import PROFILES, Z_95, LatencyName, LatencyProfile
from scripts.bench_concurrency.loadgen import classify
from scripts.bench_concurrency.probes import Probes
from scripts.bench_concurrency.report import (
    NO_EVENTS,
    RunMetrics,
    Verdict,
    call_events,
    call_row,
    decision,
    judge,
    stage1_passes_with_raise,
    stage_passes,
    work_after_504,
)
from scripts.bench_concurrency.run import plan
from scripts.bench_concurrency.server import CURRENT_CALL, BenchCall, CountedCallSlots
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


def test_plan_finishes_each_stage_before_the_next_and_caps_stage2_repeats() -> None:
    runs = plan(["stage1", "timelimit", "stage2"], repeats=3, stage2_repeats=2)
    assert len(runs) == 6 * 3 + 1 * 3 + 16 * 2
    assert [c.stage for c, _ in runs] == ["stage1"] * 18 + ["timelimit"] * 3 + ["stage2"] * 32
    # Repeat-major inside a stage: every combination once before any repeats.
    assert [r for _, r in runs[:6]] == [1] * 6
    assert {r for c, r in runs if c.stage == "stage2"} == {1, 2}


def test_stages_get_a_time_limit_queueing_cannot_reach_and_the_org_limit_equals_the_key_limit() -> None:
    for combo in (*STAGE1, *STAGE1_RAISED, *STAGE2, *ASYNC_STAGE1, *ASYNC_STAGE2, *TLS_SYNC, *TLS_ASYNC):
        assert combo.time_limit_s == 900.0
    assert all(c.per_org == c.per_key for stage in MATRIX.values() for c in stage)


def test_raised_stage1_differs_from_stage1_only_in_the_thread_limit() -> None:
    assert len(STAGE1_RAISED) == len(STAGE1)
    for base, raised in zip(STAGE1, STAGE1_RAISED, strict=True):
        assert raised.threads == 200
        assert (raised.latency, raised.per_key, raised.per_org, raised.pool, raised.clients, raised.time_limit_s) == (
            base.latency,
            base.per_key,
            base.per_org,
            base.pool,
            base.clients,
            base.time_limit_s,
        )
    assert STAGE1_RAISED[0].name == "stage1-raised-short-k8-t200-p10-c20"


def test_async_runs_cover_the_same_points_as_sync() -> None:
    assert [(c.latency, c.per_key, c.pool, c.clients) for c in ASYNC_STAGE1] == [
        (c.latency, c.per_key, c.pool, c.clients) for c in STAGE1
    ]
    assert {(c.per_key, c.pool, c.clients) for c in ASYNC_STAGE2} == {(c.per_key, c.pool, c.clients) for c in STAGE2}
    assert len(ASYNC_STAGE2) == 8
    assert all(c.stack == "async" for c in (*ASYNC_STAGE1, *ASYNC_STAGE2, *ASYNC_TIME_LIMIT, *TLS_ASYNC))
    assert all(c.stack == "sync" for stage in ("stage1", "stage1-raised", "stage2", "timelimit") for c in MATRIX[stage])
    assert ASYNC_TIME_LIMIT[0].is_time_limit_run
    assert TIME_LIMIT_RAISED[0].threads == 200
    assert TIME_LIMIT_RAISED[0].is_time_limit_run


def test_the_https_pair_is_stage1_long_at_80_clients_on_each_side() -> None:
    (sync,), (async_,) = TLS_SYNC, TLS_ASYNC
    assert (sync.tls, async_.tls) == (True, True)
    assert (sync.stack, async_.stack) == ("sync", "async")
    assert {(c.latency, c.per_key, c.pool, c.clients) for c in (sync, async_)} == {("long", 8, 10, 80)}


def test_plan_can_keep_one_thread_limit() -> None:
    runs = plan(["stage2"], repeats=3, stage2_repeats=3, threads=200)
    assert len(runs) == 8 * 3
    assert {c.threads for c, _ in runs} == {200}


def test_compare_pairs_each_point_with_its_sync_and_async_combinations() -> None:
    pairs = rows()
    assert len(pairs) == 6 + 8
    for row in pairs:
        sides = [c for c in (row.sync_40, row.sync_raised, row.async_) if c is not None]
        assert len({(c.latency, c.per_key, c.pool, c.clients) for c in sides}) == 1
        assert row.sync_raised is not None and row.sync_raised.threads == 200
        assert row.async_ is not None and row.async_.stack == "async"
    assert all(row.sync_40 is not None for row in pairs[:6])


# ---- CPU


def test_core_percent_is_cpu_seconds_over_wall_seconds_per_interval() -> None:
    samples = [(0.0, 1.0, 0.5), (1.0, 1.5, 0.75), (3.0, 3.0, 1.25)]
    assert core_percent(samples) == [75.0, 100.0]


def test_core_percent_skips_an_interval_without_time() -> None:
    assert core_percent([(1.0, 0.0, 0.0), (1.0, 1.0, 0.0)]) == []
    assert core_percent([(1.0, 0.0, 0.0)]) == []


def test_cpu_recorder_writes_cumulative_times_until_the_block_ends(tmp_path: Path) -> None:
    path = tmp_path / "cpu.csv"
    with CpuRecorder(path):
        sum(i * i for i in range(200_000))
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    assert list(rows[0]) == ["t", "user_s", "system_s"]
    assert len(rows) >= 1
    assert float(rows[-1]["user_s"]) >= float(rows[0]["user_s"]) >= 0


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


# ---- joining a call's rows


def _events(rows: list[tuple[str, float, float | None]]) -> list[dict[str, str]]:
    return [
        {"request_id": "c1-0", "event": name, "t": str(t), "value": "" if value is None else str(value)}
        for name, t, value in rows
    ]


def test_call_row_splits_total_into_slot_wait_stub_time_and_what_the_stack_adds() -> None:
    events = call_events(
        _events(
            [
                ("arrival", 100.0, None),
                ("auth_start", 100.25, None),
                ("auth_end", 100.5, None),
                ("tool_start", 101.0, None),
                ("reads_end", 101.5, None),
                ("slot_wait", 104.0, 2.5),
                ("stub_attempt", 106.0, 1.0),
                ("retry_wait", 107.0, 1.0),
                ("stub_attempt", 109.0, 2.0),
                ("slot_released", 109.0, None),
                ("ledger_end", 109.5, None),
            ]
        )
    )
    request = {
        "request_id": "c1-0",
        "start": "100.0",
        "end": "110.0",
        "http_status": "200",
        "outcome": "ok",
        "llm": "ok",
    }
    row = call_row(request, events["c1-0"], stub_service=2.75)
    assert (row.total, row.slot_wait, row.stub_time, row.retry_wait) == (10.0, 2.5, 3.0, 1.0)
    assert row.stack_added == 4.5  # total - slot wait - stub time, as the plan defines it
    assert (row.auth_wait, row.to_tool, row.reads, row.ledger) == (0.25, 0.5, 0.5, 0.5)
    assert row.stub_service == 2.75


def test_a_call_that_never_reached_the_tool_is_all_stack_time() -> None:
    request = {
        "request_id": "c2-0",
        "start": "1.0",
        "end": "6.0",
        "http_status": "504",
        "outcome": "http_504",
        "llm": "",
    }
    row = call_row(request, NO_EVENTS, stub_service=0.0)
    assert (row.slot_wait, row.stub_time, row.stack_added) == (0.0, 0.0, 5.0)
    assert math.isnan(row.to_tool)


def test_work_after_504_runs_to_the_last_work_event() -> None:
    assert work_after_504({"status_200": 1.0, "tool_end": 2.0}) is None
    assert work_after_504({"status_504": 5.0, "tool_end": 17.0, "ledger_end": 17.5}) == 12.5
    # Cancelled before its tool started: nothing ran on.
    assert work_after_504({"auth_end": 0.5, "status_504": 5.0}) == 0.0


# ---- judging


def _metrics(**changes: float) -> RunMetrics:
    base = dict.fromkeys(RunMetrics.__dataclass_fields__, 0.0)
    return RunMetrics(**{**base, "peak_rss_mb": 200.0, "work_after_504_max_s": math.nan, **changes})


LONG = by_name("stage1-long-k8-t40-p10-c20")
TIME_LIMIT_RUN = TIME_LIMIT[0]


def test_the_stack_may_add_up_to_one_second_at_p95() -> None:
    assert judge(LONG, _metrics(stack_p95_s=1.0)).stack_ok
    assert not judge(LONG, _metrics(stack_p95_s=1.01)).stack_ok


def test_slot_wait_and_stub_time_are_not_judged() -> None:
    assert judge(LONG, _metrics(slot_wait_p95_s=300.0, stub_p95_s=60.0, total_p95_s=360.0)).passed


@pytest.mark.parametrize("field", ["http_500", "http_503", "other_errors"])
def test_any_server_error_fails_the_error_criterion(field: str) -> None:
    assert judge(LONG, _metrics(**{field: 1.0})).errors_ok is False


def test_a_504_fails_a_stage_combination_on_its_own_criterion() -> None:
    verdict = judge(LONG, _metrics(http_504=1.0, work_after_504_max_s=0.0))
    assert (verdict.errors_ok, verdict.no_504_ok, verdict.passed) == (True, False, False)


def test_an_llm_failure_is_an_answer() -> None:
    assert judge(LONG, _metrics(llm_failed=5.0)).passed


def test_rss_passes_up_to_one_gibibyte() -> None:
    assert judge(LONG, _metrics(peak_rss_mb=1024.0)).rss_ok
    assert not judge(LONG, _metrics(peak_rss_mb=1024.5)).rss_ok


def test_the_async_time_limit_run_is_judged_by_the_same_rule() -> None:
    verdict = judge(ASYNC_TIME_LIMIT[0], _metrics(http_504=30.0, work_after_504_max_s=0.0, stack_p95_s=5.0))
    assert (verdict.back_to_idle_ok, verdict.stack_ok, verdict.passed) == (True, None, True)


def test_the_time_limit_run_is_judged_on_work_after_its_504s_only() -> None:
    assert judge(TIME_LIMIT_RUN, _metrics(http_504=30.0, work_after_504_max_s=10.0, stack_p95_s=5.0)).passed
    late = judge(TIME_LIMIT_RUN, _metrics(http_504=30.0, work_after_504_max_s=10.5))
    assert (late.back_to_idle_ok, late.stack_ok, late.passed) == (False, None, False)


PASS = Verdict(True, True, True, True)
FAIL = Verdict(stack_ok=False, errors_ok=True, no_504_ok=True, rss_ok=True)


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


def test_stage1_with_the_raise_passes_when_each_combination_passes_at_one_thread_limit() -> None:
    base_fails = {**dict.fromkeys(STAGE1, FAIL), **dict.fromkeys(STAGE1_RAISED, PASS)}
    assert stage1_passes_with_raise(base_fails) is True
    both_fail_once = {**base_fails, STAGE1_RAISED[2]: FAIL}
    assert stage1_passes_with_raise(both_fail_once) is False
    assert stage1_passes_with_raise(dict.fromkeys(STAGE1, PASS)) is None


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


def test_counted_slots_record_how_long_a_call_waited(tmp_path: Path) -> None:
    probes = Probes(out_dir=tmp_path, db_url="", pool=NO_POOL)
    slots = CountedCallSlots(per_org=1, per_key=1, probes=probes)
    token = CURRENT_CALL.set(BenchCall("c3-0", cast(CallerPrincipal, cast(object, None))))
    try:
        with slots.hold("o"):
            pass
    finally:
        CURRENT_CALL.reset(token)
    names = [(rid, event) for rid, event, _, _ in probes.events.drain()]
    assert names == [("c3-0", "slot_wait"), ("c3-0", "slot_acquired"), ("c3-0", "slot_released")]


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
