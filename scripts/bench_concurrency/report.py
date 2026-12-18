"""Reads the runs, joins each call's rows from the load generator, the server and the stub by request id, reports
each combination as the median of its repeats, judges it against the pass criteria for its stage, and applies the
decision rule of issue #69 to the stages.

Each call's latency is split into the time it waited for a CallSlots slot, the time in the stub call (from send to
answer, as the engine sees it, summed over its attempts), and the rest: the time the stack adds. Slot wait is the
intended back-pressure, the same for sync and async, so it is reported but not judged.

    uv run python -m scripts.bench_concurrency.report --bench-dir /tmp/bench > results.md
"""

import argparse
import csv
import json
import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import astuple, dataclass, fields
from pathlib import Path

from scripts.bench_concurrency.combos import MATRIX, STAGE1, STAGE1_RAISED, Combination, Stage
from scripts.bench_concurrency.cpu import core_percent
from scripts.bench_concurrency.stats import median, percentile

# The pass criteria. Stages 1 and 2:
STACK_P95_LIMIT_S = 1.0
RSS_LIMIT_BYTES = 1024**3
# The time-limit run:
BACK_TO_IDLE_LIMIT_S = 10.0

# Events whose value is a duration, summed per call.
DURATION_EVENTS = ("slot_wait", "stub_attempt", "retry_wait")
# The events of work a call holds a thread, a slot or a connection for.
WORK_EVENTS = ("auth_end", "reads_end", "slot_released", "tool_end", "ledger_end")


@dataclass(frozen=True)
class CallRow:
    """One call, joined across the three logs. Durations in seconds; a phase the call never reached is NaN."""

    request_id: str
    start: float
    total: float
    http_status: int
    outcome: str
    llm: str
    slot_wait: float
    stub_time: float  # engine side, summed over attempts
    retry_wait: float  # waits after 429s; 0 when the stub sends none
    stack_added: float  # total - slot_wait - stub_time
    stub_service: float  # stub side, summed over attempts
    auth_wait: float  # arrival to the token check starting in its worker thread
    to_tool: float  # token check end to the tool starting in its worker thread
    reads: float
    ledger: float  # slot release to ledger row committed


@dataclass(frozen=True)
class RunMetrics:
    calls: float
    throughput: float
    total_p50_s: float
    total_p95_s: float
    total_p99_s: float
    stack_p50_s: float
    stack_p95_s: float
    stack_p99_s: float
    slot_wait_p50_s: float
    slot_wait_p95_s: float
    stub_p50_s: float
    stub_p95_s: float
    ok: float
    llm_failed: float
    http_500: float
    http_503: float
    http_504: float
    other_errors: float
    peak_threads: float
    peak_rss_mb: float
    pool_waiting_p95: float
    slots_waiting_p95: float
    threads_waiting_p95: float
    loop_lag_p95_ms: float
    pg_connections_max: float
    auth_wait_p50_s: float
    auth_wait_p95_s: float
    to_tool_p50_s: float
    to_tool_p95_s: float
    reads_p50_s: float
    ledger_p50_s: float
    work_after_504_max_s: float
    work_after_504_p95_s: float
    stub_after_504: float
    ledger_after_504: float
    drain_after_load_s: float
    # Percent of one core per second, and CPU seconds, inside the measured window. NaN where it was not recorded.
    server_cpu_p50_pct: float
    server_cpu_p95_pct: float
    server_cpu_max_pct: float
    server_user_s: float
    server_sys_s: float
    stub_cpu_p95_pct: float
    stub_cpu_max_pct: float
    loadgen_cpu_p95_pct: float
    loadgen_cpu_max_pct: float
    # The loop hooks (loop_hooks.py): worker-thread hand-offs inside the measured window and over the whole run,
    # event-loop callbacks of 50 ms or longer over the whole run, and the loop lag's spread.
    to_thread_in_window: float
    to_thread_total: float
    executor_total: float
    slow_callbacks: float
    slowest_callback_ms: float
    loop_lag_p50_ms: float
    loop_lag_max_ms: float


@dataclass(frozen=True)
class Verdict:
    """Each criterion: True (pass), False (fail) or None (not judged in this stage)."""

    stack_ok: bool | None = None
    errors_ok: bool | None = None
    no_504_ok: bool | None = None
    rss_ok: bool | None = None
    back_to_idle_ok: bool | None = None

    @property
    def passed(self) -> bool:
        return all(v is not False for v in astuple(self))


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as file:
        return list(csv.DictReader(file))


def _in(t: float, start: float, end: float) -> bool:
    return start <= t < end


@dataclass
class CallEvents:
    times: dict[str, float]  # each event's last time
    durations: dict[str, float]  # summed values of the duration events


NO_EVENTS = CallEvents({}, {})


def call_events(events: Iterable[Mapping[str, str]]) -> dict[str, CallEvents]:
    by_request: dict[str, CallEvents] = {}
    for event in events:
        call = by_request.setdefault(event["request_id"], CallEvents({}, defaultdict(float)))
        name = event["event"]
        call.times[name] = float(event["t"])
        if name in DURATION_EVENTS and event.get("value"):
            call.durations[name] += float(event["value"])
    return by_request


def _span(times: Mapping[str, float], start: str, end: str) -> float:
    return times[end] - times[start] if start in times and end in times else math.nan


def call_row(request: Mapping[str, str], events: CallEvents, stub_service: float) -> CallRow:
    start, end = float(request["start"]), float(request["end"])
    total = end - start
    slot_wait = events.durations.get("slot_wait", 0.0)
    stub_time = events.durations.get("stub_attempt", 0.0)
    return CallRow(
        request_id=request["request_id"],
        start=start,
        total=total,
        http_status=int(request["http_status"]),
        outcome=request["outcome"],
        llm=request["llm"],
        slot_wait=slot_wait,
        stub_time=stub_time,
        retry_wait=events.durations.get("retry_wait", 0.0),
        stack_added=total - slot_wait - stub_time,
        stub_service=stub_service,
        auth_wait=_span(events.times, "arrival", "auth_start"),
        to_tool=_span(events.times, "auth_end", "tool_start"),
        reads=_span(events.times, "tool_start", "reads_end"),
        ledger=_span(events.times, "slot_released", "ledger_end"),
    )


def work_after_504(times: Mapping[str, float]) -> float | None:
    """How long a call's work went on after its 504; None when it got no 504."""
    answered = times.get("status_504")
    if answered is None:
        return None
    last = max((times[e] for e in WORK_EVENTS if e in times), default=answered)
    return max(0.0, last - answered)


@dataclass(frozen=True)
class RunData:
    rows: list[CallRow]
    events: dict[str, CallEvents]
    stub: list[dict[str, str]]
    samples: list[dict[str, str]]  # inside the measured window
    all_samples: list[dict[str, str]]
    lags_ms: list[float]
    window: tuple[float, float]
    drain_after_load_s: float
    stub_cpu: list[tuple[float, float, float]]
    loadgen_cpu: list[tuple[float, float, float]]


def _cpu_rows(rows: Iterable[Mapping[str, str]], user: str, system: str) -> list[tuple[float, float, float]]:
    """(t, user_s, system_s) of the rows that record CPU time; runs from before it was recorded have none."""
    return [(float(r["t"]), float(r[user]), float(r[system])) for r in rows if r.get(user)]


def _in_window(
    cpu: Sequence[tuple[float, float, float]], window: tuple[float, float]
) -> list[tuple[float, float, float]]:
    return [c for c in cpu if _in(c[0], *window)]


def load_run(run: Path) -> RunData:
    meta = json.loads((run / "loadgen.json").read_text(encoding="utf-8"))
    record = json.loads((run / "run.json").read_text(encoding="utf-8"))
    start, end = float(meta["warm_end"]), float(meta["measure_end"])
    requests = [r for r in _read_csv(run / "requests.csv") if _in(float(r["start"]), start, end)]
    events = call_events(_read_csv(run / "events.csv"))
    stub = _read_csv(run / "stub.csv")
    service: dict[str, float] = defaultdict(float)
    for s in stub:
        service[s["request_id"]] += float(s["end"]) - float(s["start"])
    rows = [call_row(r, events.get(r["request_id"], NO_EVENTS), service.get(r["request_id"], 0.0)) for r in requests]
    all_samples = _read_csv(run / "samples.csv")
    drained_at = record["drained_at"]
    return RunData(
        rows=rows,
        events=events,
        stub=stub,
        samples=[s for s in all_samples if _in(float(s["t"]), start, end)],
        all_samples=all_samples,
        lags_ms=[float(r["lag_ms"]) for r in _read_csv(run / "loop_lag.csv") if _in(float(r["t"]), start, end)],
        window=(start, end),
        drain_after_load_s=math.nan if drained_at is None else drained_at - float(meta["finished"]),
        stub_cpu=_cpu_rows(_read_csv(run / "stub_cpu.csv"), "user_s", "system_s"),
        loadgen_cpu=_cpu_rows(_read_csv(run / "loadgen_cpu.csv"), "user_s", "system_s"),
    )


def write_call_rows(rows: Sequence[CallRow], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(f.name for f in fields(CallRow))
        writer.writerows(astuple(r) for r in rows)


def _p(values: Iterable[float], q: float) -> float:
    return percentile([v for v in values if not math.isnan(v)], q)


@dataclass(frozen=True)
class After504:
    work_max_s: float
    work_p95_s: float
    stub_after: int
    ledger_after: int


def after_504(data: RunData) -> After504:
    answered: dict[str, float] = {}
    for row in data.rows:
        t504 = data.events.get(row.request_id, NO_EVENTS).times.get("status_504")
        if t504 is not None:
            answered[row.request_id] = t504
    after = [a for i in answered if (a := work_after_504(data.events[i].times)) is not None]
    # Answered after the 504: the engine kept waiting for it. A call the engine hung up on is logged 499 instead.
    stub_after = sum(
        1
        for s in data.stub
        if s["status"] == "200" and s["request_id"] in answered and float(s["end"]) > answered[s["request_id"]]
    )
    ledger_after = sum(1 for i, t504 in answered.items() if data.events[i].times.get("ledger_end", 0.0) > t504)
    return After504(max(after, default=math.nan), _p(after, 95), stub_after, ledger_after)


def run_metrics(data: RunData) -> RunMetrics:
    rows = data.rows
    outcomes = [r.outcome for r in rows]
    known = {"ok", "http_500", "http_503", "http_504"}
    tail = after_504(data)

    def column(name: str, samples: Sequence[Mapping[str, str]] = data.samples) -> list[float]:
        return [float(s[name]) for s in samples]

    reached_slot = [r for r in rows if r.stub_time > 0 or r.slot_wait > 0]
    server_cpu = _in_window(_cpu_rows(data.samples, "cpu_user_s", "cpu_sys_s"), data.window)
    server_pct = core_percent(server_cpu)
    stub_pct = core_percent(_in_window(data.stub_cpu, data.window))
    loadgen_pct = core_percent(_in_window(data.loadgen_cpu, data.window))

    def counter(name: str, samples: Sequence[Mapping[str, str]]) -> float:
        values = [float(s[name]) for s in samples if s.get(name)]
        return values[-1] - values[0] if len(values) > 1 else math.nan

    def total(name: str) -> float:
        values = [float(s[name]) for s in data.all_samples if s.get(name)]
        return values[-1] if values else math.nan

    def spent(index: int) -> float:
        return server_cpu[-1][index] - server_cpu[0][index] if len(server_cpu) > 1 else math.nan

    return RunMetrics(
        calls=len(rows),
        throughput=len(rows) / (data.window[1] - data.window[0]),
        total_p50_s=_p((r.total for r in rows), 50),
        total_p95_s=_p((r.total for r in rows), 95),
        total_p99_s=_p((r.total for r in rows), 99),
        stack_p50_s=_p((r.stack_added for r in rows), 50),
        stack_p95_s=_p((r.stack_added for r in rows), 95),
        stack_p99_s=_p((r.stack_added for r in rows), 99),
        slot_wait_p50_s=_p((r.slot_wait for r in reached_slot), 50),
        slot_wait_p95_s=_p((r.slot_wait for r in reached_slot), 95),
        stub_p50_s=_p((r.stub_time for r in reached_slot), 50),
        stub_p95_s=_p((r.stub_time for r in reached_slot), 95),
        ok=outcomes.count("ok"),
        llm_failed=sum(1 for r in rows if r.outcome == "ok" and r.llm != "ok"),
        http_500=outcomes.count("http_500"),
        http_503=outcomes.count("http_503"),
        http_504=outcomes.count("http_504"),
        other_errors=sum(1 for o in outcomes if o not in known),
        peak_threads=max(column("os_threads", data.all_samples), default=math.nan),
        peak_rss_mb=max(column("max_rss_bytes", data.all_samples), default=math.nan) / 1024**2,
        pool_waiting_p95=_p(column("pool_waiting"), 95),
        slots_waiting_p95=_p(column("slots_waiting"), 95),
        threads_waiting_p95=_p(column("limiter_waiting"), 95),
        loop_lag_p95_ms=_p(data.lags_ms, 95),
        pg_connections_max=max(column("pg_total"), default=math.nan),
        auth_wait_p50_s=_p((r.auth_wait for r in rows), 50),
        auth_wait_p95_s=_p((r.auth_wait for r in rows), 95),
        to_tool_p50_s=_p((r.to_tool for r in rows), 50),
        to_tool_p95_s=_p((r.to_tool for r in rows), 95),
        reads_p50_s=_p((r.reads for r in rows), 50),
        ledger_p50_s=_p((r.ledger for r in rows), 50),
        work_after_504_max_s=tail.work_max_s,
        work_after_504_p95_s=tail.work_p95_s,
        stub_after_504=tail.stub_after,
        ledger_after_504=tail.ledger_after,
        drain_after_load_s=data.drain_after_load_s,
        server_cpu_p50_pct=_p(server_pct, 50),
        server_cpu_p95_pct=_p(server_pct, 95),
        server_cpu_max_pct=max(server_pct, default=math.nan),
        server_user_s=spent(1),
        server_sys_s=spent(2),
        stub_cpu_p95_pct=_p(stub_pct, 95),
        stub_cpu_max_pct=max(stub_pct, default=math.nan),
        loadgen_cpu_p95_pct=_p(loadgen_pct, 95),
        loadgen_cpu_max_pct=max(loadgen_pct, default=math.nan),
        to_thread_in_window=counter("to_thread_calls", data.samples),
        to_thread_total=total("to_thread_calls"),
        executor_total=total("executor_calls"),
        slow_callbacks=total("slow_callbacks"),
        slowest_callback_ms=total("slowest_callback_ms"),
        loop_lag_p50_ms=_p(data.lags_ms, 50),
        loop_lag_max_ms=max(data.lags_ms, default=math.nan),
    )


def median_metrics(runs: Sequence[RunMetrics]) -> RunMetrics:
    return RunMetrics(**{f.name: median([getattr(r, f.name) for r in runs]) for f in fields(RunMetrics)})


def judge(combo: Combination, m: RunMetrics) -> Verdict:
    """Stages 1 and 2: the time the stack adds, errors, 504s and memory. Every failed answer other than a 504
    counts with the 500s and 503s; an LLM failure is an answer (queued for judging), not an error. The time-limit
    run: every call's work ends within 10 s of its 504."""
    if combo.is_time_limit_run:
        return Verdict(back_to_idle_ok=m.http_504 == 0 or m.work_after_504_max_s <= BACK_TO_IDLE_LIMIT_S)
    return Verdict(
        stack_ok=m.stack_p95_s <= STACK_P95_LIMIT_S,
        errors_ok=m.http_500 == 0 and m.http_503 == 0 and m.other_errors == 0,
        no_504_ok=m.http_504 == 0,
        rss_ok=m.peak_rss_mb * 1024**2 <= RSS_LIMIT_BYTES,
    )


def stage_passes(stage: Stage, verdicts: Mapping[Combination, Verdict]) -> bool | None:
    """Stage 1 passes when every combination does. Stage 2 passes when each (per-key, pool, clients) group passes
    at one of its thread limits: the thread limit may be raised where needed. None when a combination has no run."""
    combos = MATRIX[stage]
    if any(c not in verdicts for c in combos):
        return None
    if stage != "stage2":
        return all(verdicts[c].passed for c in combos)
    groups: dict[tuple[int, int, int], list[bool]] = defaultdict(list)
    for c in combos:
        groups[(c.per_key, c.pool, c.clients)].append(verdicts[c].passed)
    return all(any(group) for group in groups.values())


def stage1_passes_with_raise(verdicts: Mapping[Combination, Verdict]) -> bool | None:
    """Stage 1 with the thread limit raised where needed: each stage 1 combination passes at 40 threads or at the
    raised limit. None when a combination has no run at either."""
    pairs = list(zip(STAGE1, STAGE1_RAISED, strict=True))
    if any(base not in verdicts or raised not in verdicts for base, raised in pairs):
        return None
    return all(verdicts[base].passed or verdicts[raised].passed for base, raised in pairs)


def decision(stage1: bool | None, stage2: bool | None) -> str:
    if stage1 is None:
        return "no decision: stage 1 is incomplete"
    if not stage1:
        return "stage 1 fails: build an async prototype of the same path in the bench folder and compare"
    if stage2 is None:
        return "no decision: stage 1 passes, stage 2 is incomplete"
    if stage2:
        return "stages 1 and 2 pass: 0.1 stays sync, and the thread limit becomes a setting"
    return "stage 1 passes and stage 2 degrades: 0.1 stays sync, and async is a precondition for another LLM"


def load(bench_dir: Path) -> dict[Combination, list[RunMetrics]]:
    """Every completed run's metrics; also writes each run's joined per-call rows to its calls.csv."""
    found: dict[Combination, list[RunMetrics]] = {}
    for combos in MATRIX.values():
        for combo in combos:
            runs = [r for r in sorted((bench_dir / "runs" / combo.name).glob("r[0-9]")) if (r / "run.json").exists()]
            for run in runs:
                data = load_run(run)
                write_call_rows(data.rows, run / "calls.csv")
                found.setdefault(combo, []).append(run_metrics(data))
    return found


def fmt(value: float, digits: int = 1) -> str:
    return "-" if math.isnan(value) else f"{value:.{digits}f}"


def mark(ok: bool | None) -> str:
    return "n/a" if ok is None else ("pass" if ok else "FAIL")


def table(header: Sequence[str], rows: Iterable[Sequence[str]]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header), *("| " + " | ".join(r) + " |" for r in rows)]


def render(found: Mapping[Combination, list[RunMetrics]], note: str = "") -> str:
    medians = {combo: median_metrics(runs) for combo, runs in found.items()}
    verdicts = {combo: judge(combo, m) for combo, m in medians.items()}
    lines = ["## Latency split (median of repeats, seconds)", ""]
    lines += table(
        ["combination", "runs", "calls/s", "total p50", "p95", "p99", "stack adds p50", "p95", "p99",
         "slot wait p50", "p95", "stub p50", "p95"],
        ([c.name, str(len(found[c])), fmt(m.throughput, 2), fmt(m.total_p50_s), fmt(m.total_p95_s),
          fmt(m.total_p99_s), fmt(m.stack_p50_s, 3), fmt(m.stack_p95_s, 3), fmt(m.stack_p99_s, 3),
          fmt(m.slot_wait_p50_s), fmt(m.slot_wait_p95_s), fmt(m.stub_p50_s), fmt(m.stub_p95_s)]
         for c, m in medians.items()),
    )  # fmt: skip
    lines += ["", "## Answers and resources (median of repeats)", ""]
    lines += table(
        ["combination", "calls", "ok", "LLM failed", "500", "503", "504", "other", "peak threads", "peak RSS MB",
         "pool waiters p95", "slot waiters p95", "thread waiters p95", "loop lag p95 ms", "pg conns max"],
        ([c.name, fmt(m.calls, 0), fmt(m.ok, 0), fmt(m.llm_failed, 0), fmt(m.http_500, 0), fmt(m.http_503, 0),
          fmt(m.http_504, 0), fmt(m.other_errors, 0), fmt(m.peak_threads, 0), fmt(m.peak_rss_mb, 0),
          fmt(m.pool_waiting_p95, 0), fmt(m.slots_waiting_p95, 0), fmt(m.threads_waiting_p95, 0),
          fmt(m.loop_lag_p95_ms), fmt(m.pg_connections_max, 0)]
         for c, m in medians.items()),
    )  # fmt: skip
    lines += ["", "## Where the stack's time went (median of repeats, seconds)", ""]
    lines += table(
        ["combination", "token check waits for a thread p50", "p95", "token check end to tool start p50", "p95",
         "3 reads p50", "ledger write p50"],
        ([c.name, fmt(m.auth_wait_p50_s, 3), fmt(m.auth_wait_p95_s, 3), fmt(m.to_tool_p50_s, 3),
          fmt(m.to_tool_p95_s, 3), fmt(m.reads_p50_s, 3), fmt(m.ledger_p50_s, 3)]
         for c, m in medians.items()),
    )  # fmt: skip
    lines += ["", "## CPU (median of repeats; percent of one core, per second, inside the measured window)", ""]
    lines += table(
        ["combination", "server p50 %", "p95 %", "max %", "server user s", "server system s", "stub p95 %",
         "stub max %", "load generator p95 %", "load generator max %"],
        ([c.name, fmt(m.server_cpu_p50_pct, 0), fmt(m.server_cpu_p95_pct, 0), fmt(m.server_cpu_max_pct, 0),
          fmt(m.server_user_s), fmt(m.server_sys_s), fmt(m.stub_cpu_p95_pct, 0), fmt(m.stub_cpu_max_pct, 0),
          fmt(m.loadgen_cpu_p95_pct, 0), fmt(m.loadgen_cpu_max_pct, 0)]
         for c, m in medians.items()),
    )  # fmt: skip
    lines += _side_by_side(medians, verdicts)
    tails = [(c, m) for c, m in medians.items() if m.http_504 > 0]
    if tails:
        lines += ["", "## After a 504 (median of repeats)", ""]
        lines += table(
            ["combination", "504s", "work after its 504 max s", "p95 s", "stub calls ending after their 504",
             "ledger rows committed after their 504", "drain after the load stopped s"],
            ([c.name, fmt(m.http_504, 0), fmt(m.work_after_504_max_s), fmt(m.work_after_504_p95_s),
              fmt(m.stub_after_504, 0), fmt(m.ledger_after_504, 0), fmt(m.drain_after_load_s)]
             for c, m in tails),
        )  # fmt: skip
    lines += ["", "## Pass criteria", ""]
    lines += table(
        ["combination", "stack adds p95 <= 1 s", "no 500/503/other", "no 504", "RSS <= 1 GB",
         "work ends <= 10 s after its 504", "result"],
        ([c.name, mark(v.stack_ok), mark(v.errors_ok), mark(v.no_504_ok), mark(v.rss_ok),
          mark(v.back_to_idle_ok), f"**{mark(v.passed)}**"]
         for c, v in verdicts.items()),
    )  # fmt: skip
    stage1, stage2 = stage_passes("stage1", verdicts), stage_passes("stage2", verdicts)
    lines += [
        "",
        "## Decision",
        "",
        f"- stage 1: {stage_text(stage1)}",
        f"- stage 2: {stage_text(stage2)}",
        f"- time-limit run: {stage_text(stage_passes('timelimit', verdicts))}",
        f"- decision rule: {decision(stage1, stage2)}",
    ]
    raised = stage1_passes_with_raise(verdicts)
    if raised is not None:
        lines += [
            f"- stage 1 with the thread limit raised where needed: {stage_text(raised)}",
            f"- decision rule with the raise covering stage 1: {decision(raised, stage2)}",
        ]
    if note:
        lines.append(f"- {note}")
    return "\n".join(lines) + "\n"


def _side_by_side(medians: Mapping[Combination, RunMetrics], verdicts: Mapping[Combination, Verdict]) -> list[str]:
    """Stage 1 at 40 threads and at the raised limit, one row per combination."""
    pairs = [(b, r) for b, r in zip(STAGE1, STAGE1_RAISED, strict=True) if b in medians and r in medians]
    if not pairs:
        return []

    def cells(c: Combination) -> list[str]:
        m, v = medians[c], verdicts[c]
        return [fmt(m.stack_p95_s, 3), fmt(m.slot_wait_p95_s), fmt(m.total_p95_s), fmt(m.throughput, 2),
                fmt(m.threads_waiting_p95, 0), fmt(m.peak_threads, 0), fmt(m.peak_rss_mb, 0),
                fmt(m.server_cpu_p95_pct, 0), mark(v.passed)]  # fmt: skip

    header = ["stack adds p95 s", "slot wait p95 s", "total p95 s", "calls/s", "thread waiters p95", "peak threads",
              "peak RSS MB", "server CPU p95 %", "result"]  # fmt: skip
    return [
        "",
        f"## Stage 1 at {STAGE1[0].threads} and {STAGE1_RAISED[0].threads} threads (median of repeats)",
        "",
        *table(
            [
                "latency, clients",
                *(f"{h} @{STAGE1[0].threads}" for h in header),
                *(f"{h} @{STAGE1_RAISED[0].threads}" for h in header),
            ],
            ([f"{b.latency}, {b.clients}", *cells(b), *cells(r)] for b, r in pairs),
        ),
    ]


def stage_text(result: bool | None) -> str:
    return "incomplete" if result is None else mark(result)


def write_runs_csv(found: Mapping[Combination, list[RunMetrics]], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["combination", "run", *(f.name for f in fields(RunMetrics))])
        for combo, runs in found.items():
            for index, m in enumerate(runs, 1):
                writer.writerow([combo.name, index, *astuple(m)])


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="bench-report", description=__doc__)
    parser.add_argument("--bench-dir", type=Path, required=True)
    parser.add_argument("--note", default="", help="a line added under the decision, such as the repeats run")
    args = parser.parse_args(argv)
    found = load(args.bench_dir)
    write_runs_csv(found, args.bench_dir / "runs.csv")
    print(render(found, args.note), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
