"""Reads the runs, reports each combination as the median of its repeats, judges it against the pass criteria fixed
in issue #69, and applies the decision rule to the stages.

    uv run python -m scripts.bench_concurrency.report --bench-dir /tmp/bench > results.md
"""

import argparse
import csv
import json
import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, fields
from pathlib import Path

from scripts.bench_concurrency.combos import MATRIX, Combination, Stage
from scripts.bench_concurrency.latency import PROFILES
from scripts.bench_concurrency.stats import median, percentile

# The pass criteria, as fixed in the issue before any run.
P95_MARGIN_S = 1.0
RSS_LIMIT_BYTES = 1024**3
DRAIN_LIMIT_S = 10.0

WORK_EVENTS = ("auth_end", "reads_end", "slot_released", "tool_end", "ledger_end")
# (name, from event, to event): where a call's time went.
PHASES = (
    ("auth_wait", "arrival", "auth_start"),
    ("to_tool", "auth_end", "tool_start"),
    ("reads", "tool_start", "reads_end"),
    ("slot_wait", "reads_end", "slot_acquired"),
    ("llm", "slot_acquired", "slot_released"),
    ("ledger", "slot_released", "ledger_end"),
)


@dataclass(frozen=True)
class RunMetrics:
    calls: float
    throughput: float
    p50_s: float
    p95_s: float
    p99_s: float
    ok: float
    llm_failed: float
    http_500: float
    http_503: float
    http_504: float
    other_errors: float
    stub_p95_s: float
    peak_threads: float
    peak_rss_mb: float
    pool_waiting_p95: float
    slots_waiting_p95: float
    threads_waiting_p95: float
    loop_lag_p95_ms: float
    pg_connections_max: float
    auth_wait_p50_s: float
    to_tool_p50_s: float
    reads_p50_s: float
    slot_wait_p50_s: float
    llm_p50_s: float
    ledger_p50_s: float
    work_after_504_max_s: float
    work_after_504_p95_s: float
    stub_after_504: float
    ledger_after_504: float
    drain_after_load_s: float


@dataclass(frozen=True)
class Verdict:
    p95_ok: bool
    errors_ok: bool
    rss_ok: bool
    drain_ok: bool

    @property
    def passed(self) -> bool:
        return self.p95_ok and self.errors_ok and self.rss_ok and self.drain_ok


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as file:
        return list(csv.DictReader(file))


def _in(t: float, start: float, end: float) -> bool:
    return start <= t < end


def phase_times(events: Iterable[Mapping[str, str]]) -> dict[str, dict[str, float]]:
    """Each request's events by name; a repeated event keeps its last time."""
    by_request: dict[str, dict[str, float]] = defaultdict(dict)
    for event in events:
        by_request[event["request_id"]][event["event"]] = float(event["t"])
    return by_request


def work_after_504(times: Mapping[str, float]) -> float | None:
    """How long a request's work went on after its 504; None when it got no 504."""
    answered = times.get("status_504")
    if answered is None:
        return None
    last = max((times[e] for e in WORK_EVENTS if e in times), default=answered)
    return max(0.0, last - answered)


def _phase_p50(start: str, end: str, measured: Iterable[Mapping[str, float]]) -> float:
    return median([t[end] - t[start] for t in measured if start in t and end in t])


def run_metrics(run: Path) -> RunMetrics:
    meta = json.loads((run / "loadgen.json").read_text(encoding="utf-8"))
    record = json.loads((run / "run.json").read_text(encoding="utf-8"))
    start, end = float(meta["warm_end"]), float(meta["measure_end"])
    requests = [r for r in _read_csv(run / "requests.csv") if _in(float(r["start"]), start, end)]
    latencies = [float(r["end"]) - float(r["start"]) for r in requests]
    outcomes = [r["outcome"] for r in requests]
    samples = _read_csv(run / "samples.csv")
    window = [s for s in samples if _in(float(s["t"]), start, end)]
    lags = [float(r["lag_ms"]) for r in _read_csv(run / "loop_lag.csv") if _in(float(r["t"]), start, end)]
    stub = _read_csv(run / "stub.csv")
    stub_answers = [float(s["end"]) - float(s["start"]) for s in stub if s["status"] == "200"]
    stub_answers_in = [
        float(s["end"]) - float(s["start"]) for s in stub if s["status"] == "200" and _in(float(s["start"]), start, end)
    ]
    times = phase_times(_read_csv(run / "events.csv"))
    measured_ids = {r["request_id"] for r in requests}
    measured_times = [times[i] for i in measured_ids if i in times]
    after = [a for i in measured_ids if (a := work_after_504(times.get(i, {}))) is not None]
    answered_504 = {i: times[i]["status_504"] for i in measured_ids if "status_504" in times.get(i, {})}
    stub_after = sum(
        1 for s in stub if s["request_id"] in answered_504 and float(s["end"]) > answered_504[s["request_id"]]
    )
    ledger_after = sum(1 for i, t504 in answered_504.items() if times[i].get("ledger_end", 0.0) > t504)
    drained_at = record["drained_at"]
    known = {"ok", "http_500", "http_503", "http_504"}

    def column(name: str) -> list[float]:
        return [float(s[name]) for s in window]

    return RunMetrics(
        calls=len(requests),
        throughput=len(requests) / (end - start),
        p50_s=percentile(latencies, 50),
        p95_s=percentile(latencies, 95),
        p99_s=percentile(latencies, 99),
        ok=outcomes.count("ok"),
        llm_failed=sum(1 for r in requests if r["outcome"] == "ok" and r["llm"] != "ok"),
        http_500=outcomes.count("http_500"),
        http_503=outcomes.count("http_503"),
        http_504=outcomes.count("http_504"),
        other_errors=sum(1 for o in outcomes if o not in known),
        stub_p95_s=percentile(stub_answers_in or stub_answers, 95),
        peak_threads=max((float(s["os_threads"]) for s in samples), default=math.nan),
        peak_rss_mb=max((float(s["max_rss_bytes"]) for s in samples), default=math.nan) / 1024**2,
        pool_waiting_p95=percentile(column("pool_waiting"), 95),
        slots_waiting_p95=percentile(column("slots_waiting"), 95),
        threads_waiting_p95=percentile(column("limiter_waiting"), 95),
        loop_lag_p95_ms=percentile(lags, 95),
        pg_connections_max=max(column("pg_total"), default=math.nan),
        **{f"{name}_p50_s": _phase_p50(a, b, measured_times) for name, a, b in PHASES},
        work_after_504_max_s=max(after, default=math.nan),
        work_after_504_p95_s=percentile(after, 95),
        stub_after_504=stub_after,
        ledger_after_504=ledger_after,
        drain_after_load_s=math.nan if drained_at is None else drained_at - float(meta["finished"]),
    )


def median_metrics(runs: Sequence[RunMetrics]) -> RunMetrics:
    return RunMetrics(**{f.name: median([getattr(r, f.name) for r in runs]) for f in fields(RunMetrics)})


def judge(combo: Combination, m: RunMetrics) -> Verdict:
    """The criteria from the issue. A 504 is judged by the drain criterion, and an LLM failure is an answer
    (queued for judging), not an error; every other failed answer counts with the 500s and 503s."""
    return Verdict(
        p95_ok=m.p95_s <= PROFILES[combo.latency].p95_s + P95_MARGIN_S,
        errors_ok=m.http_500 == 0 and m.http_503 == 0 and m.other_errors == 0,
        rss_ok=m.peak_rss_mb * 1024**2 <= RSS_LIMIT_BYTES,
        drain_ok=m.http_504 == 0 or (m.work_after_504_max_s <= DRAIN_LIMIT_S),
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
    found: dict[Combination, list[RunMetrics]] = defaultdict(list)
    for combos in MATRIX.values():
        for combo in combos:
            for run in sorted((bench_dir / "runs" / combo.name).glob("r[0-9]*")):
                if (run / "run.json").exists():
                    found[combo].append(run_metrics(run))
    return found


def _fmt(value: float, digits: int = 1) -> str:
    return "-" if math.isnan(value) else f"{value:.{digits}f}"


def _mark(ok: bool) -> str:
    return "pass" if ok else "FAIL"


def render(found: Mapping[Combination, list[RunMetrics]], repeats_note: str = "") -> str:
    lines: list[str] = []
    verdicts: dict[Combination, Verdict] = {}
    medians: dict[Combination, RunMetrics] = {}
    for combo, runs in found.items():
        medians[combo] = median_metrics(runs)
        verdicts[combo] = judge(combo, medians[combo])
    lines += [
        "## Results (median of repeats)",
        "",
        (
            "| combination | n | p50 s | p95 s | p99 s | calls/s | ok | LLM failed | 500 | 503 | 504 | other "
            "| stub p95 s | peak threads | peak RSS MB | pool wait p95 | slot wait p95 | thread wait p95 "
            "| loop lag p95 ms | pg conns max |"
        ),
        "|---|" + "---|" * 19,
    ]
    for combo, m in medians.items():
        lines.append(
            f"| {combo.name} | {len(found[combo])} | {_fmt(m.p50_s)} | {_fmt(m.p95_s)} | {_fmt(m.p99_s)} "
            f"| {_fmt(m.throughput, 2)} | {_fmt(m.ok, 0)} | {_fmt(m.llm_failed, 0)} | {_fmt(m.http_500, 0)} "
            f"| {_fmt(m.http_503, 0)} | {_fmt(m.http_504, 0)} | {_fmt(m.other_errors, 0)} | {_fmt(m.stub_p95_s)} "
            f"| {_fmt(m.peak_threads, 0)} | {_fmt(m.peak_rss_mb, 0)} | {_fmt(m.pool_waiting_p95, 0)} "
            f"| {_fmt(m.slots_waiting_p95, 0)} | {_fmt(m.threads_waiting_p95, 0)} | {_fmt(m.loop_lag_p95_ms)} "
            f"| {_fmt(m.pg_connections_max, 0)} |"
        )
    lines += [
        "",
        "## Where a call's time went (median per call, seconds)",
        "",
        "| combination | auth wait | auth end to tool start | 3 reads | slot wait | LLM (incl. retries) | ledger |",
        "|---|---|---|---|---|---|---|",
    ]
    lines += [
        f"| {c.name} | {_fmt(m.auth_wait_p50_s, 3)} | {_fmt(m.to_tool_p50_s, 3)} | {_fmt(m.reads_p50_s, 3)} "
        f"| {_fmt(m.slot_wait_p50_s, 2)} | {_fmt(m.llm_p50_s, 2)} | {_fmt(m.ledger_p50_s, 3)} |"
        for c, m in medians.items()
    ]
    lines += [
        "",
        "## After a 504",
        "",
        (
            "| combination | 504s | work after 504 max s | p95 s | stub calls ending after their 504 "
            "| ledger rows after their 504 | drain after load stopped s |"
        ),
        "|---|---|---|---|---|---|---|",
    ]
    lines += [
        f"| {c.name} | {_fmt(m.http_504, 0)} | {_fmt(m.work_after_504_max_s)} | {_fmt(m.work_after_504_p95_s)} "
        f"| {_fmt(m.stub_after_504, 0)} | {_fmt(m.ledger_after_504, 0)} | {_fmt(m.drain_after_load_s)} |"
        for c, m in medians.items()
        if m.http_504 > 0
    ]
    lines += [
        "",
        "## Pass criteria",
        "",
        "| combination | p95 <= stub p95 + 1 s | no 500/503/other | RSS <= 1 GB | back to idle <= 10 s after 504 | result |",
        "|---|---|---|---|---|---|",
    ]
    lines += [
        f"| {c.name} | {_mark(v.p95_ok)} | {_mark(v.errors_ok)} | {_mark(v.rss_ok)} | {_mark(v.drain_ok)} "
        f"| **{_mark(v.passed)}** |"
        for c, v in verdicts.items()
    ]
    stage1 = stage_passes("stage1", verdicts)
    stage2 = stage_passes("stage2", verdicts)
    lines += [
        "",
        "## Decision",
        "",
        f"- stage 1: {_stage_text(stage1)}",
        f"- stage 2: {_stage_text(stage2)}",
        f"- decision rule: {decision(stage1, stage2)}",
    ]
    if repeats_note:
        lines.append(f"- {repeats_note}")
    return "\n".join(lines) + "\n"


def _stage_text(result: bool | None) -> str:
    return "incomplete" if result is None else _mark(result)


def write_runs_csv(found: Mapping[Combination, list[RunMetrics]], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["combination", "run", *(f.name for f in fields(RunMetrics))])
        for combo, runs in found.items():
            for index, m in enumerate(runs, 1):
                writer.writerow([combo.name, index, *(getattr(m, f.name) for f in fields(RunMetrics))])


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
