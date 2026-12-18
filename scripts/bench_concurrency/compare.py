"""Sync and async side by side: the same combinations, criteria and medians as report.py, one row per point of the
plan, with the async path's proof of being async and the HTTPS pair.

    uv run python -m scripts.bench_concurrency.compare --bench-dir /tmp/bench > results-async.md
"""

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from scripts.bench_concurrency.combos import (
    ASYNC_STAGE1,
    ASYNC_STAGE2,
    ASYNC_TIME_LIMIT,
    RAISED_THREADS,
    STAGE1,
    STAGE1_RAISED,
    STAGE2,
    TIME_LIMIT,
    TIME_LIMIT_RAISED,
    TLS_ASYNC,
    TLS_SYNC,
    Combination,
)
from scripts.bench_concurrency.report import (
    RunMetrics,
    Verdict,
    decision,
    fmt,
    judge,
    load,
    mark,
    median_metrics,
    stage1_passes_with_raise,
    stage_passes,
    stage_text,
    table,
)


@dataclass(frozen=True)
class Row:
    """One point of the plan: its label and its combination on each side (None where that side has none)."""

    label: str
    sync_40: Combination | None
    sync_raised: Combination | None
    async_: Combination | None


def rows() -> list[Row]:
    stage1 = [
        Row(f"stage 1, {b.latency}, {b.clients} clients", b, r, a)
        for b, r, a in zip(STAGE1, STAGE1_RAISED, ASYNC_STAGE1, strict=True)
    ]
    raised2 = [c for c in STAGE2 if c.threads == RAISED_THREADS]
    stage2 = [
        Row(f"stage 2, per-key {r.per_key}, pool {r.pool}, {r.clients} clients", None, r, a)
        for r, a in zip(raised2, ASYNC_STAGE2, strict=True)
    ]
    return [*stage1, *stage2]


@dataclass(frozen=True)
class Medians:
    metrics: Mapping[Combination, RunMetrics]
    verdicts: Mapping[Combination, Verdict]
    runs: Mapping[Combination, int]

    def get(self, combo: Combination | None) -> RunMetrics | None:
        return None if combo is None else self.metrics.get(combo)


def _cells(m: RunMetrics | None, v: Verdict | None, *, with_result: bool = True) -> list[str]:
    if m is None:
        return ["-"] * (5 if with_result else 4)
    cells = [
        fmt(m.stack_p95_s, 3),
        fmt(m.total_p95_s),
        fmt(m.throughput, 2),
        fmt(m.http_500 + m.http_503 + m.http_504, 0),
    ]
    return [*cells, mark(v.passed) if v is not None else "-"] if with_result else cells


def latency_table(med: Medians) -> list[str]:
    side = ["stack adds p95 s", "total p95 s", "calls/s", "500/503/504", "result"]
    header = [
        "point",
        *(f"{h} sync@40" for h in side),
        *(f"{h} sync@{RAISED_THREADS}" for h in side),
        *(f"{h} async" for h in side),
    ]
    body = [[r.label, *_side(med, r.sync_40), *_side(med, r.sync_raised), *_side(med, r.async_)] for r in rows()]
    return table(header, body)


def _side(med: Medians, combo: Combination | None) -> list[str]:
    return _cells(med.get(combo), None if combo is None else med.verdicts.get(combo))


def resources_table(med: Medians) -> list[str]:
    side = ["peak threads", "peak RSS MB", "CPU p50 %", "CPU p95 %", "CPU max %", "loop lag p50 ms", "p95 ms", "max ms"]
    header = ["point", *(f"{h} sync@{RAISED_THREADS}" for h in side), *(f"{h} async" for h in side)]
    return table(
        header, ([r.label, *_resources(med.get(r.sync_raised)), *_resources(med.get(r.async_))] for r in rows())
    )


def _resources(m: RunMetrics | None) -> list[str]:
    if m is None:
        return ["-"] * 8
    return [
        fmt(m.peak_threads, 0),
        fmt(m.peak_rss_mb, 0),
        fmt(m.server_cpu_p50_pct, 0),
        fmt(m.server_cpu_p95_pct, 0),
        fmt(m.server_cpu_max_pct, 0),
        fmt(m.loop_lag_p50_ms),
        fmt(m.loop_lag_p95_ms),
        fmt(m.loop_lag_max_ms),
    ]


def proof_table(med: Medians) -> list[str]:
    """Per async combination: the hand-offs to worker threads, slow callbacks and loop lag, as medians."""
    combos = [*ASYNC_STAGE1, *ASYNC_STAGE2, *ASYNC_TIME_LIMIT, *TLS_ASYNC]
    header = [
        "async combination",
        "runs",
        "to_thread in window",
        "to_thread whole run",
        "executor whole run",
        "callbacks >= 50 ms",
        "slowest callback ms",
        "peak threads",
        "loop lag p50 ms",
        "p95 ms",
        "max ms",
    ]
    body = [
        [
            c.name,
            str(med.runs[c]),
            fmt(m.to_thread_in_window, 0),
            fmt(m.to_thread_total, 0),
            fmt(m.executor_total, 0),
            fmt(m.slow_callbacks, 0),
            fmt(m.slowest_callback_ms),
            fmt(m.peak_threads, 0),
            fmt(m.loop_lag_p50_ms),
            fmt(m.loop_lag_p95_ms),
            fmt(m.loop_lag_max_ms),
        ]
        for c in combos
        if (m := med.get(c)) is not None
    ]
    return table(header, body)


def time_limit_table(med: Medians) -> list[str]:
    header = [
        "side",
        "504s",
        "work after its 504 max s",
        "p95 s",
        "stub calls answered after their 504",
        "ledger rows committed after their 504",
        "drain after the load stopped s",
        "peak threads",
        "result",
    ]
    body: list[list[str]] = []
    sides = (
        ("sync@40", TIME_LIMIT[0]),
        (f"sync@{RAISED_THREADS}", TIME_LIMIT_RAISED[0]),
        ("async", ASYNC_TIME_LIMIT[0]),
    )
    for label, combo in sides:
        m = med.get(combo)
        if m is None:
            continue
        body.append(
            [
                label,
                fmt(m.http_504, 0),
                fmt(m.work_after_504_max_s),
                fmt(m.work_after_504_p95_s),
                fmt(m.stub_after_504, 0),
                fmt(m.ledger_after_504, 0),
                fmt(m.drain_after_load_s),
                fmt(m.peak_threads, 0),
                mark(med.verdicts[combo].passed),
            ]
        )
    return table(header, body)


def tls_table(med: Medians) -> list[str]:
    """HTTPS against plain HTTP for the same point (stage 1, long latency, 80 clients), per side."""
    plain = {"sync": STAGE1_RAISED[4], "async": ASYNC_STAGE1[4]}
    tls = {"sync": TLS_SYNC[0], "async": TLS_ASYNC[0]}
    header = [
        "side",
        "transport",
        "stub time p50 s",
        "p95 s",
        "stack adds p95 s",
        "total p95 s",
        "server CPU p50 %",
        "p95 %",
        "server user + system s",
    ]
    body: list[list[str]] = []
    for side in ("sync", "async"):
        for transport, combo in (("HTTP", plain[side]), ("HTTPS", tls[side])):
            m = med.get(combo)
            if m is not None:
                body.append(
                    [
                        side,
                        transport,
                        fmt(m.stub_p50_s, 2),
                        fmt(m.stub_p95_s, 2),
                        fmt(m.stack_p95_s, 3),
                        fmt(m.total_p95_s),
                        fmt(m.server_cpu_p50_pct, 1),
                        fmt(m.server_cpu_p95_pct, 1),
                        fmt(m.server_user_s + m.server_sys_s),
                    ]
                )
    return table(header, body)


def verdict_lines(med: Medians) -> list[str]:
    v = med.verdicts
    stage1, stage2 = stage_passes("stage1", v), stage_passes("stage2", v)
    async1, async2 = stage_passes("async-stage1", v), stage_passes("async-stage2", v)
    raised = stage1_passes_with_raise(v)
    return [
        f"- sync, stage 1 at 40 threads: {stage_text(stage1)}; the rule: {decision(stage1, stage2)}",
        (
            f"- sync, stage 1 with the thread limit raised where needed: {stage_text(raised)}; "
            f"the rule then: {decision(raised, stage2)}"
        ),
        f"- sync, stage 2 (raised where needed): {stage_text(stage2)}",
        (
            f"- async, stage 1: {stage_text(async1)}; stage 2: {stage_text(async2)}; "
            f"the rule applied to async: {decision(async1, async2)}"
        ),
        (
            f"- time-limit run: sync@40 {stage_text(stage_passes('timelimit', v))}, "
            f"sync@{RAISED_THREADS} {stage_text(stage_passes('timelimit-raised', v))}, "
            f"async {stage_text(stage_passes('async-timelimit', v))}"
        ),
    ]


def render(found: Mapping[Combination, list[RunMetrics]], note: str = "") -> str:
    metrics = {c: median_metrics(runs) for c, runs in found.items()}
    med = Medians(metrics, {c: judge(c, m) for c, m in metrics.items()}, {c: len(r) for c, r in found.items()})
    lines = [
        "## Sync and async, same points (median of repeats)",
        "",
        *latency_table(med),
        "",
        f"## Resources: sync at {RAISED_THREADS} threads and async (median of repeats)",
        "",
        *resources_table(med),
        "",
        "## The async path is async (median of repeats per combination)",
        "",
        *proof_table(med),
        "",
        "## Time-limit run (5 s limit, long latency, 20 clients)",
        "",
        *time_limit_table(med),
        "",
        "## HTTPS against plain HTTP (stage 1, long latency, 80 clients)",
        "",
        *tls_table(med),
        "",
        "## Verdict",
        "",
        *verdict_lines(med),
    ]
    if note:
        lines.append(f"- {note}")
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="bench-compare", description=__doc__)
    parser.add_argument("--bench-dir", type=Path, required=True)
    parser.add_argument("--note", default="")
    args = parser.parse_args(argv)
    print(render(load(args.bench_dir), args.note), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
