"""Runs combinations: for each one, starts the stub and the bench server, runs the load generator through warm-up
and the measured window, waits until the server's work has drained, stops both and records the run.

A run whose run.json exists is skipped, so an interrupted matrix continues where it stopped.

    uv run python -m scripts.bench_concurrency.run matrix --bench-dir /tmp/bench --repeats 3
    uv run python -m scripts.bench_concurrency.run one --bench-dir /tmp/bench --combo stage1-short-k8-t40-p10-c20
"""

import argparse
import csv
import dataclasses
import json
import os
import platform
import signal
import subprocess
import sys
import time
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from scripts.bench_concurrency.combos import MATRIX, STAGES, Combination, Stage, by_name

REPO = Path(__file__).resolve().parents[2]
STUB_PORT = 18469
SERVER_PORT = 18470
STARTUP_TIMEOUT_S = 30.0
DRAIN_TIMEOUT_S = 180.0
STOP_TIMEOUT_S = 20.0
POLL_S = 0.5
CLIENT_TIMEOUT_MARGIN_S = 30.0  # past the server's time limit, so the server's 504 arrives before the client gives up


@dataclass(frozen=True)
class Window:
    warmup_s: float = 30.0
    measure_s: float = 180.0


def run_dir(bench_dir: Path, combo: Combination, repeat: int) -> Path:
    return bench_dir / "runs" / combo.name / f"r{repeat}"


def _module(name: str, *args: object) -> list[str]:
    return [sys.executable, "-m", f"scripts.bench_concurrency.{name}", *(str(a) for a in args)]


def _wait_healthy(url: str, process: subprocess.Popen[bytes]) -> None:
    deadline = time.monotonic() + STARTUP_TIMEOUT_S
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"{url} exited with {process.returncode} before it was healthy")
        try:
            with urllib.request.urlopen(url, timeout=1) as response:
                if response.status == 200:  # noqa: PLR2004 - the HTTP status
                    return
        except OSError:
            time.sleep(POLL_S)
    raise RuntimeError(f"{url} was not healthy within {STARTUP_TIMEOUT_S} s")


def _stop(process: subprocess.Popen[bytes]) -> int:
    if process.poll() is None:
        process.send_signal(signal.SIGINT)
        try:
            return process.wait(timeout=STOP_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            process.kill()
    return process.wait()


def _last_sample(samples: Path) -> dict[str, str] | None:
    if not samples.exists():
        return None
    with samples.open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    return rows[-1] if rows else None


def _is_idle(sample: dict[str, str]) -> bool:
    in_use = int(sample["pool_size"]) - int(sample["pool_available"])
    return int(sample["tools_running"]) == 0 and int(sample["slots_holding"]) == 0 and in_use == 0


def wait_drained(samples: Path) -> float | None:
    """The time of the first sample with no tool running, no slot held and no pooled connection in use."""
    deadline = time.monotonic() + DRAIN_TIMEOUT_S
    while time.monotonic() < deadline:
        sample = _last_sample(samples)
        if sample is not None and _is_idle(sample):
            return float(sample["t"])
        time.sleep(POLL_S)
    return None


def run_one(bench_dir: Path, combo: Combination, repeat: int, window: Window, rate_429: float) -> Path:
    out = run_dir(bench_dir, combo, repeat)
    if (out / "run.json").exists():
        return out
    out.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "DURE_DB_URL": (bench_dir / "app_url").read_text(encoding="utf-8").strip()}
    env["NO_PROXY"] = env["no_proxy"] = "127.0.0.1,localhost"
    with (out / "stub.log").open("wb") as stub_log, (out / "server.log").open("wb") as server_log:
        stub = subprocess.Popen(
            _module("stub_llm", "--port", STUB_PORT, "--profile", combo.latency, "--rate-429", rate_429,
                    "--seed", repeat, "--log", out / "stub.csv"),
            cwd=REPO, env=env, stdout=stub_log, stderr=subprocess.STDOUT,
        )  # fmt: skip
        server = subprocess.Popen(
            _module("server", "--port", SERVER_PORT, "--stub-url", f"http://127.0.0.1:{STUB_PORT}/v1",
                    "--threads", combo.threads, "--pool", combo.pool, "--per-key", combo.per_key,
                    "--time-limit", combo.time_limit_s, "--out-dir", out),
            cwd=REPO, env=env, stdout=server_log, stderr=subprocess.STDOUT,
        )  # fmt: skip
        try:
            _wait_healthy(f"http://127.0.0.1:{STUB_PORT}/healthz", stub)
            _wait_healthy(f"http://127.0.0.1:{SERVER_PORT}/healthz", server)
            loadgen = subprocess.run(
                _module("loadgen", "--url", f"http://127.0.0.1:{SERVER_PORT}/mcp", "--token-file",
                        bench_dir / "token", "--clients", combo.clients, "--warmup", window.warmup_s,
                        "--measure", window.measure_s, "--timeout", combo.time_limit_s + CLIENT_TIMEOUT_MARGIN_S,
                        "--out", out / "requests.csv", "--meta", out / "loadgen.json"),
                cwd=REPO, env=env, check=False,
            )  # fmt: skip
            drained_at = wait_drained(out / "samples.csv")
        finally:
            server_exit = _stop(server)
            stub_exit = _stop(stub)
    record = {
        "combo": dataclasses.asdict(combo),
        "name": combo.name,
        "repeat": repeat,
        "rate_429": rate_429,
        "window": dataclasses.asdict(window),
        "drained_at": drained_at,
        "exit": {"loadgen": loadgen.returncode, "server": server_exit, "stub": stub_exit},
        "machine": machine(),
    }
    _ = (out / "run.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return out


def machine() -> dict[str, str]:
    return {"platform": platform.platform(), "processor": platform.processor(), "python": platform.python_version()}


def plan(stages: Sequence[Stage], repeats: int, stage2_repeats: int) -> list[tuple[Combination, int]]:
    """Repeat-major, so a drift over the hours spreads over every combination rather than one."""
    runs: list[tuple[Combination, int]] = []
    for repeat in range(1, repeats + 1):
        for stage in stages:
            if stage == "stage2" and repeat > stage2_repeats:
                continue
            runs += [(combo, repeat) for combo in MATRIX[stage]]
    return runs


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="bench-run", description=__doc__)
    parser.add_argument("command", choices=("one", "matrix"))
    parser.add_argument("--bench-dir", type=Path, required=True, help="holds app_url, token and runs/")
    parser.add_argument("--combo", help="one: the combination's name")
    parser.add_argument("--repeat", type=int, default=1, help="one: the repeat number")
    parser.add_argument("--stages", default=",".join(STAGES), help="matrix: comma-separated stages")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--stage2-repeats", type=int, help="matrix: repeats for stage 2; default: --repeats")
    parser.add_argument("--warmup", type=float, default=Window.warmup_s)
    parser.add_argument("--measure", type=float, default=Window.measure_s)
    parser.add_argument("--rate-429", type=float, default=0.0)
    args = parser.parse_args(argv)
    window = Window(args.warmup, args.measure)
    if args.command == "one":
        print(run_one(args.bench_dir, by_name(args.combo), args.repeat, window, args.rate_429))
        return 0
    wanted: list[str] = args.stages.split(",")
    stages: list[Stage] = [s for s in STAGES if s in wanted]
    runs = plan(stages, args.repeats, args.stage2_repeats or args.repeats)
    for index, (combo, repeat) in enumerate(runs, 1):
        started = time.monotonic()
        out = run_one(args.bench_dir, combo, repeat, window, args.rate_429)
        print(f"[{index}/{len(runs)}] {combo.name} r{repeat}: {time.monotonic() - started:.0f} s -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
