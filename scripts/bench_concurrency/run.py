"""Runs combinations: for each one, starts the stub and the bench server, runs the load generator through warm-up
and the measured window, waits until the server's work has drained, stops both and records the run.

A run whose run.json exists is skipped, so an interrupted matrix continues where it stopped. A run during which the
machine slept is set aside and run again.

    caffeinate -dims uv run python -m scripts.bench_concurrency.run matrix --bench-dir /tmp/bench --repeats 3
    uv run python -m scripts.bench_concurrency.run one --bench-dir /tmp/bench --combo stage1-short-k8-t40-p10-c20
"""

import argparse
import csv
import dataclasses
import json
import os
import platform
import signal
import ssl
import subprocess
import sys
import time
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from scripts.bench_concurrency.combos import MATRIX, ORGS, STAGES, Combination, Stage, by_name

REPO = Path(__file__).resolve().parents[2]
STUB_PORT = 18469
SERVER_PORT = 18470
STARTUP_TIMEOUT_S = 30.0
DRAIN_TIMEOUT_S = 180.0
STOP_TIMEOUT_S = 20.0
POLL_S = 0.5
CLIENT_TIMEOUT_MARGIN_S = 30.0  # past the server's time limit, so the server's 504 arrives before the client gives up
# A laptop that sleeps mid-run (a closed lid on battery) stops the monotonic clock but not the wall clock, and every
# timing in that run is wrong. A run whose two clocks drift apart by more than this is set aside and run again.
MAX_CLOCK_DRIFT_S = 2.0
MAX_ATTEMPTS = 3


@dataclass(frozen=True)
class Window:
    warmup_s: float = 30.0
    measure_s: float = 180.0


def run_dir(bench_dir: Path, combo: Combination, repeat: int) -> Path:
    return bench_dir / "runs" / combo.name / f"r{repeat}"


def _module(name: str, *args: object) -> list[str]:
    return [sys.executable, "-m", f"scripts.bench_concurrency.{name}", *(str(a) for a in args)]


def _wait_healthy(url: str, process: subprocess.Popen[bytes], context: ssl.SSLContext | None = None) -> None:
    deadline = time.monotonic() + STARTUP_TIMEOUT_S
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"{url} exited with {process.returncode} before it was healthy")
        try:
            with urllib.request.urlopen(url, timeout=1, context=context) as response:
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


@dataclass(frozen=True)
class RunSpec:
    bench_dir: Path
    combo: Combination
    repeat: int
    window: Window
    rate_429: float

    @property
    def out(self) -> Path:
        return run_dir(self.bench_dir, self.combo, self.repeat)


@dataclass(frozen=True)
class Outcome:
    loadgen_exit: int
    server_exit: int
    stub_exit: int
    drained_at: float | None


def run_one(spec: RunSpec) -> Path:
    """Runs the combination until one attempt has no clock drift, keeping the drifted attempts beside it."""
    out = spec.out
    for attempt in range(1, MAX_ATTEMPTS + 1):
        if (out / "run.json").exists():
            return out
        drift = _attempt(spec)
        if drift <= MAX_CLOCK_DRIFT_S:
            return out
        name = f"{spec.combo.name} r{spec.repeat}"
        print(f"{name}: clocks drifted {drift:.0f} s (the machine slept); running it again", flush=True)
        _ = out.rename(out.with_name(f"{out.name}.slept-{attempt}"))
    raise RuntimeError(f"{spec.combo.name} r{spec.repeat}: the machine slept in {MAX_ATTEMPTS} attempts")


def _attempt(spec: RunSpec) -> float:
    """One run. Returns how far the wall clock ran ahead of the monotonic clock; run.json is written only when that
    is within MAX_CLOCK_DRIFT_S."""
    spec.out.mkdir(parents=True, exist_ok=True)
    wall_start, mono_start = time.time(), time.monotonic()
    outcome = _drive(spec)
    drift = (time.time() - wall_start) - (time.monotonic() - mono_start)
    if drift <= MAX_CLOCK_DRIFT_S:
        _write_record(spec, outcome, drift)
    return drift


def tls_files(bench_dir: Path) -> tuple[Path, Path]:
    """A self-signed certificate for 127.0.0.1 and its key, made once per bench directory."""
    folder = bench_dir / "tls"
    cert, key = folder / "cert.pem", folder / "key.pem"
    if not cert.exists():
        folder.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", str(key), "-out", str(cert),
             "-days", "7", "-subj", "/CN=127.0.0.1", "-addext", "subjectAltName=IP:127.0.0.1"],
            check=True, capture_output=True,
        )  # fmt: skip
    return cert, key


def _drive(spec: RunSpec) -> Outcome:
    combo, out = spec.combo, spec.out
    env = {**os.environ, "DURE_DB_URL": (spec.bench_dir / "app_url").read_text(encoding="utf-8").strip()}
    env["NO_PROXY"] = env["no_proxy"] = "127.0.0.1,localhost"
    stub_tls: list[object] = []
    stub_context = None
    scheme = "http"
    if combo.tls:
        cert, key = tls_files(spec.bench_dir)
        stub_tls = ["--tls-cert", cert, "--tls-key", key]
        stub_context = ssl.create_default_context(cafile=cert)
        env["SSL_CERT_FILE"] = str(cert)  # both urllib and httpx trust it from here
        scheme = "https"
    server_module = "server" if combo.stack == "sync" else "async_path.server"
    with (out / "stub.log").open("wb") as stub_log, (out / "server.log").open("wb") as server_log:
        stub = subprocess.Popen(
            _module("stub_llm", "--port", STUB_PORT, "--profile", combo.latency, "--rate-429", spec.rate_429,
                    "--seed", spec.repeat, "--log", out / "stub.csv", "--cpu-log", out / "stub_cpu.csv", *stub_tls),
            cwd=REPO, env=env, stdout=stub_log, stderr=subprocess.STDOUT,
        )  # fmt: skip
        server = subprocess.Popen(
            _module(server_module, "--port", SERVER_PORT, "--stub-url", f"{scheme}://127.0.0.1:{STUB_PORT}/v1",
                    "--threads", combo.threads, "--pool", combo.pool, "--per-key", combo.per_key,
                    "--per-org", combo.per_org, "--time-limit", combo.time_limit_s, "--out-dir", out),
            cwd=REPO, env=env, stdout=server_log, stderr=subprocess.STDOUT,
        )  # fmt: skip
        loadgen_exit, drained_at = -1, None
        try:
            _wait_healthy(f"{scheme}://127.0.0.1:{STUB_PORT}/healthz", stub, stub_context)
            _wait_healthy(f"http://127.0.0.1:{SERVER_PORT}/healthz", server)
            loadgen_exit = subprocess.run(
                _module("loadgen", "--url", f"http://127.0.0.1:{SERVER_PORT}/mcp", "--token-file",
                        spec.bench_dir / "token", "--clients", combo.clients, "--warmup", spec.window.warmup_s,
                        "--measure", spec.window.measure_s,
                        "--timeout", combo.time_limit_s + CLIENT_TIMEOUT_MARGIN_S,
                        "--out", out / "requests.csv", "--meta", out / "loadgen.json",
                        "--cpu-log", out / "loadgen_cpu.csv"),
                cwd=REPO, env=env, check=False,
            ).returncode  # fmt: skip
            drained_at = wait_drained(out / "samples.csv")
        finally:
            server_exit = _stop(server)
            stub_exit = _stop(stub)
    return Outcome(loadgen_exit, server_exit, stub_exit, drained_at)


def _write_record(spec: RunSpec, outcome: Outcome, drift: float) -> None:
    record = {
        "combo": dataclasses.asdict(spec.combo),
        "name": spec.combo.name,
        "orgs": ORGS,
        "per_org": spec.combo.per_org,
        "repeat": spec.repeat,
        "rate_429": spec.rate_429,
        "window": dataclasses.asdict(spec.window),
        "clock_drift_s": drift,
        "drained_at": outcome.drained_at,
        "exit": {"loadgen": outcome.loadgen_exit, "server": outcome.server_exit, "stub": outcome.stub_exit},
        "machine": machine(),
    }
    _ = (spec.out / "run.json").write_text(json.dumps(record, indent=2), encoding="utf-8")


def machine() -> dict[str, str]:
    return {"platform": platform.platform(), "processor": platform.processor(), "python": platform.python_version()}


def plan(
    stages: Sequence[Stage], repeats: int, stage2_repeats: int, threads: int | None = None
) -> list[tuple[Combination, int]]:
    """Stage by stage, in the order given, so each stage's result is complete before the next starts. Within a stage
    repeat-major, so a drift over the hours spreads over its combinations rather than one. threads keeps only the
    combinations at that thread limit."""
    runs: list[tuple[Combination, int]] = []
    for stage in stages:
        stage_repeats = stage2_repeats if stage == "stage2" else repeats
        combos = [c for c in MATRIX[stage] if threads is None or c.threads == threads]
        runs += [(combo, repeat) for repeat in range(1, stage_repeats + 1) for combo in combos]
    return runs


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="bench-run", description=__doc__)
    parser.add_argument("command", choices=("one", "matrix"))
    parser.add_argument("--bench-dir", type=Path, required=True, help="holds app_url, token and runs/")
    parser.add_argument("--combo", help="one: the combination's name")
    parser.add_argument("--repeat", type=int, default=1, help="one: the repeat number")
    parser.add_argument(
        "--stages", default="stage1,timelimit,stage2", help="matrix: comma-separated stages, run in this order"
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--stage2-repeats", type=int, help="matrix: repeats for stage 2; default: --repeats")
    parser.add_argument("--warmup", type=float, default=Window.warmup_s)
    parser.add_argument("--measure", type=float, default=Window.measure_s)
    parser.add_argument("--rate-429", type=float, default=0.0)
    parser.add_argument("--threads", type=int, help="matrix: only the combinations at this thread limit")
    args = parser.parse_args(argv)
    window = Window(args.warmup, args.measure)
    if args.command == "one":
        print(run_one(RunSpec(args.bench_dir, by_name(args.combo), args.repeat, window, args.rate_429)))
        return 0
    wanted: list[str] = args.stages.split(",")
    stages: list[Stage] = [s for name in wanted for s in STAGES if s == name]
    runs = plan(stages, args.repeats, args.stage2_repeats or args.repeats, args.threads)
    for index, (combo, repeat) in enumerate(runs, 1):
        started = time.monotonic()
        out = run_one(RunSpec(args.bench_dir, combo, repeat, window, args.rate_429))
        print(f"[{index}/{len(runs)}] {combo.name} r{repeat}: {time.monotonic() - started:.0f} s -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
