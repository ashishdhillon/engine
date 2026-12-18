# Concurrency bench (issue #69)

Answers "does 0.1 need async?" by putting the sync stack we have under the target load. The plan and the target are
fixed in [issue #69](https://github.com/dure-ai/engine/issues/69#issuecomment-7833005765), with the pass criteria for
stages 1 and 2 as corrected later in that issue: they judge the time the stack adds, not the end-to-end latency.
This folder implements that plan and does not change the engine.

## What runs

Four processes on one machine, plus Postgres:

| process | module | what it is |
|---|---|---|
| bench server | `server.py`, or `async_path/server.py` for the async path | the engine app built as `dure-serve` builds it, in one uvicorn process, with a bench-only tool |
| fake LLM | `stub_llm.py` | a Solar-shaped chat completions server with a latency drawn per request |
| load generator | `loadgen.py` | N clients in a closed loop, each sending `tools/call bench_call` with a bearer token |
| runner | `run.py` | starts the other three for one combination, waits for the work to drain, stops them |

`bench_call` (registered only in the bench app, entry rule `memory:read`) does, per call:

1. 3 reads in one `read_tx`: the release pointer, `list_visible` (20 rows) and one `get` by a random revision id,
   over 10,000 seeded knowledge rows;
2. one `extract_claims` call through the real `SolarLlm`: `CallSlots`, `BudgetGuard` (with a cap no run reaches),
   the urllib transport, the 429 retries, over a real socket to the stub;
3. the call's ledger row, inserted in a short `write_tx` of its own.

An LLM failure (`LlmUnavailableError`) is returned as the call's `llm` field, not raised: the pipeline treats it as
"queued for judging", not as a tool error.

### What is the engine's code and what the bench adds

The engine's own: `create_app` (bearer middleware, MCP route), `DureMCPServer` and its entry checks,
`TokenVerifier`, `open_pool`, `PgStore`, `SolarLlm` with everything under it.

Added by the bench, because `main` does not have it yet:

- the time-limit middleware, copied from PR #67 (`time_limit.py`), outermost as in `dure-serve`;
- a token store that reads the token and its principal in one query (one pool checkout per request), like #67's
  `PgTokenStore`;
- the ledger sink: `main` has no Postgres ledger sink, so `server.py` inserts into `llm_usage_ledger` through the
  unit of work's session inside `write_tx`;
- uvicorn is run with `dure-serve`'s options (app object, `workers=1`, no access log, no proxy headers).

One difference from #67: on `main`, a pool timeout during the token check answers 500, where #67 answers 503. Both
fail the "no 500 and no 503" criterion.

Instrumentation, in the server process only (`probes.py`):

- `CallSlots` replaced by a subclass with the same limits that counts the calls waiting for and holding a slot and
  records how long each call waited;
- the engine's urllib transport and its retry sleep, wrapped to record each attempt's time from send to answer and
  each wait after a 429;
- an event log of each call's phases (arrival, token check start and end, tool start, reads done, slot wait, slot
  acquired and released, each stub attempt, ledger row committed, tool end, response status), by request id, in
  wall-clock time, with the durations above as values;
- a sampler thread, once a second: OS threads, RSS and CPU time (user and system) of the process, peak RSS, pool size, available and waiting,
  slot waiters and holders, running tools, open HTTP requests, the anyio thread limiter (borrowed, waiting),
  the event loop's lag (a 50 ms sleep's overshoot, measured by a task) and the app role's connections in
  `pg_stat_activity`.

The sampler is a plain thread and the lag probe a task, so neither uses a token of the limiter it measures.

The stub and the load generator each record their own CPU time once a second too (`cpu.py`), so a run shows that
neither was the limit.

## Settings per combination

| option | how it is set |
|---|---|
| thread limit | `anyio.to_thread.current_default_thread_limiter().total_tokens`, at server startup |
| pool size | `PoolSettings(max_size=...)`; the other pool settings keep their defaults |
| LLM per-key limit | `LlmSettings.max_concurrent_per_key` |
| LLM per-org limit | equal to the per-key limit in every combination. All clients call as one member of one org, so with the default per-org limit of 4 the org limit would bind instead of the per-key limit. `run.json` records `orgs` and `per_org` |
| request time limit | 900 s in stages 1 and 2, so queueing for the LLM slots alone cannot reach it and a 504 there is a stack problem; 5 s in the time-limit run |
| latency | lognormal by median and p95: short 1.5 s / 3 s, long 12 s / 30 s |
| 429s | off unless `--rate-429` is given; then that share of calls is answered 429 at once with `Retry-After: 1` and `X-Upstage-RateLimit-Retry-After-Requests` |

The matrix is in `combos.py`: stage 1 (6), stage 2 (16) and the time-limit run (20 clients at today's settings,
long latency, 5 s time limit). `stage1-raised` is stage 1 again with the thread limit at 200 and everything else
unchanged; run it with `--stages stage1-raised`.

## Running it

Use a Postgres of its own: the seed sets the cluster-wide `dure_app` role's password.

```bash
DURE_PG_PORT=55469 docker compose -p dure-bench69 up -d --wait
uv run python -m scripts.bench_concurrency.seed \
    --admin-url postgresql://dure_migrator:dure_migrator@127.0.0.1:55469/dure --out-dir /tmp/bench69
caffeinate -dims uv run python -m scripts.bench_concurrency.run matrix --bench-dir /tmp/bench69 --repeats 3
uv run python -m scripts.bench_concurrency.report --bench-dir /tmp/bench69 > /tmp/bench69/results.md
DURE_PG_PORT=55469 docker compose -p dure-bench69 down -v
```

`run matrix` runs stage 1, then the time-limit run, then stage 2, each repeat-major (every combination once, then
again). A run with a `run.json` is skipped, so it continues where it stopped.

On a laptop, keep the lid open and the power connected. `caffeinate` does not stop the sleep that closing the lid on
battery starts, and a sleep stops the monotonic clock (which the time limit uses) but not the wall clock (which the
logs use), so every timing of that run is wrong. The runner compares the two clocks over each run. When they drift
apart by more than 2 s, it renames the run to `r<n>.slept-<k>` and runs it again.
`--stage2-repeats 2` runs stage 2 twice only. `run one --combo NAME` runs a single combination, and `--warmup` and
`--measure` shorten the window for a smoke test.

Each run: 30 s warm-up, then 180 s measured. The clients stop sending at the end of the window; a call already sent
runs to its answer. The report keeps the calls that started inside the window. The runner then waits until no tool
is running, no slot is held and no pooled connection is in use, and records when.

Files of one run (`runs/<combination>/r<repeat>/`): `requests.csv` (load generator), `stub.csv` (fake LLM),
`events.csv`, `samples.csv` and `loop_lag.csv` (server), `stub_cpu.csv` and `loadgen_cpu.csv`, `loadgen.json` (window), `run.json` (combination, org
layout, clock drift, drain time, exit codes, machine), `server.log`, `stub.log`, and `calls.csv`, which the report
writes: one row per measured call, joined across the three logs by request id.

## The report

`report.py` joins each call's rows from the load generator, the server and the stub by request id. It splits each
call's total latency (client side) into:

- **slot wait**: the time it waited in `CallSlots`;
- **stub time**: the time in the stub call, from send to answer as the engine sees it, summed over attempts;
- **stack adds**: the rest, total minus slot wait minus stub time.

The waits after a 429 are recorded on their own (`retry_wait`). They fall inside "stack adds", and are 0 unless
`--rate-429` is given. A call answered before its tool ran is all "stack adds".

The report takes each run's metrics, the median of the repeats per combination, and judges the medians:

| run | criterion | how it is read |
|---|---|---|
| stages 1 and 2 | p95 of the time the stack adds <= 1 s | over every measured call |
| stages 1 and 2 | no 500 and no 503 | also no other failed answer (JSON-RPC or tool error, broken connection, client timeout); an LLM failure is an answer, not an error |
| stages 1 and 2 | no 504 | any 504 fails the combination |
| stages 1 and 2 | server RSS <= 1 GB | the process's peak RSS |
| time-limit run | connections and running work back to idle within 10 s of a 504 | for every call answered 504, its last work event (token check, reads, slot release, tool end, ledger commit) is at most 10 s after the 504 |

Slot wait, stub time and end-to-end latency are reported but not judged: slot wait is the intended back-pressure,
the same for sync and async. The report also shows where the stack's time went (waiting for a thread for the token
check and for the tool, the reads, the ledger write). For runs with 504s, it shows how long work went on after the
504, how many stub calls ended and ledger rows were committed after their call's 504, and how long the server took
to drain after the load stopped.

The CPU table gives each process's percent of one core per second (p50, p95, max) and the server's user and
system seconds, inside the measured window. Postgres runs in Docker and is not included.

Stage 1 passes when all 6 combinations pass. When `stage1-raised` has run, the report also applies the rule with
the thread limit raised where needed in stage 1: each stage 1 combination passes at 40 or at 200 threads. It puts
the two side by side. Stage 2 passes when each (per-key limit, pool, clients) group passes at
one of its two thread limits, since the plan allows raising the thread limit where needed. The decision rule is
the issue's, applied to those two results.

## The async path (`async_path/`)

The decision rule says to build an async prototype of the same path and compare it with sync when stage 1 fails.
`async_path/server.py` is that path, async end to end:

- the bearer check (`auth.py`) and the tool are `async def`, with no `to_thread`;
- the pool and the store (`store.py`) run on psycopg's `AsyncConnectionPool`, with the sync store's admission,
  transaction modes, timeouts, SQL and error translation;
- the Solar call (`llm.py`) runs on one `httpx2.AsyncClient` per process, with `SolarLlm`'s request, billing and
  budget reused unchanged;
- CallSlots are on anyio semaphores; the send has the same retries and classification as `transport.send`.

At the 504 the SDK cancels the async tool. A call cancelled while its request is out is charged its reservation, and
its ledger row is written under a shielded scope. Cleanup awaits (rollback, returning a connection) are shielded too.

`loop_hooks.py` runs in both servers. It counts `anyio.to_thread.run_sync` calls and `run_in_executor`
submissions, and logs every event-loop callback of 50 ms or longer, so a run shows whether the path took a worker
thread.

Stages for the comparison, all in `combos.py`:

- `async-stage1`, `async-stage2` and `async-timelimit` are the plan's points on the async path, at a 40-thread
  limit;
- `timelimit-raised` is the sync time-limit run at 200 threads;
- `tls-sync` and `tls-async` are one pair over HTTPS (stage 1, long latency, 80 clients). The runner makes a
  self-signed certificate with `openssl`, and both clients trust it through `SSL_CERT_FILE`.

`run matrix --stages stage2 --threads 200` reruns only stage 2's 200-thread combinations.
`compare.py --bench-dir DIR` prints sync and async side by side.

## Limits of the setup

- The load generator, the stub, Postgres (in Docker) and the server share one machine.
- Clients have no think time, so N clients keep N calls in flight. That is the plan's "N concurrent requests".
- The latency profile has no upper cap: a long-profile draw over `LlmSettings.timeout` (60 s, about 0.2% of
  draws) ends as an LLM failure, as it would against the provider.
