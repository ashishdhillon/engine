# Concurrency bench (issue #69)

Answers "does 0.1 need async?" by putting the sync stack we have under the target load. The plan, the target and
the pass criteria are fixed in
[issue #69](https://github.com/dure-ai/engine/issues/69#issuecomment-7833005765); this folder implements that plan
and does not change the engine.

## What runs

Four processes on one machine, plus Postgres:

| process | module | what it is |
|---|---|---|
| bench server | `server.py` | the engine app built as `dure-serve` builds it, in one uvicorn process, with a bench-only tool |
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

- the time-limit middleware, copied from PR #67 (`time_limit.py`), outermost as in `dure-serve`; 120 s by default,
  as #67 sets it;
- a token store that reads the token and its principal in one query (one pool checkout per request), like #67's
  `PgTokenStore`;
- the ledger sink: `main` has no Postgres ledger sink, so `server.py` inserts into `llm_usage_ledger` through the
  unit of work's session inside `write_tx`;
- uvicorn is run with `dure-serve`'s options (app object, `workers=1`, no access log, no proxy headers).

One difference from #67: on `main`, a pool timeout during the token check answers 500, where #67 answers 503. Both
fail the "no 500 and no 503" criterion.

Instrumentation, in the server process only (`probes.py`):

- `CallSlots` replaced by a subclass with the same limits that counts the calls waiting for and holding a slot;
- an event log of each call's phases (arrival, token check start and end, tool start, reads done, slot acquired
  and released, ledger row committed, tool end, response status), by request id, in wall-clock time;
- a sampler thread, once a second: OS threads and RSS of the process, peak RSS, pool size, available and waiting,
  slot waiters and holders, running tools, open HTTP requests, the anyio thread limiter (borrowed, waiting),
  the event loop's lag (a 50 ms sleep's overshoot, measured by a task) and the app role's connections in
  `pg_stat_activity`.

The sampler is a plain thread and the lag probe a task, so neither uses a token of the limiter it measures.

## Settings per combination

| option | how it is set |
|---|---|
| thread limit | `anyio.to_thread.current_default_thread_limiter().total_tokens`, at server startup |
| pool size | `PoolSettings(max_size=...)`; the other pool settings keep their defaults |
| LLM per-key limit | `LlmSettings.max_concurrent_per_key` |
| LLM per-org limit | equal to the per-key limit, so with the bench's single org the per-key limit is the one that binds (today's default per-org limit is 4) |
| latency | lognormal by median and p95: short 1.5 s / 3 s, long 12 s / 30 s |
| 429s | off unless `--rate-429` is given; then that share of calls is answered 429 at once with `Retry-After: 1` and `X-Upstage-RateLimit-Retry-After-Requests` |

The matrix is in `combos.py`: stage 1 (6), stage 2 (16) and the time-limit run (20 clients at today's settings,
long latency, 5 s time limit).

## Running it

Use a Postgres of its own: the seed sets the cluster-wide `dure_app` role's password.

```bash
DURE_PG_PORT=55469 docker compose -p dure-bench69 up -d --wait
uv run python -m scripts.bench_concurrency.seed \
    --admin-url postgresql://dure_migrator:dure_migrator@127.0.0.1:55469/dure --out-dir /tmp/bench69
caffeinate -i uv run python -m scripts.bench_concurrency.run matrix --bench-dir /tmp/bench69 --repeats 3
uv run python -m scripts.bench_concurrency.report --bench-dir /tmp/bench69 > /tmp/bench69/results.md
DURE_PG_PORT=55469 docker compose -p dure-bench69 down -v
```

`run matrix` runs repeat-major (every combination once, then again), so stopping it early leaves every combination
with the same number of repeats. A run with a `run.json` is skipped, so it continues where it stopped.
`--stage2-repeats 2` runs stage 2 twice only. `run one --combo NAME` runs a single combination, and `--warmup` and
`--measure` shorten the window for a smoke test.

Each run: 30 s warm-up, then 180 s measured. The clients stop sending at the end of the window; a call already sent
runs to its answer. The report keeps the calls that started inside the window. The runner then waits until no tool
is running, no slot is held and no pooled connection is in use, and records when.

Files of one run (`runs/<combination>/r<repeat>/`): `requests.csv` (load generator), `stub.csv` (fake LLM),
`events.csv`, `samples.csv` and `loop_lag.csv` (server), `loadgen.json` (window), `run.json` (combination, drain
time, exit codes, machine), `server.log`, `stub.log`.

## The report

`report.py` computes each run's metrics, takes the median of the repeats per combination, and judges the medians:

| criterion (from the issue) | how it is read |
|---|---|
| p95 latency <= the fake LLM's p95 + 1 s | the profile's p95 (3 s or 30 s) + 1 s, against the calls' end-to-end p95 |
| no 500 and no 503 | also no other failed answer (JSON-RPC or tool error, broken connection, client timeout); a 504 is judged by the next row, and an LLM failure is an answer |
| server RSS <= 1 GB | the process's peak RSS |
| back to the idle count within 10 s after a 504 | for every call answered 504, its last work event (token check, reads, slot release, tool end, ledger commit) is at most 10 s after the 504; judged only where 504s occur |

It also prints where each call's time went (median per phase), and, for runs with 504s, how long work went on
after the 504, how many stub calls ended and ledger rows were committed after their call's 504, and how long the
server took to drain after the load stopped.

Stage 1 passes when all 6 combinations pass. Stage 2 passes when each (per-key limit, pool, clients) group passes at
one of its two thread limits, since the plan allows raising the thread limit where needed. The decision rule is
the issue's, applied to those two results.

## Limits of the setup

- The load generator, the stub, Postgres (in Docker) and the server share one machine.
- Clients have no think time, so N clients keep N calls in flight. That is the plan's "N concurrent requests".
- The latency profile has no upper cap: a long-profile draw over `LlmSettings.timeout` (60 s, about 0.2% of
  draws) ends as an LLM failure, as it would against the provider.
