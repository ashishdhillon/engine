"""The bench server: the engine app built the way dure-serve builds it (PR #67), plus the bench-only tool.

What is the engine's own code: create_app (bearer middleware, MCP route), DureMCPServer and its entry checks,
TokenVerifier, the pool (open_pool), PgStore with its read_tx and write_tx, and SolarLlm with its CallSlots,
BudgetGuard, urllib transport and 429 retries. Its base_url points at the stub.

What the bench adds, because main does not have it yet or because only the bench needs it:
- the time-limit middleware, copied from #67 (time_limit.py);
- a token store on the pool that reads the token and its principal in one query, like #67's PgTokenStore;
- a ledger sink that inserts the row in a short write_tx of its own; main has no Postgres ledger sink;
- the bench_call tool, registered in this app only;
- instrumentation (probes.py): CallSlots that count and time their waiters, the engine's transport and retry sleep
  wrapped to time each stub attempt and each 429 wait, phase events and the 1 s sampler.

    DURE_DB_URL=postgresql://dure_app:...@127.0.0.1:55469/dure_bench \\
        uv run python -m scripts.bench_concurrency.server --port 18470 --stub-url http://127.0.0.1:18469/v1 \\
        --threads 40 --pool 10 --per-key 8 --out-dir /tmp/run
"""

import argparse
import logging
import random
import sys
import threading
import time
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, override

import psycopg
import uvicorn
from fastapi import FastAPI
from mcp.server.mcpserver import Context
from psycopg import sql
from psycopg.rows import dict_row
from pydantic import Field

from dure_mem.adapters.mcp.auth import TokenVerifier
from dure_mem.adapters.mcp.entry import READ, TOOL_RULES, DureMCPServer, tool_caller
from dure_mem.adapters.mcp.server import create_app
from dure_mem.config import DbSettings, LlmSettings, PoolSettings, ServerSettings
from dure_mem.domain.models import CallerPrincipal, ScopeRef
from dure_mem.domain.principals import PrincipalRecord
from dure_mem.domain.tokens import parse_scopes
from dure_mem.errors import ErrorCode, LlmUnavailableError
from dure_mem.infra.postgres.pool import Pool, open_pool
from dure_mem.infra.postgres.role_check import verify_db_role
from dure_mem.infra.postgres.uow import PgStore
from dure_mem.infra.upstage.llm_client import SolarLlm, hmac_sha256
from dure_mem.infra.upstage.slots import CallSlots
from dure_mem.infra.upstage.transport import HttpResponse, Transport, urllib_transport
from dure_mem.ports.audit import EntryRejection
from dure_mem.ports.ledger import LedgerRow
from dure_mem.ports.tokens import TokenRecord
from scripts.bench_concurrency.loop_hooks import LoopHooks
from scripts.bench_concurrency.probes import REQUEST_ID, ProbeApp, Probes
from scripts.bench_concurrency.time_limit import RequestTimeLimitMiddleware

log = logging.getLogger("bench.server")

BENCH_TOOL = "bench_call"
BENCH_API_KEY = "bench-key"
BENCH_BUDGET_USD = 1e9  # a cap, so BudgetGuard reserves and settles, that no run can reach
LIST_LIMIT = 20
# Seeded revision ids run from 1 to about this; a point read outside the caller's scope still runs its query.
SEEDED_ROWS = 10_000

FIND_TOKEN = sql.SQL(
    """SELECT t.token_id, t.org_id, t.principal_id, t.kind, t.scopes, t.expires_at, t.revoked_at,
              t.last_used_at, t.created_by, t.created_at, p.team_id, p.role
         FROM api_tokens t
         LEFT JOIN principals p ON p.org_id = t.org_id AND p.principal_id = t.principal_id
        WHERE t.token_hash = %(token_hash)s"""
)

INSERT_LEDGER = sql.SQL(
    """INSERT INTO llm_usage_ledger (org_id, scope_type, owner_id, record_id, model, purpose, input_tokens,
                                     output_tokens, cached_tokens, estimated_usd, usd_is_estimate, price_table_id,
                                     prompt_hmac)
       VALUES (%(org_id)s, %(scope_type)s, %(owner_id)s, %(record_id)s, %(model)s, %(purpose)s, %(input_tokens)s,
               %(output_tokens)s, %(cached_tokens)s, %(estimated_usd)s, %(usd_is_estimate)s, %(price_table_id)s,
               %(prompt_hmac)s)"""
)


def token_record(row: Mapping[str, Any]) -> TokenRecord:  # pyright: ignore[reportExplicitAny] - a driver row
    """The token of a FIND_TOKEN row."""
    return TokenRecord(
        token_id=row["token_id"],
        org_id=row["org_id"],
        principal_id=row["principal_id"],
        kind=row["kind"],
        scopes=parse_scopes(row["scopes"]),
        expires_at=row["expires_at"],
        revoked_at=row["revoked_at"],
        last_used_at=row["last_used_at"],
        created_by=row["created_by"],
        created_at=row["created_at"],
    )


class OneQueryTokenStore:
    """main's TokenStore port on the pool, with one checkout per request as #67's PgTokenStore has: find_token
    reads the token and its principal in one query, and find_principal, which the verifier calls next in the same
    thread, answers from what that query read."""

    def __init__(self, pool: Pool) -> None:
        self._pool = pool
        self._last_principal = threading.local()

    def find_token(self, token_hash: bytes) -> TokenRecord | None:
        with self._pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            row = cur.execute(FIND_TOKEN, {"token_hash": token_hash}).fetchone()
        if row is None:
            return None
        self._last_principal.value = (
            None
            if row["team_id"] is None
            else (row["org_id"], PrincipalRecord(row["principal_id"], row["team_id"], row["role"]))
        )
        return token_record(row)

    def find_principal(self, org_id: str, principal_id: str) -> PrincipalRecord | None:
        last: tuple[str, PrincipalRecord] | None = getattr(self._last_principal, "value", None)
        if last is None or last[0] != org_id or last[1].principal_id != principal_id:
            return None
        return last[1]


class MarkingVerifier(TokenVerifier):
    """Marks when the token check starts and ends in its worker thread, so the wait for a thread shows."""

    def __init__(self, store: OneQueryTokenStore, probes: Probes) -> None:
        super().__init__(store)
        self._probes = probes

    @override
    def verify(self, authorization: Sequence[str]) -> CallerPrincipal:
        request_id = REQUEST_ID.get()
        self._probes.events.mark(request_id, "auth_start")
        try:
            return super().verify(authorization)
        finally:
            self._probes.events.mark(request_id, "auth_end")


@dataclass(frozen=True)
class BenchCall:
    request_id: str
    caller: CallerPrincipal


# The bench call running in this thread, for the slots and the ledger sink, which SolarLlm calls without it.
CURRENT_CALL: ContextVar[BenchCall | None] = ContextVar("bench_call", default=None)


class CountedCallSlots(CallSlots):
    """CallSlots that count the calls waiting for a slot and holding one, and mark when a call gets its slots."""

    def __init__(self, *, per_org: int, per_key: int, probes: Probes) -> None:
        super().__init__(per_org=per_org, per_key=per_key)
        self._probes = probes

    @override
    @contextmanager
    def hold(self, org_id: str) -> Generator[None]:
        request_id = _current_request_id()
        with ExitStack() as slots:
            waited_from = time.perf_counter()
            with self._probes.slots_waiting.counted():
                slots.enter_context(super().hold(org_id))
            self._probes.events.mark(request_id, "slot_wait", time.perf_counter() - waited_from)
            self._probes.events.mark(request_id, "slot_acquired")
            try:
                with self._probes.slots_holding.counted():
                    yield
            finally:
                self._probes.events.mark(request_id, "slot_released")


def _current_request_id() -> str:
    call = CURRENT_CALL.get()
    return "" if call is None else call.request_id


def timed_transport(probes: Probes) -> Transport:
    """The engine's urllib transport, timing each attempt from send to answer as the engine sees it."""

    def transport(url: str, headers: Mapping[str, str], body: bytes, timeout: float) -> HttpResponse:
        sent = time.perf_counter()
        try:
            return urllib_transport(url, headers, body, timeout)
        finally:
            probes.events.mark(_current_request_id(), "stub_attempt", time.perf_counter() - sent)

    return transport


def timed_sleep(probes: Probes) -> Callable[[float], None]:
    """time.sleep, recording each wait after a 429 as the call's retry wait."""

    def sleep(seconds: float) -> None:
        probes.events.mark(_current_request_id(), "retry_wait", seconds)
        time.sleep(seconds)

    return sleep


class BenchLedgerSink:
    """Inserts the ledger row in a short write transaction of its own, as the caller of the call."""

    def __init__(self, store: PgStore, probes: Probes) -> None:
        self._store = store
        self._probes = probes

    def __call__(self, row: LedgerRow) -> None:
        call = CURRENT_CALL.get()
        if call is None:
            raise RuntimeError("ledger row written outside a bench call")
        with self._store.write_tx(call.caller) as uow:
            # The bench reaches the session directly: main's unit of work has no ledger repository yet.
            uow._session.fetch(INSERT_LEDGER, vars(row))  # pyright: ignore[reportPrivateUsage]
        self._probes.events.mark(call.request_id, "ledger_end")


class LoggingAudit:
    """The bench sends only calls that pass the entry checks, so a rejection is a bench bug worth seeing."""

    def record_entry_rejection(
        self, caller: CallerPrincipal, tool: str, result: EntryRejection, error_code: ErrorCode
    ) -> None:
        log.error("entry rejected: tool=%s result=%s code=%s", tool, result, error_code)


RequestId = Annotated[str, Field(pattern=r"^[A-Za-z0-9-]{1,64}$")]


def register_bench_tool(mcp: DureMCPServer, store: PgStore, llm: SolarLlm, probes: Probes) -> None:
    rng = random.Random()

    @mcp.tool(name=BENCH_TOOL)
    def bench_call(request_id: RequestId, ctx: Context) -> dict[str, object]:
        """3 reads in one read transaction, one Solar call, and its ledger row in a short write transaction."""
        caller = tool_caller(ctx)
        probes.events.mark(request_id, "tool_start")
        with probes.tools_running.counted():
            with store.read_tx(caller) as uow:
                release = uow.releases.current_id()
                visible = uow.knowledge.list_visible(release, limit=LIST_LIMIT)
                _ = uow.knowledge.get(rng.randint(1, SEEDED_ROWS), release)
            probes.events.mark(request_id, "reads_end")
            token = CURRENT_CALL.set(BenchCall(request_id, caller))
            try:
                _ = llm.extract_claims(
                    f"bench request {request_id}",
                    previous_text=None,
                    scope=ScopeRef(caller.org_id, "personal", caller.principal_id),
                )
                llm_result = "ok"
            except LlmUnavailableError as e:
                # Not a tool failure: the pipeline would queue the record for judging. The client counts it apart.
                llm_result = e.reason
            finally:
                CURRENT_CALL.reset(token)
        probes.events.mark(request_id, "tool_end")
        return {"request_id": request_id, "llm": llm_result, "visible": len(visible)}


@dataclass(frozen=True)
class BenchOptions:
    stub_url: str
    per_key: int
    per_org: int
    time_limit_s: float


def build_app(pool: Pool, pool_settings: PoolSettings, options: BenchOptions, probes: Probes) -> FastAPI:
    store = PgStore(pool, transaction_timeout_s=pool_settings.transaction_timeout_s)
    settings = LlmSettings(
        api_key=BENCH_API_KEY,
        budget_usd=BENCH_BUDGET_USD,
        base_url=options.stub_url,
        max_concurrent_per_org=options.per_org,
        max_concurrent_per_key=options.per_key,
    )
    llm = SolarLlm(
        settings,
        prompt_hmac=hmac_sha256(BENCH_API_KEY.encode()),
        ledger=BenchLedgerSink(store, probes),
        transport=timed_transport(probes),
        sleep=timed_sleep(probes),
    )
    # Bench instrumentation: the same limits, counted.
    llm._slots = CountedCallSlots(  # pyright: ignore[reportPrivateUsage]
        per_org=options.per_org, per_key=options.per_key, probes=probes
    )
    mcp = DureMCPServer(LoggingAudit(), rules={**TOOL_RULES, BENCH_TOOL: READ})
    register_bench_tool(mcp, store, llm, probes)
    app = create_app(MarkingVerifier(OneQueryTokenStore(pool), probes), mcp, ServerSettings())
    app.add_middleware(RequestTimeLimitMiddleware, limit_s=options.time_limit_s)  # added last: outermost
    return app


def bench_parser(prog: str, description: str | None) -> argparse.ArgumentParser:
    """The options of both bench servers, sync and async."""
    parser = argparse.ArgumentParser(prog=prog, description=description)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--stub-url", required=True)
    parser.add_argument("--threads", type=int, required=True, help="anyio's default thread limiter total_tokens")
    parser.add_argument("--pool", type=int, required=True, help="pool max_size")
    parser.add_argument("--per-key", type=int, required=True, help="LLM max_concurrent_per_key")
    parser.add_argument("--per-org", type=int, help="LLM max_concurrent_per_org; default: the per-key limit")
    parser.add_argument("--time-limit", type=float, required=True, help="request time limit in seconds")
    parser.add_argument("--out-dir", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = bench_parser("bench-server", __doc__).parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    db = DbSettings.from_env()
    pool_settings = PoolSettings(max_size=args.pool)
    pool = open_pool(db.app.text, pool_settings)
    try:
        with pool.connection() as conn:
            verify_db_role(conn)
        options = BenchOptions(args.stub_url, args.per_key, args.per_org or args.per_key, args.time_limit)
        probes = Probes(out_dir=args.out_dir, db_url=db.app.text, pool=pool)
        hooks = LoopHooks()
        hooks.install()
        app = ProbeApp(build_app(pool, pool_settings, options, probes), probes, thread_limit=args.threads, hooks=hooks)
        # The same uvicorn options as dure-serve: one process, the app object, no access log or proxy headers.
        uvicorn.run(
            app,
            host="127.0.0.1",
            port=args.port,
            access_log=False,
            proxy_headers=False,
            server_header=False,
            workers=1,
            log_level="warning",
        )
    except psycopg.Error as e:
        print(f"bench-server: {type(e).__name__}", file=sys.stderr)
        return 2
    finally:
        pool.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
