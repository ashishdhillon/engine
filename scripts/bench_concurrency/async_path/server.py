"""The async bench server: the same app, entry checks, time limit, options and instrumentation as the sync bench
server, with the token check, the tool, the reads, the Solar call and the ledger write awaited on the event loop.

    DURE_DB_URL=... uv run python -m scripts.bench_concurrency.async_path.server --port 18470 \\
        --stub-url http://127.0.0.1:18469/v1 --threads 40 --pool 10 --per-key 8 --time-limit 900 --out-dir /tmp/run
"""

import logging
import random
import sys
from collections.abc import AsyncGenerator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass

import httpx2
import psycopg
import uvicorn
from fastapi import FastAPI
from mcp.server.mcpserver import Context

from dure_mem.adapters.mcp.entry import READ, TOOL_RULES, DureMCPServer, tool_caller
from dure_mem.adapters.mcp.server import MCP_PATH, PUBLIC_PATHS
from dure_mem.config import DbSettings, LlmSettings, PoolSettings, ServerSettings
from dure_mem.domain.models import ScopeRef
from dure_mem.errors import LlmUnavailableError
from dure_mem.infra.postgres.connection import connect
from dure_mem.infra.postgres.role_check import verify_db_role
from dure_mem.infra.upstage.llm_client import hmac_sha256
from dure_mem.ports.ledger import LedgerRow
from scripts.bench_concurrency.async_path.auth import AsyncBearerAuthMiddleware, AsyncTokenVerifier
from scripts.bench_concurrency.async_path.llm import AsyncSolarLlm
from scripts.bench_concurrency.async_path.store import AsyncPool, AsyncStore, new_async_pool, open_async_pool
from scripts.bench_concurrency.loop_hooks import LoopHooks
from scripts.bench_concurrency.probes import ProbeApp, Probes
from scripts.bench_concurrency.server import (
    BENCH_API_KEY,
    BENCH_BUDGET_USD,
    BENCH_TOOL,
    LIST_LIMIT,
    SEEDED_ROWS,
    LoggingAudit,
    RequestId,
    bench_parser,
)
from scripts.bench_concurrency.time_limit import RequestTimeLimitMiddleware


@dataclass(frozen=True)
class AsyncParts:
    pool: AsyncPool
    pool_settings: PoolSettings
    redacted_url: str
    client: httpx2.AsyncClient
    store: AsyncStore
    llm: AsyncSolarLlm
    probes: Probes


def register_async_bench_tool(mcp: DureMCPServer, parts: AsyncParts) -> None:
    rng = random.Random()
    store, llm, probes = parts.store, parts.llm, parts.probes

    @mcp.tool(name=BENCH_TOOL)
    async def bench_call(request_id: RequestId, ctx: Context) -> dict[str, object]:
        """3 reads in one read transaction, one Solar call, and its ledger row in a short write transaction."""
        caller = tool_caller(ctx)
        probes.events.mark(request_id, "tool_start")
        with probes.tools_running.counted():
            async with store.read_tx(caller) as uow:
                release = await uow.current_release()
                visible = await uow.list_visible(release, limit=LIST_LIMIT)
                _ = await uow.get(rng.randint(1, SEEDED_ROWS), release)
            probes.events.mark(request_id, "reads_end")

            async def write_ledger(row: LedgerRow) -> None:
                async with store.write_tx(caller) as ledger_uow:
                    await ledger_uow.insert_ledger(row)
                probes.events.mark(request_id, "ledger_end")

            try:
                _ = await llm.extract_claims_async(
                    f"bench request {request_id}",
                    scope=ScopeRef(caller.org_id, "personal", caller.principal_id),
                    request_id=request_id,
                    ledger=write_ledger,
                )
                llm_result = "ok"
            except LlmUnavailableError as e:
                llm_result = e.reason
        probes.events.mark(request_id, "tool_end")
        return {"request_id": request_id, "llm": llm_result, "visible": len(visible)}


def create_async_app(verifier: AsyncTokenVerifier, mcp: DureMCPServer, parts: AsyncParts) -> FastAPI:
    """create_app's host with the async bearer middleware, and the pool and the HTTP client opened and closed with
    the app. /healthz is async, so not even it takes a worker thread."""
    mcp_app = mcp.streamable_http_app(
        streamable_http_path=MCP_PATH, stateless_http=True, json_response=True, host=ServerSettings().host
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncGenerator[None]:
        await open_async_pool(parts.pool, parts.pool_settings, parts.redacted_url)
        try:
            async with mcp.session_manager.run():
                yield
        finally:
            await parts.client.aclose()
            await parts.pool.close()

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    if mcp_app.user_middleware:
        raise RuntimeError("the MCP app has middleware of its own, which copying its routes would drop")
    app.router.routes.extend(mcp_app.routes)
    app.add_middleware(AsyncBearerAuthMiddleware, verifier=verifier, public_paths=PUBLIC_PATHS)
    return app


def main(argv: Sequence[str] | None = None) -> int:
    args = bench_parser("bench-async-server", __doc__).parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    db = DbSettings.from_env()
    try:
        with connect(db.app.text) as conn:  # once at startup, before the event loop runs
            verify_db_role(conn)
    except psycopg.Error as e:
        print(f"bench-async-server: {type(e).__name__}", file=sys.stderr)
        return 2
    pool_settings = PoolSettings(max_size=args.pool)
    pool = new_async_pool(db.app.text, pool_settings)
    probes = Probes(out_dir=args.out_dir, db_url=db.app.text, pool=pool)
    llm_settings = LlmSettings(
        api_key=BENCH_API_KEY,
        budget_usd=BENCH_BUDGET_USD,
        base_url=args.stub_url,
        max_concurrent_per_org=args.per_org or args.per_key,
        max_concurrent_per_key=args.per_key,
    )
    # One client per process: connections to the provider are kept and reused. No redirects are followed, and the
    # environment's proxy and CA settings apply, as urllib's do on the sync path.
    client = httpx2.AsyncClient(
        limits=httpx2.Limits(max_connections=None, max_keepalive_connections=args.per_key),
        timeout=llm_settings.timeout,
        follow_redirects=False,
        trust_env=True,
    )
    parts = AsyncParts(
        pool=pool,
        pool_settings=pool_settings,
        redacted_url=db.app.redacted(),
        client=client,
        store=AsyncStore(pool, transaction_timeout_s=pool_settings.transaction_timeout_s),
        llm=AsyncSolarLlm(llm_settings, prompt_hmac=hmac_sha256(BENCH_API_KEY.encode()), client=client, probes=probes),
        probes=probes,
    )
    mcp = DureMCPServer(LoggingAudit(), rules={**TOOL_RULES, BENCH_TOOL: READ})
    register_async_bench_tool(mcp, parts)
    app = create_async_app(AsyncTokenVerifier(pool, probes), mcp, parts)
    app.add_middleware(RequestTimeLimitMiddleware, limit_s=args.time_limit)  # added last: outermost
    hooks = LoopHooks()
    hooks.install()
    uvicorn.run(
        ProbeApp(app, probes, thread_limit=args.threads, hooks=hooks),
        host="127.0.0.1",
        port=args.port,
        access_log=False,
        proxy_headers=False,
        server_header=False,
        workers=1,
        log_level="warning",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
