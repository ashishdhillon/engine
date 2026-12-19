"""A read whose connection is lost runs once more; a write never runs again. Checked on a real server, from the
store up to the error a tool caller sees."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

import psycopg
import pytest
from fastapi.testclient import TestClient
from mcp.server.mcpserver import Context

from dure_mem.adapters.mcp.entry import READ, TOOL_RULES, DureMCPServer
from dure_mem.adapters.mcp.server import MCP_PATH, create_app
from dure_mem.domain.models import ScopeRef
from dure_mem.errors import (
    ConnectionLostError,
    LockTimeoutError,
    StoreError,
    StoreUnavailableError,
)
from dure_mem.infra.postgres.read_retry import runs_again
from dure_mem.infra.postgres.uow import PgStore
from dure_mem.ports.store import UnitOfWork
from tests.auth_world import MemoryAudit, World
from tests.db import DbUnderTest
from tests.store_db import Seeded, caller, terminate_app_connections
from tests.untyped import JsonObject, json_list, json_object

# What bob (acme-org, team-a) sees: the org bucket, his team's bucket and his own.
BOB_SEES = (ScopeRef("acme-org", "org", "*"), ScopeRef("acme-org", "team", "team-a"), ScopeRef("acme-org", "personal", "bob"))


@dataclass
class Runs:
    """The backend each run of a block ran on, in order."""

    backends: list[int] = field(default_factory=list[int])


def backend_in_transaction(db: DbUnderTest) -> int:
    """The pid of the one app connection with a transaction open, seen from another session."""
    with psycopg.connect(db.migrator_url, autocommit=True) as conn:
        rows = conn.execute(
            "SELECT pid FROM pg_stat_activity"
            " WHERE usename = 'dure_app' AND datname = %s AND state = 'idle in transaction'",
            (db.name,),
        ).fetchall()
    match rows:
        case [(int(pid),)]:
            return pid
        case _:
            raise AssertionError(f"expected one app transaction, found {rows}")


# Which runs of a read block lose their connection, counted from 1.
def first_run(run: int) -> bool:
    return run == 1


def every_run(_run: int) -> bool:
    return True


def no_run(_run: int) -> bool:
    return False


def read_visible(db: DbUnderTest, runs: Runs, *, lose_on: Callable[[int], bool]) -> Callable[[UnitOfWork], list[int]]:
    """A read block that records its backend and, on the runs lose_on picks, loses its connection between its two
    reads."""

    def block(uow: UnitOfWork) -> list[int]:
        release = uow.releases.current_id()
        runs.backends.append(backend_in_transaction(db))
        if lose_on(len(runs.backends)):
            terminate_app_connections(db.migrator_url, db.name)
        return [r.revision_id for r in uow.knowledge.list_visible(release, limit=100)]

    return block


@pytest.fixture
def commit_ends_the_session(seeded: Seeded) -> Seeded:
    """Make COMMIT of any write transaction that locks a release pointer end its own session.

    The unit of work has no write repository, so the row the commit trips on is written by a row policy that the
    app role's SELECT ... FOR UPDATE meets. A deferred trigger on that row runs at COMMIT and ends the session."""
    with psycopg.connect(seeded.db.migrator_url) as conn:
        _ = conn.execute("CREATE TABLE commit_marker (n int)")
        _ = conn.execute(
            "CREATE FUNCTION end_my_session() RETURNS trigger LANGUAGE plpgsql SECURITY DEFINER AS"
            " $$ BEGIN PERFORM pg_terminate_backend(pg_backend_pid()); RETURN NULL; END $$"
        )
        _ = conn.execute(
            "CREATE CONSTRAINT TRIGGER lose_at_commit AFTER INSERT ON commit_marker"
            " DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION end_my_session()"
        )
        _ = conn.execute(
            "CREATE FUNCTION mark_commit() RETURNS boolean LANGUAGE plpgsql SECURITY DEFINER AS"
            " $$ BEGIN INSERT INTO commit_marker VALUES (1); RETURN true; END $$"
        )
        _ = conn.execute("ALTER TABLE release_pointers ENABLE ROW LEVEL SECURITY")
        _ = conn.execute("CREATE POLICY mark_on_read ON release_pointers USING (mark_commit())")
    return seeded


# The store.


def test_a_read_that_loses_its_connection_runs_again_on_a_new_connection(seeded: Seeded, store: PgStore) -> None:
    runs = Runs()

    seen = store.read(caller(), read_visible(seeded.db, runs, lose_on=first_run))

    assert seen == sorted(seeded.revisions[scope] for scope in BOB_SEES)
    assert len(runs.backends) == 2
    assert runs.backends[0] != runs.backends[1]


def test_a_read_that_keeps_its_connection_runs_once(seeded: Seeded, store: PgStore) -> None:
    runs = Runs()

    seen = store.read(caller(), read_visible(seeded.db, runs, lose_on=no_run))

    assert seen == sorted(seeded.revisions[scope] for scope in BOB_SEES)
    assert len(runs.backends) == 1


def test_a_second_loss_in_a_row_is_not_run_again(seeded: Seeded, store: PgStore) -> None:
    runs = Runs()

    with pytest.raises(StoreUnavailableError) as caught:
        _ = store.read(caller(), read_visible(seeded.db, runs, lose_on=every_run))

    assert caught.value.retryable is True
    assert len(runs.backends) == 2


def test_a_read_block_that_tries_to_write_is_not_run_again(store: PgStore) -> None:
    # The transaction is read-only, so the server refuses the row lock; nothing was lost.
    ran: list[int] = []

    def block(uow: UnitOfWork) -> int:
        ran.append(1)
        return uow.commit_release_lock()

    with pytest.raises(StoreError) as caught:
        _ = store.read(caller(), block)

    assert caught.value.sqlstate == "25006"
    assert ran == [1]


def test_a_failure_of_the_block_itself_is_not_run_again(store: PgStore) -> None:
    ran: list[int] = []

    def block(uow: UnitOfWork) -> object:
        ran.append(1)
        return uow.knowledge.list_visible(uow.releases.current_id(), limit=0)

    with pytest.raises(ValueError, match="limit"):
        _ = store.read(caller(), block)

    assert ran == [1]


def test_a_write_that_loses_its_connection_inside_its_block_is_not_run_again(seeded: Seeded, store: PgStore) -> None:
    with pytest.raises(StoreUnavailableError) as caught, store.write_tx(caller()) as uow:
        uow.commit_release_lock()
        terminate_app_connections(seeded.db.migrator_url, seeded.db.name)
        _ = uow.releases.current_id()

    assert caught.value.retryable is False
    assert runs_again(caught.value, 1) is False


def test_a_write_that_loses_its_connection_during_commit_is_not_run_again(
    commit_ends_the_session: Seeded, store: PgStore
) -> None:
    with pytest.raises(ConnectionLostError) as caught, store.write_tx(caller()) as uow:
        uow.commit_release_lock()

    assert caught.value.retryable is False
    assert runs_again(caught.value, 1) is False


# The rule, for each kind of failure a read can end with. A read-only block that lost its connection runs again
# once; nothing else does.

RULE_CASES: list[tuple[str, StoreError, int, bool]] = [
    ("lost-in-a-read-first-run", ConnectionLostError("lost", retryable=True), 1, True),
    ("lost-in-a-read-second-run", ConnectionLostError("lost", retryable=True), 2, False),
    ("lost-in-a-write", ConnectionLostError("lost", retryable=False), 1, False),
    ("no-free-connection", StoreUnavailableError("no connection", retryable=True), 1, False),
    ("pool-closed", StoreUnavailableError("closed", retryable=False), 1, False),
    ("lock-timeout", LockTimeoutError("lock", sqlstate="55P03"), 1, False),
    ("refused-statement", StoreError("refused", sqlstate="25006"), 1, False),
]


@pytest.mark.parametrize(
    ("failure", "runs", "expected"), [case[1:] for case in RULE_CASES], ids=[case[0] for case in RULE_CASES]
)
def test_only_a_read_that_lost_its_connection_runs_again_and_only_once(
    failure: StoreError, runs: int, expected: bool
) -> None:
    assert runs_again(failure, runs) is expected


# What a tool caller sees.

TOOLS = ("read_revisions", "lock_release")


def build_mcp(store: PgStore, db: DbUnderTest, lose_on: Callable[[int], bool]) -> DureMCPServer:
    mcp = DureMCPServer(MemoryAudit(), {**TOOL_RULES, **dict.fromkeys(TOOLS, READ)})
    runs = Runs()

    # The store is seeded for other principals than the token's, so the tools use a seeded caller.
    @mcp.tool()
    def read_revisions(ctx: Context) -> dict[str, list[int]]:
        return {"revisions": store.read(caller(), read_visible(db, runs, lose_on=lose_on))}

    @mcp.tool()
    def lock_release(ctx: Context) -> dict[str, int]:
        with store.write_tx(caller()) as uow:
            return {"release": uow.commit_release_lock()}

    return mcp


@pytest.fixture
def tool_client(seeded: Seeded, store: PgStore, world: World, request: pytest.FixtureRequest) -> Iterator[TestClient]:
    lose_on: Callable[[int], bool] = request.param
    app = create_app(world.verifier, build_mcp(store, seeded.db, lose_on))
    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        yield client


def call_tool(client: TestClient, world: World, tool: str) -> JsonObject:
    response = client.post(
        MCP_PATH,
        json={"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": tool, "arguments": {}}},
        headers={
            "Accept": "application/json, text/event-stream",
            "Content-Type": "application/json",
            "Authorization": f"Bearer {world.issue()}",
        },
    )
    assert response.status_code == 200
    return json_object(response.json()["result"])


@pytest.mark.parametrize("tool_client", [first_run], indirect=True)
def test_a_tool_whose_read_loses_its_connection_once_gets_its_result(
    tool_client: TestClient, world: World, seeded: Seeded
) -> None:
    result = call_tool(tool_client, world, "read_revisions")

    assert result["isError"] is False
    assert result["structuredContent"] == {"revisions": sorted(seeded.revisions[scope] for scope in BOB_SEES)}


@pytest.mark.parametrize("tool_client", [every_run], indirect=True)
def test_a_tool_whose_read_loses_its_connection_twice_gets_a_retryable_envelope(
    tool_client: TestClient, world: World
) -> None:
    result = call_tool(tool_client, world, "read_revisions")

    assert result["isError"] is True
    assert result["structuredContent"] == {
        "error_code": "STORE_UNAVAILABLE",
        "message": "the database is unavailable; the same call may be sent again",
        "retryable": True,
        "details": {"new_change_set_id": None, "retry_after_s": None, "field": None},
    }


@pytest.mark.parametrize("tool_client", [no_run], indirect=True)
def test_a_tool_whose_write_loses_its_connection_during_commit_is_not_told_to_retry(
    commit_ends_the_session: Seeded, tool_client: TestClient, world: World, caplog: pytest.LogCaptureFixture
) -> None:
    # The write may have committed, so the caller gets only that the tool failed: no envelope, nothing retryable.
    result = call_tool(tool_client, world, "lock_release")

    assert result["isError"] is True
    assert result.get("structuredContent") is None
    assert json_object(json_list(result["content"])[0])["text"] == "Error executing tool lock_release"
    assert logged_tool_failures(caplog) == [ConnectionLostError]


def logged_tool_failures(caplog: pytest.LogCaptureFixture) -> list[type[BaseException]]:
    """The class of what each crashed tool raised, from the server log."""
    return [
        type(record.exc_info[1].__cause__)
        for record in caplog.records
        if record.exc_info is not None and record.exc_info[1] is not None and record.exc_info[1].__cause__ is not None
    ]
