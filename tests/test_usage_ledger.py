"""The Postgres ledger sink: one llm_usage_ledger row per call, written with the app role."""

import json
import math
from collections.abc import Iterator, Mapping
from dataclasses import asdict, replace
from datetime import UTC, datetime
from decimal import Decimal

import psycopg
import pytest
from psycopg.rows import dict_row

from dure_mem.config import LlmSettings
from dure_mem.domain.models import ScopeRef
from dure_mem.errors import StoreError, StoreUnavailableError
from dure_mem.infra.postgres.pool import Pool, open_pool
from dure_mem.infra.postgres.usage_ledger import pg_ledger_sink
from dure_mem.infra.upstage.llm_client import SolarLlm, hmac_sha256
from dure_mem.infra.upstage.transport import HttpResponse
from dure_mem.ports.ledger import LedgerPurpose, LedgerRow
from dure_mem.ports.llm import ExistingKnowledgeBrief, ExtractedClaimDraft
from tests.db import DbUnderTest
from tests.store_db import ONE_CONNECTION, TEST_SETTINGS

HMAC = bytes.fromhex("8f3a" * 16)
# Postgres cuts a long value short in an error's detail, so only the start of the HMAC is sure to appear there.
HMAC_START = "8f3a8f3a8f3a8f3a"
ROW = LedgerRow(
    org_id="acme-org",
    scope_type="team",
    owner_id="team-a",
    record_id=None,
    model="solar-mini-4-5-261203",
    purpose="judge",
    input_tokens=1000,
    output_tokens=200,
    cached_tokens=30,
    estimated_usd=0.000123,
    usd_is_estimate=False,
    price_table_id="solar-mini-4-5/list",
    prompt_hmac=HMAC,
)
# Every column the sink writes; call_id and created_at are Postgres's.
COLUMNS = (
    "org_id, scope_type, owner_id, record_id, model, purpose, input_tokens, output_tokens, cached_tokens,"
    " estimated_usd, usd_is_estimate, price_table_id, prompt_hmac"
)


@pytest.fixture
def pool(fresh_db: DbUnderTest) -> Iterator[Pool]:
    """An app-role pool: the sink writes as the runtime role, not as the table owner."""
    app_pool = open_pool(fresh_db.app_url, TEST_SETTINGS)
    try:
        yield app_pool
    finally:
        app_pool.close()


def stored(db: DbUnderTest) -> list[dict[str, object]]:
    with psycopg.connect(db.migrator_url) as conn, conn.cursor(row_factory=dict_row) as cur:
        return cur.execute(f"SELECT call_id, created_at, {COLUMNS} FROM llm_usage_ledger ORDER BY call_id").fetchall()


def raw_record(db: DbUnderTest) -> int:
    with psycopg.connect(db.migrator_url) as conn:
        row = conn.execute(
            "INSERT INTO raw_records (org_id, scope_type, owner_id, source_kind, content_hmac, hmac_key_id)"
            " VALUES ('acme-org', 'team', 'team-a', 'mcp_record', '\\x00', 'k1') RETURNING record_id"
        ).fetchone()
    assert row is not None
    record_id = row[0]
    assert isinstance(record_id, int)
    return record_id


def test_a_row_is_stored_as_given(pool: Pool, fresh_db: DbUnderTest) -> None:
    pg_ledger_sink(pool)(ROW)

    (row,) = stored(fresh_db)
    assert {k: v for k, v in row.items() if k not in {"call_id", "created_at"}} == {
        "org_id": "acme-org",
        "scope_type": "team",
        "owner_id": "team-a",
        "record_id": None,
        "model": "solar-mini-4-5-261203",
        "purpose": "judge",
        "input_tokens": 1000,
        "output_tokens": 200,
        "cached_tokens": 30,
        "estimated_usd": Decimal("0.000123"),
        "usd_is_estimate": False,
        "price_table_id": "solar-mini-4-5/list",
        "prompt_hmac": HMAC,
    }


def test_postgres_fills_the_call_id_and_the_time(pool: Pool, fresh_db: DbUnderTest) -> None:
    pg_ledger_sink(pool)(ROW)

    (row,) = stored(fresh_db)
    assert isinstance(row["call_id"], int)
    assert isinstance(row["created_at"], datetime)


@pytest.mark.parametrize("purpose", ["extract", "judge", "embed"])
def test_each_purpose_is_stored(pool: Pool, fresh_db: DbUnderTest, purpose: LedgerPurpose) -> None:
    pg_ledger_sink(pool)(replace(ROW, purpose=purpose))

    (row,) = stored(fresh_db)
    assert row["purpose"] == purpose


def test_an_estimate_is_marked_as_one(pool: Pool, fresh_db: DbUnderTest) -> None:
    pg_ledger_sink(pool)(replace(ROW, usd_is_estimate=True))

    (row,) = stored(fresh_db)
    assert row["usd_is_estimate"] is True


def test_the_record_id_of_an_existing_record_is_kept(pool: Pool, fresh_db: DbUnderTest) -> None:
    record_id = raw_record(fresh_db)

    pg_ledger_sink(pool)(replace(ROW, record_id=record_id))

    (row,) = stored(fresh_db)
    assert row["record_id"] == record_id


def test_each_call_is_its_own_row(pool: Pool, fresh_db: DbUnderTest) -> None:
    sink = pg_ledger_sink(pool)

    sink(ROW)
    sink(ROW)

    assert len(stored(fresh_db)) == 2


@pytest.mark.parametrize("usd", [math.nan, math.inf, -math.inf], ids=["nan", "inf", "-inf"])
def test_a_cost_that_is_not_finite_is_refused_and_not_written(pool: Pool, fresh_db: DbUnderTest, usd: float) -> None:
    with pytest.raises(ValueError, match="estimated_usd must be finite"):
        pg_ledger_sink(pool)(replace(ROW, estimated_usd=usd))

    assert stored(fresh_db) == []


def test_a_record_id_that_does_not_exist_is_refused_and_not_written(pool: Pool, fresh_db: DbUnderTest) -> None:
    with pytest.raises(StoreError) as caught:
        pg_ledger_sink(pool)(replace(ROW, record_id=999_999))

    assert caught.value.sqlstate == "23503"  # foreign_key_violation
    assert stored(fresh_db) == []


def test_a_refused_row_does_not_reach_the_error_text(pool: Pool, fresh_db: DbUnderTest) -> None:
    refused = replace(ROW, input_tokens=-1)
    # The driver's own message for this insert repeats the failing row, the start of the HMAC included, so the case
    # is exercised.
    placeholders = ", ".join(f"%({name})s" for name in COLUMNS.split(", "))
    with psycopg.connect(fresh_db.app_url) as conn, pytest.raises(psycopg.errors.CheckViolation) as driver:
        _ = conn.execute(f"INSERT INTO llm_usage_ledger ({COLUMNS}) VALUES ({placeholders})", asdict(refused))
    assert HMAC_START in str(driver.value)

    with pytest.raises(StoreError) as caught:
        pg_ledger_sink(pool)(refused)

    assert caught.value.sqlstate == "23514"  # check_violation
    assert HMAC_START not in str(caught.value)


def test_a_refused_row_keeps_the_driver_error_out_of_the_chain(pool: Pool) -> None:
    with pytest.raises(StoreError) as caught:
        pg_ledger_sink(pool)(replace(ROW, input_tokens=-1))

    # A handler that walks the chain, such as an error reporter, finds no driver error and so no row.
    assert caught.value.__cause__ is None
    assert caught.value.__context__ is None


def test_a_connection_lost_during_the_commit_is_not_retryable(pool: Pool, fresh_db: DbUnderTest) -> None:
    """The commit may have run before the loss, so the caller must not write the row again."""
    # A deferred trigger runs at COMMIT; this one ends the session that is committing.
    with psycopg.connect(fresh_db.migrator_url) as conn:
        _ = conn.execute(
            "CREATE FUNCTION end_my_session() RETURNS trigger LANGUAGE plpgsql SECURITY DEFINER AS"
            " $$ BEGIN PERFORM pg_terminate_backend(pg_backend_pid()); RETURN NULL; END $$"
        )
        _ = conn.execute(
            "CREATE CONSTRAINT TRIGGER lose_at_commit AFTER INSERT ON llm_usage_ledger"
            " DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION end_my_session()"
        )

    with pytest.raises(StoreUnavailableError) as caught:
        pg_ledger_sink(pool)(ROW)

    assert caught.value.retryable is False


def test_no_free_connection_in_time_is_retryable(fresh_db: DbUnderTest) -> None:
    """Nothing was sent, so the caller may write the row again."""
    one = open_pool(fresh_db.app_url, replace(ONE_CONNECTION, checkout_timeout_s=0.3))
    held = one.getconn()
    try:
        with pytest.raises(StoreUnavailableError) as caught:
            pg_ledger_sink(one)(ROW)
    finally:
        one.putconn(held)
        one.close()

    assert caught.value.retryable is True
    assert stored(fresh_db) == []


def test_a_refused_row_leaves_the_connection_ready_for_the_next_row(fresh_db: DbUnderTest) -> None:
    """With one connection, the next write certainly reuses the one the refused write rolled back."""
    one = open_pool(fresh_db.app_url, ONE_CONNECTION)
    try:
        sink = pg_ledger_sink(one)
        with pytest.raises(StoreError):
            sink(replace(ROW, input_tokens=-1))

        sink(ROW)
    finally:
        one.close()

    (row,) = stored(fresh_db)
    assert row["input_tokens"] == 1000


def test_a_closed_pool_gives_a_store_error_that_is_not_retryable(fresh_db: DbUnderTest) -> None:
    closed = open_pool(fresh_db.app_url, TEST_SETTINGS)
    closed.close()

    with pytest.raises(StoreUnavailableError) as caught:
        pg_ledger_sink(closed)(ROW)

    assert caught.value.retryable is False


# The sink behind the Solar adapter


def judge_answer() -> HttpResponse:
    content = {
        "verdict": "update",
        "target_revision_id": 7,
        "confidence": 0.9,
        "conditions_preserved": True,
        "rationale_code": "value_changed",
    }
    body = {
        "model": "solar-mini-4-5-261203",
        "choices": [{"message": {"content": json.dumps(content)}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1000, "completion_tokens": 200},
    }
    return HttpResponse(200, {}, json.dumps(body).encode())


def test_a_solar_call_writes_its_row_through_the_sink(pool: Pool, fresh_db: DbUnderTest) -> None:
    sent: list[bytes] = []

    def transport(url: str, headers: Mapping[str, str], body: bytes, timeout: float) -> HttpResponse:
        sent.append(body)
        return judge_answer()

    key = b"test-hmac-key"
    llm = SolarLlm(
        LlmSettings("test-key", budget_usd=1.0),
        prompt_hmac=hmac_sha256(key),
        ledger=pg_ledger_sink(pool),
        transport=transport,
        clock=lambda: datetime(2026, 12, 20, tzinfo=UTC),
    )
    _ = llm.compare_claim(
        ExtractedClaimDraft("Deploys freeze on Fridays", "Deploys freeze on Fridays", ()),
        [ExistingKnowledgeBrief(7, "Deploys freeze on Thursdays", "Deploys freeze on Thursdays", ())],
        scope=ScopeRef("acme-org", "team", "team-a"),
    )

    (row,) = stored(fresh_db)
    (body,) = sent
    assert (row["org_id"], row["scope_type"], row["owner_id"]) == ("acme-org", "team", "team-a")
    assert row["purpose"] == "judge"
    assert (row["input_tokens"], row["output_tokens"]) == (1000, 200)
    assert row["price_table_id"] == "solar-mini-4-5/list"
    assert row["prompt_hmac"] == hmac_sha256(key)(body)
