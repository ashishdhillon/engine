"""The ledger sink on Postgres: each paid model call's row is inserted into llm_usage_ledger in a short transaction of
its own.

It is not a unit of work bound to a caller. The model adapters write the row after the call, with no transaction
open and no caller in hand; the row names its own org and scope, which the adapter took from the scope the call was
made for. It inserts and reads nothing back, so there is no scope filter to apply.
"""

import math

import psycopg
from psycopg import sql

from dure_mem.infra.postgres.pool import Pool
from dure_mem.infra.postgres.session import store_error
from dure_mem.ports.ledger import LedgerRow, LedgerSink

_INSERT = sql.SQL(
    """INSERT INTO llm_usage_ledger (
         org_id, scope_type, owner_id, record_id, model, purpose, input_tokens, output_tokens, cached_tokens,
         estimated_usd, usd_is_estimate, price_table_id, prompt_hmac)
       VALUES (
         %(org_id)s, %(scope_type)s, %(owner_id)s, %(record_id)s, %(model)s, %(purpose)s, %(input_tokens)s,
         %(output_tokens)s, %(cached_tokens)s, %(estimated_usd)s, %(usd_is_estimate)s, %(price_table_id)s,
         %(prompt_hmac)s)"""
)


def pg_ledger_sink(pool: Pool) -> LedgerSink:
    """A LedgerSink that inserts each row on a connection from pool and commits it before returning.

    Raises ValueError, before taking a connection, for a cost that is not finite: Postgres would store NaN in the
    numeric column, and the CHECK that the cost is not negative passes it. A database failure leaves as a
    StoreError that does not repeat the row. A write is never retried: a connection lost during the commit may have
    committed it, and a second insert would count the call twice.
    """

    def write(row: LedgerRow) -> None:
        if not math.isfinite(row.estimated_usd):
            raise ValueError(f"estimated_usd must be finite, got {row.estimated_usd!r}")
        params = {
            "org_id": row.org_id,
            "scope_type": row.scope_type,
            "owner_id": row.owner_id,
            "record_id": row.record_id,
            "model": row.model,
            "purpose": row.purpose,
            "input_tokens": row.input_tokens,
            "output_tokens": row.output_tokens,
            "cached_tokens": row.cached_tokens,
            "estimated_usd": row.estimated_usd,
            "usd_is_estimate": row.usd_is_estimate,
            "price_table_id": row.price_table_id,
            "prompt_hmac": row.prompt_hmac,
        }
        try:
            conn = pool.getconn()
        except psycopg.Error as e:
            raise store_error(e, broken=False, writing=False) from e
        try:
            # transaction() commits when the block ends and rolls back when it raises, so the connection goes back
            # to the pool idle either way.
            with conn.transaction():
                _ = conn.execute(_INSERT, params)
        except psycopg.Error as e:
            # The driver's message can repeat the row, HMAC included; store_error keeps only its class and sqlstate.
            raise store_error(e, broken=conn.broken, writing=True) from None
        finally:
            pool.putconn(conn)

    return write
