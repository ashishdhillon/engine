"""The TokenStore port on the app role's pool: the lookup behind every request's authentication.

It runs before the request has a caller, so it cannot be a unit of work bound to one. It reads only the row whose
digest the bearer token gives, and the principal that row names.
"""

import psycopg
from psycopg import sql
from psycopg.rows import dict_row

from dure_mem.domain.principals import PrincipalRecord
from dure_mem.infra.postgres.pool import Pool
from dure_mem.infra.postgres.session import store_error
from dure_mem.ports.tokens import TokenMatch, TokenRecord

# One statement for both rows, so the token and its principal come from one snapshot. LEFT JOIN keeps a token
# whose principal is missing, which the foreign key should prevent, so the verifier can log its token id.
_FIND = sql.SQL(
    """SELECT t.token_id, t.org_id, t.principal_id, t.kind, t.scopes, t.expires_at, t.revoked_at,
              t.last_used_at, t.created_by, t.created_at, p.team_id, p.role
         FROM api_tokens t
         LEFT JOIN principals p ON p.org_id = t.org_id AND p.principal_id = t.principal_id
        WHERE t.token_hash = %(token_hash)s"""
)


class PgTokenStore:
    """Takes one pooled connection per lookup and returns it. Safe to call from several threads at once, as the
    pool is."""

    def __init__(self, pool: Pool) -> None:
        self._pool: Pool = pool

    def find_token(self, token_hash: bytes) -> TokenMatch | None:
        try:
            with self._pool.connection() as conn:
                try:
                    with conn.cursor(row_factory=dict_row) as cur:
                        _ = cur.execute(_FIND, {"token_hash": token_hash})
                        row = cur.fetchone()
                except psycopg.Error as e:
                    # A session the server ended is a lost connection, retryable like in the store's transactions.
                    raise store_error(e, broken=conn.broken, writing=False) from e
        except psycopg.Error as e:  # no connection to begin with, such as a pool timeout
            raise store_error(e, broken=False, writing=False) from e
        if row is None:
            return None
        team_id, role = row.pop("team_id"), row.pop("role")
        principal = None if team_id is None else PrincipalRecord(row["principal_id"], team_id, role)
        return TokenMatch(TokenRecord.from_row(**row), principal)
