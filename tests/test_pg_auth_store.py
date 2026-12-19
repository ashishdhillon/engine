"""The Postgres token store and audit writer, with the app role: one statement finds a token and its principal,
nothing is cached, and a refused tool call leaves one committed audit row."""

from collections.abc import Iterator
from datetime import UTC, datetime
from typing import LiteralString

import psycopg
import pytest

from dure_mem.adapters.mcp.auth import TokenVerifier
from dure_mem.domain.models import CallerPrincipal
from dure_mem.domain.principals import PrincipalRecord
from dure_mem.domain.tokens import IssuedToken
from dure_mem.errors import StoreUnavailableError
from dure_mem.infra.postgres.entry_audit import PgEntryAudit
from dure_mem.infra.postgres.pool import Pool
from dure_mem.infra.postgres.token_store import PgTokenStore
from dure_mem.infra.postgres.uow import PgStore
from dure_mem.ports.tokens import TokenMatch, TokenRecord, TokenStore
from tests.db import DbUnderTest
from tests.store_db import open_store

CREATED = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
REVOKED = datetime(2026, 12, 2, 9, 0, tzinfo=UTC)


def migrator(db: DbUnderTest, statement: LiteralString, *params: object) -> list[tuple[object, ...]]:
    with psycopg.connect(db.migrator_url) as conn:
        cur = conn.execute(statement, params)
        return cur.fetchall() if cur.description is not None else []


def add_token(db: DbUnderTest, token_id: str, *, revoked_at: datetime | None = None) -> str:
    token = IssuedToken.new()
    _ = migrator(
        db,
        "INSERT INTO api_tokens (token_id, token_hash, org_id, principal_id, kind, scopes, revoked_at, created_by,"
        " created_at) VALUES (%s, %s, 'acme', 'bob', 'human', '{memory:read,memory:write:team}', %s, 'dure_migrator', %s)",
        token_id,
        token.digest,
        revoked_at,
        CREATED,
    )
    return token.plaintext


@pytest.fixture
def db(fresh_db: DbUnderTest) -> DbUnderTest:
    _ = migrator(fresh_db, "INSERT INTO principals (org_id, principal_id, team_id, role) VALUES ('acme', 'bob', 'core', 'member')")
    return fresh_db


@pytest.fixture
def pool_and_store(db: DbUnderTest) -> Iterator[tuple[PgStore, Pool]]:
    with open_store(db.app_url) as opened:
        yield opened


@pytest.fixture
def tokens(pool_and_store: tuple[PgStore, Pool]) -> PgTokenStore:
    return PgTokenStore(pool_and_store[1])


def find(tokens: TokenStore, plaintext: str) -> TokenMatch | None:
    return tokens.find_token(IssuedToken.digest_of(plaintext))


def test_a_token_is_found_with_its_principal(db: DbUnderTest, tokens: PgTokenStore) -> None:
    plaintext = add_token(db, "tok-1")
    assert find(tokens, plaintext) == TokenMatch(
        TokenRecord(
            token_id="tok-1",
            org_id="acme",
            principal_id="bob",
            kind="human",
            scopes=frozenset({"memory:read", "memory:write:team"}),
            expires_at=None,
            revoked_at=None,
            last_used_at=None,
            created_by="dure_migrator",
            created_at=CREATED,
        ),
        PrincipalRecord("bob", "core", "member"),
    )


def test_an_unknown_digest_finds_nothing(db: DbUnderTest, tokens: PgTokenStore) -> None:
    _ = add_token(db, "tok-1")
    assert find(tokens, "dure_never-issued") is None


def test_a_revoked_token_is_found_with_its_revocation(db: DbUnderTest, tokens: PgTokenStore) -> None:
    match = find(tokens, add_token(db, "tok-1", revoked_at=REVOKED))
    assert match is not None
    assert match.token.revoked_at == REVOKED


def test_a_role_change_applies_to_the_next_lookup(db: DbUnderTest, tokens: PgTokenStore) -> None:
    plaintext = add_token(db, "tok-1")
    _ = find(tokens, plaintext)
    _ = migrator(db, "UPDATE principals SET role = 'reviewer' WHERE org_id = 'acme' AND principal_id = 'bob'")
    match = find(tokens, plaintext)
    assert match is not None
    assert match.principal == PrincipalRecord("bob", "core", "reviewer")


def test_a_revocation_applies_to_the_next_lookup(db: DbUnderTest, tokens: PgTokenStore) -> None:
    plaintext = add_token(db, "tok-1")
    _ = find(tokens, plaintext)
    _ = migrator(db, "UPDATE api_tokens SET revoked_at = %s WHERE token_id = 'tok-1'", REVOKED)
    match = find(tokens, plaintext)
    assert match is not None
    assert match.token.revoked_at == REVOKED


def test_a_demoted_principal_token_loses_the_scopes_above_the_new_cap(db: DbUnderTest, tokens: PgTokenStore) -> None:
    _ = migrator(db, "UPDATE principals SET role = 'reviewer' WHERE org_id = 'acme' AND principal_id = 'bob'")
    token = IssuedToken.new()
    _ = migrator(
        db,
        "INSERT INTO api_tokens (token_id, token_hash, org_id, principal_id, kind, scopes, created_by)"
        " VALUES ('tok-r', %s, 'acme', 'bob', 'human', '{memory:read,memory:decide}', 'dure_migrator')",
        token.digest,
    )
    verifier = TokenVerifier(tokens)
    assert verifier.verify([f"Bearer {token.plaintext}"]).scopes == {"memory:read", "memory:decide"}
    _ = migrator(db, "UPDATE principals SET role = 'member' WHERE org_id = 'acme' AND principal_id = 'bob'")
    assert verifier.verify([f"Bearer {token.plaintext}"]).scopes == {"memory:read"}


def test_a_connection_lost_during_the_lookup_is_a_retryable_unavailable_store(
    db: DbUnderTest, tokens: PgTokenStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The server ends the session after the pool handed the connection out, so the pool's own check cannot catch
    it, as in a database restart or failover."""
    plaintext = add_token(db, "tok-1")
    execute = psycopg.Cursor.execute

    def ended_then_execute(self: psycopg.Cursor[object], query: object, *args: object, **kwargs: object) -> object:
        # Only the lookup itself; the migrator's own statement goes through this method too.
        if "api_tokens" in str(query):
            monkeypatch.setattr(psycopg.Cursor, "execute", execute)
            _ = migrator(db, "SELECT pg_terminate_backend(%s)", self.connection.info.backend_pid)
        return execute(self, query, *args, **kwargs)  # pyright: ignore[reportCallIssue, reportArgumentType, reportUnknownVariableType]

    monkeypatch.setattr(psycopg.Cursor, "execute", ended_then_execute)
    with pytest.raises(StoreUnavailableError) as caught:
        _ = find(tokens, plaintext)
    assert caught.value.retryable is True


def test_the_token_and_its_principal_are_read_in_one_statement(
    db: DbUnderTest, tokens: PgTokenStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    plaintext = add_token(db, "tok-1")
    statements: list[str] = []
    execute = psycopg.Cursor.execute

    def recording(self: psycopg.Cursor[object], query: object, *args: object, **kwargs: object) -> object:
        statements.append(str(query))
        return execute(self, query, *args, **kwargs)  # pyright: ignore[reportCallIssue, reportArgumentType, reportUnknownVariableType]

    monkeypatch.setattr(psycopg.Cursor, "execute", recording)
    _ = find(tokens, plaintext)
    reads = [s for s in statements if "api_tokens" in s or "principals" in s]
    assert len(reads) == 1
    assert "principals" in reads[0]


def test_a_refused_call_leaves_one_committed_audit_row(db: DbUnderTest, pool_and_store: tuple[PgStore, Pool]) -> None:
    bob = CallerPrincipal("acme", "bob", "core", "member", "human", frozenset({"memory:read"}))
    PgEntryAudit(pool_and_store[0]).record_entry_rejection(bob, "memory_policy", "rejected_scope", "INSUFFICIENT_SCOPE")
    rows = migrator(
        db,
        "SELECT org_id, actor_principal_id, actor_role, tool, target_kind, target_id, result, error_code"
        " FROM decision_audit_log",
    )
    assert rows == [("acme", "bob", "member", "memory_policy", "query", "-", "rejected_scope", "INSUFFICIENT_SCOPE")]
