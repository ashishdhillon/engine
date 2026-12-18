"""Migration 002, embed_cache, the revision index written at confirm, nearest-neighbour search and the startup check
that stored vectors belong to the configured model."""

from __future__ import annotations

from typing import LiteralString

import psycopg
import pytest

from dure_mem.domain.models import ScopeRef
from dure_mem.domain.terms import index_terms, passage_text
from dure_mem.domain.text_norm import embed_text_hmac
from dure_mem.errors import (
    CommitRefusedError,
    EmbeddingModelError,
    IndexInputMissingError,
    StoreAccessError,
    StoreError,
)
from dure_mem.infra.hash_embedder import HASH_MODEL, hash_vector
from dure_mem.infra.postgres.embedding_check import verify_embedding_model
from dure_mem.infra.postgres.uow import PgStore
from dure_mem.ports.embedder import EMBEDDING_DIM, Vector
from dure_mem.ports.store import LineageInput
from tests.db import DbUnderTest
from tests.store_db import Seeded, add_revision, caller, current_release

KEY = b"k" * 32
OTHER_MODEL = "other-embedding-1024"
BOB = ScopeRef("acme-org", "personal", "bob")
TEAM_A = ScopeRef("acme-org", "team", "team-a")
ORG = ScopeRef("acme-org", "org", "*")
CAROL = ScopeRef("acme-org", "personal", "carol")  # bob's org, not visible to bob
GLOBEX_BOB = ScopeRef("globex-org", "personal", "bob")
FROM_RECORD = (LineageInput("record", "1"),)

FREEZE = passage_text("Deploys freeze on Fridays", [("env", "prod")])
LUNCH = passage_text("Lunch is served at noon", [])
# Values float32 holds exactly, so a stored vector reads back equal.
EXACT: Vector = tuple(((i % 7) - 3) * 0.25 + 0.125 for i in range(EMBEDDING_DIM))


def hmac_of(text: str) -> bytes:
    return embed_text_hmac(KEY, text)


def migrator_rows(db: DbUnderTest, query: LiteralString, *params: object) -> list[tuple[object, ...]]:
    with psycopg.connect(db.migrator_url) as conn:
        return conn.execute(query, params).fetchall()


def cache(store: PgStore, scope: ScopeRef, text: str, *, model: str = HASH_MODEL) -> None:
    with store.write_tx(caller()) as uow:
        uow.embed_cache.put(scope, model, hmac_of(text), hash_vector(text), lineage=FROM_RECORD)


def confirm(store: PgStore, revision_id: int, text: str, *, model: str = HASH_MODEL) -> None:
    with store.write_tx(caller()) as uow:
        _ = uow.commit_release_lock()
        uow.index.write_at_confirm(revision_id, model=model, text_hmac=hmac_of(text), terms=index_terms(text))


def index_fields(db: DbUnderTest, revision_id: int) -> tuple[object, ...]:
    (row,) = migrator_rows(
        db, "SELECT emb IS NOT NULL, emb_model, doc_len FROM knowledge_revisions WHERE revision_id = %s", revision_id
    )
    return row


def stored_terms(db: DbUnderTest, revision_id: int) -> dict[object, object]:
    rows = migrator_rows(db, "SELECT term, tf FROM revision_terms WHERE revision_id = %s", revision_id)
    return {term: tf for term, tf in rows}


# Schema


def test_the_stored_width_is_the_embedding_width(fresh_db: DbUnderTest) -> None:
    rows = migrator_rows(
        fresh_db,
        "SELECT c.relname::text, format_type(a.atttypid, a.atttypmod) FROM pg_attribute a"
        " JOIN pg_class c ON c.oid = a.attrelid"
        " WHERE c.relname IN ('knowledge_revisions', 'embed_cache') AND a.attname = 'emb' ORDER BY 1",
    )
    assert EMBEDDING_DIM == 1024
    assert rows == [("embed_cache", "vector(1024)"), ("knowledge_revisions", "vector(1024)")]


def test_embed_cache_holds_no_text(fresh_db: DbUnderTest) -> None:
    rows = migrator_rows(
        fresh_db,
        "SELECT column_name::text FROM information_schema.columns"
        " WHERE table_schema = 'public' AND table_name = 'embed_cache' ORDER BY ordinal_position",
    )
    assert [name for (name,) in rows] == ["org_id", "scope_type", "owner_id", "model", "text_hmac", "emb", "created_at"]


@pytest.mark.parametrize(
    "update",
    [
        "UPDATE knowledge_revisions SET emb_model = 'm' WHERE revision_id = %s",
        "UPDATE knowledge_revisions SET emb = array_fill(0.5, ARRAY[1024])::vector WHERE revision_id = %s",
    ],
    ids=["model-without-vector", "vector-without-model"],
)
def test_a_vector_and_its_model_are_set_together(seeded: Seeded, update: LiteralString) -> None:
    revision = seeded.revisions[BOB]
    with psycopg.connect(seeded.db.migrator_url) as conn, pytest.raises(psycopg.errors.CheckViolation):
        _ = conn.execute(update, (revision,))


# embed_cache


def test_a_cached_vector_reads_back(store: PgStore) -> None:
    with store.write_tx(caller()) as uow:
        uow.embed_cache.put(BOB, HASH_MODEL, hmac_of(FREEZE), EXACT, lineage=FROM_RECORD)
    with store.read_tx(caller()) as uow:
        assert uow.embed_cache.get(BOB, HASH_MODEL, hmac_of(FREEZE)) == EXACT
        assert uow.embed_cache.get(BOB, OTHER_MODEL, hmac_of(FREEZE)) is None
        assert uow.embed_cache.get(TEAM_A, HASH_MODEL, hmac_of(FREEZE)) is None
        assert uow.embed_cache.get(BOB, HASH_MODEL, hmac_of(LUNCH)) is None


def test_a_second_put_keeps_the_first_vector(store: PgStore) -> None:
    other: Vector = tuple(-value for value in EXACT)
    with store.write_tx(caller()) as uow:
        uow.embed_cache.put(BOB, HASH_MODEL, hmac_of(FREEZE), EXACT, lineage=FROM_RECORD)
    with store.write_tx(caller()) as uow:
        uow.embed_cache.put(BOB, HASH_MODEL, hmac_of(FREEZE), other, lineage=(LineageInput("record", "2"),))
    with store.read_tx(caller()) as uow:
        assert uow.embed_cache.get(BOB, HASH_MODEL, hmac_of(FREEZE)) == EXACT


def test_the_same_text_in_another_scope_is_another_row(store: PgStore, seeded: Seeded) -> None:
    for scope in (BOB, TEAM_A, ORG):
        cache(store, scope, FREEZE)
    rows = migrator_rows(seeded.db, "SELECT scope_type, owner_id FROM embed_cache ORDER BY 1, 2")
    assert rows == [("org", "*"), ("personal", "bob"), ("team", "team-a")]


def test_every_cache_row_has_its_lineage(store: PgStore, seeded: Seeded) -> None:
    with store.write_tx(caller()) as uow:
        uow.embed_cache.put(
            BOB, HASH_MODEL, hmac_of(FREEZE), EXACT, lineage=(LineageInput("record", "1"), LineageInput("claim", "7"))
        )
    cache(store, TEAM_A, FREEZE)
    edges = migrator_rows(
        seeded.db,
        "SELECT scope_type, owner_id, artifact_id, input_type, input_id FROM lineage_edges"
        " WHERE artifact_type = 'embed_cache' ORDER BY 1, 2, 4",
    )
    digest = hmac_of(FREEZE).hex()
    assert edges == [
        ("personal", "bob", f"personal:bob:{digest}:{HASH_MODEL}", "claim", "7"),
        ("personal", "bob", f"personal:bob:{digest}:{HASH_MODEL}", "record", "1"),
        ("team", "team-a", f"team:team-a:{digest}:{HASH_MODEL}", "record", "1"),
    ]


@pytest.mark.parametrize("scope", [CAROL, GLOBEX_BOB], ids=["other-member", "other-org"])
def test_a_hidden_scope_is_neither_written_nor_read(store: PgStore, seeded: Seeded, scope: ScopeRef) -> None:
    with pytest.raises(StoreAccessError), store.write_tx(caller()) as uow:
        uow.embed_cache.put(scope, HASH_MODEL, hmac_of(FREEZE), EXACT, lineage=FROM_RECORD)
    with pytest.raises(StoreAccessError), store.read_tx(caller()) as uow:
        _ = uow.embed_cache.get(scope, HASH_MODEL, hmac_of(FREEZE))
    assert migrator_rows(seeded.db, "SELECT count(*) FROM embed_cache") == [(0,)]


def test_a_caught_refusal_still_refuses_the_commit(store: PgStore, seeded: Seeded) -> None:
    with pytest.raises(CommitRefusedError), store.write_tx(caller()) as uow:
        uow.embed_cache.put(BOB, HASH_MODEL, hmac_of(LUNCH), EXACT, lineage=FROM_RECORD)
        with pytest.raises(StoreAccessError):
            uow.embed_cache.put(CAROL, HASH_MODEL, hmac_of(FREEZE), EXACT, lineage=FROM_RECORD)
    assert migrator_rows(seeded.db, "SELECT count(*) FROM embed_cache") == [(0,)]


@pytest.mark.parametrize(
    ("vector", "lineage", "text_hmac"),
    [
        (EXACT[:-1], FROM_RECORD, hmac_of(FREEZE)),
        ((0.0,) * EMBEDDING_DIM, FROM_RECORD, hmac_of(FREEZE)),
        ((float("nan"), *EXACT[1:]), FROM_RECORD, hmac_of(FREEZE)),
        ((float("inf"), *EXACT[1:]), FROM_RECORD, hmac_of(FREEZE)),
        (EXACT, (), hmac_of(FREEZE)),
        (EXACT, FROM_RECORD, b"short"),
    ],
    ids=["short-vector", "zero-vector", "nan", "inf", "no-lineage", "short-hmac"],
)
def test_a_bad_put_is_refused_before_it_writes(
    store: PgStore, seeded: Seeded, vector: Vector, lineage: tuple[LineageInput, ...], text_hmac: bytes
) -> None:
    with pytest.raises(ValueError), store.write_tx(caller()) as uow:
        uow.embed_cache.put(BOB, HASH_MODEL, text_hmac, vector, lineage=lineage)
    assert migrator_rows(seeded.db, "SELECT count(*) FROM embed_cache") == [(0,)]


# The index written at confirm


def test_confirm_writes_the_vector_model_length_and_terms(store: PgStore, seeded: Seeded) -> None:
    revision = seeded.revisions[BOB]
    cache(store, BOB, FREEZE)
    confirm(store, revision, FREEZE)
    terms = index_terms(FREEZE)
    assert index_fields(seeded.db, revision) == (True, HASH_MODEL, terms.total())
    assert stored_terms(seeded.db, revision) == dict(terms)


def test_a_missing_vector_rolls_back_the_whole_confirm(store: PgStore, seeded: Seeded) -> None:
    revision = seeded.revisions[BOB]
    with pytest.raises(IndexInputMissingError), store.write_tx(caller()) as uow:
        _ = uow.commit_release_lock()
        # Another write of the same transaction, standing in for the revision the confirm itself writes.
        uow.embed_cache.put(BOB, HASH_MODEL, hmac_of(LUNCH), hash_vector(LUNCH), lineage=FROM_RECORD)
        uow.index.write_at_confirm(revision, model=HASH_MODEL, text_hmac=hmac_of(FREEZE), terms=index_terms(FREEZE))
    assert index_fields(seeded.db, revision) == (False, None, 0)
    assert stored_terms(seeded.db, revision) == {}
    assert migrator_rows(seeded.db, "SELECT count(*) FROM embed_cache") == [(0,)]


def test_a_retry_after_caching_succeeds(store: PgStore, seeded: Seeded) -> None:
    revision = seeded.revisions[BOB]
    with pytest.raises(IndexInputMissingError):
        confirm(store, revision, FREEZE)
    cache(store, BOB, FREEZE)
    confirm(store, revision, FREEZE)
    assert index_fields(seeded.db, revision)[:2] == (True, HASH_MODEL)


def test_confirm_never_copies_a_vector_from_another_scope_or_model(store: PgStore, seeded: Seeded) -> None:
    revision = seeded.revisions[BOB]
    cache(store, TEAM_A, FREEZE)
    cache(store, BOB, FREEZE, model=OTHER_MODEL)
    with pytest.raises(IndexInputMissingError):
        confirm(store, revision, FREEZE)
    assert index_fields(seeded.db, revision) == (False, None, 0)


def test_a_revision_is_indexed_once(store: PgStore, seeded: Seeded) -> None:
    revision = seeded.revisions[BOB]
    cache(store, BOB, FREEZE)
    confirm(store, revision, FREEZE)
    with pytest.raises(StoreError, match="already indexed"):
        confirm(store, revision, FREEZE)


@pytest.mark.parametrize("scope", [CAROL, GLOBEX_BOB], ids=["other-member", "other-org"])
def test_a_hidden_revision_is_not_indexed(store: PgStore, seeded: Seeded, scope: ScopeRef) -> None:
    with pytest.raises(StoreError, match="does not exist or the caller may not see it"):
        confirm(store, seeded.revisions[scope], FREEZE)
    assert index_fields(seeded.db, seeded.revisions[scope]) == (False, None, 0)


def test_a_revision_that_is_not_active_is_not_indexed(store: PgStore, seeded: Seeded) -> None:
    with psycopg.connect(seeded.db.migrator_url) as conn:
        retracted = add_revision(conn, BOB, from_release=current_release(conn, "acme-org"), status="retracted")
    cache(store, BOB, FREEZE)
    with pytest.raises(StoreError, match="only an active revision"):
        confirm(store, retracted, FREEZE)


@pytest.mark.parametrize(
    "terms",
    [{"": 1}, {"freeze": 0}, {"freeze": True}, {"freeze": 1.0}],
    ids=["empty-term", "zero-count", "bool-count", "float-count"],
)
def test_bad_terms_are_refused(store: PgStore, seeded: Seeded, terms: dict[str, int]) -> None:
    cache(store, BOB, FREEZE)
    with pytest.raises(ValueError), store.write_tx(caller()) as uow:
        uow.index.write_at_confirm(seeded.revisions[BOB], model=HASH_MODEL, text_hmac=hmac_of(FREEZE), terms=terms)


# nearest


def test_nearest_is_closest_first_and_only_among_the_callers_live_revisions(store: PgStore, seeded: Seeded) -> None:
    near, far = seeded.revisions[BOB], seeded.revisions[TEAM_A]
    for scope, revision, text in ((BOB, near, FREEZE), (TEAM_A, far, LUNCH)):
        cache(store, scope, text)
        confirm(store, revision, text)
    with store.read_tx(caller()) as uow:
        found = uow.index.nearest(hash_vector(FREEZE), uow.releases.current_id(), model=HASH_MODEL, k=10)
    assert [n.revision_id for n in found] == [near, far]
    assert found[0].cosine_distance == pytest.approx(0.0, abs=1e-6)
    assert found[0].cosine_distance < found[1].cosine_distance


def test_nearest_honors_k(store: PgStore, seeded: Seeded) -> None:
    for scope, text in ((BOB, FREEZE), (TEAM_A, LUNCH)):
        cache(store, scope, text)
        confirm(store, seeded.revisions[scope], text)
    with store.read_tx(caller()) as uow:
        found = uow.index.nearest(hash_vector(FREEZE), uow.releases.current_id(), model=HASH_MODEL, k=1)
    assert [n.revision_id for n in found] == [seeded.revisions[BOB]]


@pytest.mark.parametrize(
    "change",
    [
        "UPDATE knowledge_revisions SET status = 'held', hold_reason = 'quote_lost' WHERE revision_id = %s",
        "UPDATE knowledge_revisions SET status = 'retracted' WHERE revision_id = %s",
    ],
    ids=["held", "retracted"],
)
def test_nearest_leaves_out_held_and_retracted_revisions(store: PgStore, seeded: Seeded, change: LiteralString) -> None:
    revision = seeded.revisions[BOB]
    cache(store, BOB, FREEZE)
    confirm(store, revision, FREEZE)
    with psycopg.connect(seeded.db.migrator_url) as conn:
        _ = conn.execute(change, (revision,))
    with store.read_tx(caller()) as uow:
        assert uow.index.nearest(hash_vector(FREEZE), uow.releases.current_id(), model=HASH_MODEL, k=10) == []


def test_nearest_leaves_out_hidden_scopes_and_other_models(store: PgStore, seeded: Seeded) -> None:
    # Indexed as the callers who own them; bob's caller then sees neither.
    for scope in (CAROL, GLOBEX_BOB):
        owner = caller(scope.org_id, scope.owner_id)
        with store.write_tx(owner) as uow:
            uow.embed_cache.put(scope, HASH_MODEL, hmac_of(FREEZE), hash_vector(FREEZE), lineage=FROM_RECORD)
            uow.index.write_at_confirm(
                seeded.revisions[scope], model=HASH_MODEL, text_hmac=hmac_of(FREEZE), terms=index_terms(FREEZE)
            )
    cache(store, BOB, FREEZE, model=OTHER_MODEL)
    confirm(store, seeded.revisions[BOB], FREEZE, model=OTHER_MODEL)
    with store.read_tx(caller()) as uow:
        release = uow.releases.current_id()
        assert uow.index.nearest(hash_vector(FREEZE), release, model=HASH_MODEL, k=10) == []
        assert [n.revision_id for n in uow.index.nearest(hash_vector(FREEZE), release, model=OTHER_MODEL, k=10)] == [
            seeded.revisions[BOB]
        ]


@pytest.mark.parametrize("k", [0, -1])
def test_nearest_needs_a_positive_k(store: PgStore, k: int) -> None:
    with pytest.raises(ValueError), store.read_tx(caller()) as uow:
        _ = uow.index.nearest(EXACT, uow.releases.current_id(), model=HASH_MODEL, k=k)


# The startup check


def test_the_model_check_passes_with_no_vectors_or_only_the_configured_model(store: PgStore, seeded: Seeded) -> None:
    with psycopg.connect(seeded.db.app_url) as conn:
        verify_embedding_model(conn, HASH_MODEL)
    cache(store, BOB, FREEZE)
    confirm(store, seeded.revisions[BOB], FREEZE)
    with psycopg.connect(seeded.db.app_url) as conn:
        verify_embedding_model(conn, HASH_MODEL)


def test_the_model_check_names_each_other_model_and_its_count(store: PgStore, seeded: Seeded) -> None:
    for scope, text in ((BOB, FREEZE), (TEAM_A, LUNCH)):
        cache(store, scope, text, model=OTHER_MODEL)
        confirm(store, seeded.revisions[scope], text, model=OTHER_MODEL)
    cache(store, ORG, FREEZE)
    confirm(store, seeded.revisions[ORG], FREEZE)
    with psycopg.connect(seeded.db.app_url) as conn, pytest.raises(EmbeddingModelError) as caught:
        verify_embedding_model(conn, HASH_MODEL)
    assert dict(caught.value.counts) == {OTHER_MODEL: 2}
    assert OTHER_MODEL in str(caught.value)
    assert HASH_MODEL in str(caught.value)
