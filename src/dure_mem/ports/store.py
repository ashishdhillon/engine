"""The store port: every query runs in a unit of work bound to an authenticated caller."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Literal, Protocol

from dure_mem.domain.models import (
    CallerPrincipal,
    InternalCapability,
    KnowledgeRevision,
    ScopeRef,
)
from dure_mem.ports.embedder import Vector

# What a derived row can be made from: the input_type values of lineage_edges.
LineageInputType = Literal["record", "claim", "change_set", "revision"]


@dataclass(frozen=True)
class LineageInput:
    """One row an artifact was derived from, for lineage_edges. Deletion follows these edges to find what to
    remove with the row."""

    input_type: LineageInputType
    input_id: str


@dataclass(frozen=True)
class Neighbour:
    revision_id: int
    cosine_distance: float  # 0 for the same direction, up to 2 for the opposite one


class ReleaseReader(Protocol):
    def current_id(self) -> int:
        """The caller's org release that the request pins. Read it once at the start of a request and pass it
        to every query of that request."""
        ...


class KnowledgeReader(Protocol):
    """Reads only active revisions that are live at the given release and visible to the caller."""

    def list_visible(self, release_id: int, *, limit: int) -> list[KnowledgeRevision]: ...

    def get(self, revision_id: int, release_id: int) -> KnowledgeRevision | None:
        """None both when the revision does not exist and when the caller may not see it."""
        ...


class EmbedCache(Protocol):
    """Passage vectors found by the HMAC of the passage text, so the cache never holds the text. A row belongs to one
    scope and one model: the same text in another scope, or under another model, is another row.

    Both methods raise StoreAccessError, refusing the commit, when the caller may not see scope.
    """

    def get(self, scope: ScopeRef, model: str, text_hmac: bytes) -> Vector | None: ...

    def put(
        self, scope: ScopeRef, model: str, text_hmac: bytes, emb: Vector, *, lineage: Sequence[LineageInput]
    ) -> None:
        """Store emb unless a vector is already there for the same key, and record each lineage input. lineage must
        name at least one input, so deletion can find every cache row."""
        ...


class RevisionIndex(Protocol):
    """The search fields of a revision: its vector and model, its term counts and its length in terms."""

    def write_at_confirm(self, revision_id: int, *, model: str, text_hmac: bytes, terms: Mapping[str, int]) -> None:
        """Index an active revision the caller may see, in the confirming transaction: copy the cached vector of its
        passage, under model, from embed_cache in the revision's own scope, and write terms to revision_terms. It
        makes no network call. Raises IndexInputMissingError when the cache has no such vector, and StoreError when
        the revision is missing, hidden, not active or already indexed."""
        ...

    def nearest(self, emb: Vector, release_id: int, *, model: str, k: int) -> list[Neighbour]:
        """The k active revisions live at release_id, visible to the caller and embedded by model, closest to emb
        by cosine distance, closest first. The search is exact."""
        ...


class UnitOfWork(Protocol):
    """One transaction for one caller. Repositories reached through it apply the caller's scope filter
    and take the request's pinned release id as a bind parameter.

    When the block raises, the transaction rolls back and the original error propagates, even if the
    rollback fails too. When a failure inside the block was caught and the block still ended normally,
    the transaction rolls back and CommitRefusedError is raised.
    """

    @property
    def caller(self) -> CallerPrincipal: ...

    @property
    def releases(self) -> ReleaseReader: ...

    @property
    def knowledge(self) -> KnowledgeReader: ...

    @property
    def embed_cache(self) -> EmbedCache: ...

    @property
    def index(self) -> RevisionIndex: ...

    @property
    def admin_review(self) -> bool:
        """True only when the entry granted admin review for this request; it widens visibility to the
        caller's whole org. It is a checked call argument, never a database setting."""
        ...

    def commit_release_lock(self) -> int:
        """Lock the caller's org release pointer with SELECT ... FOR UPDATE until the transaction ends, and
        return the release it names, read once the lock is granted. Confirm, retract, hold and delete all take
        this lock first and use the returned release, never one read before the lock. A wait longer than
        lock_timeout rolls back with LockTimeoutError."""
        ...


class StorePort(Protocol):
    """Opens units of work. Each one holds a database connection only while its block runs; the unit of
    work cannot be used after the block ends.

    Both methods raise StoreAccessError before touching the database when caller is not a
    CallerPrincipal, when admin_review is not a bool or is asked for by a caller whose role is not admin, or
    (write_tx) when internal_capability names another org. Every database failure leaves as a StoreError.
    A connection lost inside the block of write_tx raises a StoreUnavailableError that is not retryable;
    inside read_tx, or before the block starts, one that is.
    """

    def write_tx(
        self,
        caller: CallerPrincipal,
        *,
        admin_review: bool = False,
        internal_capability: InternalCapability | None = None,
    ) -> AbstractContextManager[UnitOfWork]: ...

    def read_tx(self, caller: CallerPrincipal, *, admin_review: bool = False) -> AbstractContextManager[UnitOfWork]:
        """A read-only transaction: a write through the unit of work fails with a StoreError."""
        ...
