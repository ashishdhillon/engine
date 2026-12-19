"""The store port: every query runs in a unit of work bound to an authenticated caller."""

from collections.abc import Callable
from contextlib import AbstractContextManager
from typing import Protocol

from dure_mem.domain.models import (
    CallerPrincipal,
    InternalCapability,
    KnowledgeRevision,
)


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
    A connection lost before the block starts raises a retryable ConnectionLostError, since nothing has run. One
    lost inside the block of write_tx, or at its commit, raises one that is not retryable, and the block is never
    run again. Reads go through read, the one place that runs a read again.
    """

    def write_tx(
        self,
        caller: CallerPrincipal,
        *,
        admin_review: bool = False,
        internal_capability: InternalCapability | None = None,
    ) -> AbstractContextManager[UnitOfWork]: ...

    def read[T](self, caller: CallerPrincipal, block: Callable[[UnitOfWork], T], *, admin_review: bool = False) -> T:
        """Run block in a read-only transaction and return what it returns; a write through the unit of work fails
        with a StoreError. When the connection is lost, block runs once more on a new connection, so it must have
        no effect outside the transaction. A second loss in a row raises a retryable ConnectionLostError."""
        ...
