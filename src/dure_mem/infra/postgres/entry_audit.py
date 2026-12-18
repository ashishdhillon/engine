"""The AuditPort on the Postgres store: each refused tool call is one short write transaction of its own, opened
as the refused caller, so the row stays although the call itself changes nothing."""

from __future__ import annotations

from dure_mem.domain.models import CallerPrincipal
from dure_mem.errors import ErrorCode
from dure_mem.infra.postgres.uow import PgStore
from dure_mem.ports.audit import EntryRejection


class PgEntryAudit:
    def __init__(self, store: PgStore) -> None:
        self._store: PgStore = store

    def record_entry_rejection(
        self, caller: CallerPrincipal, tool: str, result: EntryRejection, error_code: ErrorCode
    ) -> None:
        with self._store.write_tx(caller) as uow:
            uow.audit.add_entry_rejection(tool, result, error_code)
