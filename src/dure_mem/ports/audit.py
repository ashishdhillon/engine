"""Audit port for tool calls refused at the entry check (the decision_audit_log table).

The database writer records the row in a short transaction of its own after the refusal, so the row stays
even though the call itself changes nothing. Like the token store, the port is sync and may block: the entry
check calls it in a worker thread with anyio.to_thread.run_sync, never on the event loop, so a writer must be safe
to call from several threads at once.
"""

from __future__ import annotations

from typing import Literal, Protocol

from dure_mem.domain.models import CallerPrincipal
from dure_mem.errors import ErrorCode

EntryRejection = Literal["rejected_scope", "rejected_role"]

# A call refused at the entry has no target yet, so its row names no record.
ENTRY_TARGET_KIND = "query"
ENTRY_TARGET_ID = "-"


class AuditPort(Protocol):
    def record_entry_rejection(
        self, caller: CallerPrincipal, tool: str, result: EntryRejection, error_code: ErrorCode
    ) -> None:
        """Record a call refused at the tool entry, with target ENTRY_TARGET_KIND and ENTRY_TARGET_ID."""
        ...
