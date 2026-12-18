"""Writing a paid call's ledger row after the call has let go of its slots, for every Upstage client."""

from __future__ import annotations

import logging
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass, replace

from dure_mem.ports.ledger import LedgerRow, LedgerSink

log = logging.getLogger(__name__)


@dataclass
class PendingRow:
    """The one ledger row a call may produce, held until ledger_after writes it."""

    row: LedgerRow | None = None


@contextmanager
def ledger_after(sink: LedgerSink, client: str) -> Generator[PendingRow]:
    """Writes the call's ledger row, if it has one, once the block exits, also when it exits by an error.

    A sink that raises is logged, with client naming the caller, and does not replace the call's answer or its
    LlmUnavailableError.
    """
    pending = PendingRow()
    try:
        yield pending
    finally:
        if pending.row is not None:
            _write(sink, pending.row, client)


def _write(sink: LedgerSink, row: LedgerRow, client: str) -> None:
    try:
        sink(row)
    except Exception as e:  # noqa: BLE001 - any sink failure; only its class name is logged
        # The call is paid and already counted in the budget. Raising would drop a paid answer, invite a
        # second paid retry, and replace LlmUnavailableError, the one failure the port promises.
        # The row is logged with its HMAC blanked, so the usage can be entered by hand. Of the error only the class
        # name is logged: a database error's message can repeat the failing row, HMAC included.
        log.error("%s ledger write failed: %s (%s)", client, replace(row, prompt_hmac=b""), type(e).__name__)
