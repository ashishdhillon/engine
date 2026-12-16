"""How many Solar calls may be in flight at once, per org and per API key."""

from __future__ import annotations

import threading
from collections.abc import Generator
from contextlib import contextmanager


class CallSlots:
    """The concurrency limits: a bounded number of calls in flight per org and per API key.

    The provider's rate limit is per API key, so the key limit caps all orgs together, and the org limit keeps one
    org's burst from taking the whole key. A slot is held through the 429 waits too, so a throttled org backs off
    instead of queueing more requests.
    """

    def __init__(self, *, per_org: int, per_key: int) -> None:
        """Both limits come from LlmSettings, which refuses a limit below 1."""
        self._per_org = per_org
        self._lock = threading.Lock()
        self._org_slots: dict[str, threading.BoundedSemaphore] = {}
        self._key_slot = threading.BoundedSemaphore(per_key)

    @contextmanager
    def hold(self, org_id: str) -> Generator[None]:
        """Takes the org's slot, then a key slot. A call waiting for its own org's slot holds no key slot, so one
        org's queue cannot take the key slots from the others."""
        with self._org_slot(org_id), self._key_slot:
            yield

    def _org_slot(self, org_id: str) -> threading.BoundedSemaphore:
        with self._lock:
            slot = self._org_slots.get(org_id)
            if slot is None:
                slot = self._org_slots[org_id] = threading.BoundedSemaphore(self._per_org)
            return slot
