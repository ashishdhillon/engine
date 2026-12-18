"""Warning when an Upstage answer names a model other than the pinned one, for every Upstage client."""

from __future__ import annotations

import logging
import threading

log = logging.getLogger(__name__)


class ModelIdWarnings:
    """Logs once per model id when an answer comes from a model other than the pinned one."""

    def __init__(self, pinned: str, client: str = "LLM") -> None:
        self._pinned = pinned
        self._client = client
        self._lock = threading.Lock()
        self._seen: set[str] = set()

    def note(self, model_id: str) -> None:
        if model_id == self._pinned:
            return
        with self._lock:
            first = model_id not in self._seen
            self._seen.add(model_id)
        if first:
            log.warning("%s answered with model %s, not the pinned %s", self._client, model_id, self._pinned)
