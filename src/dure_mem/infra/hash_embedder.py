"""EmbedderPort without network: a vector made from the text's index terms, for tests and offline runs."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence

from dure_mem.domain.models import ScopeRef
from dure_mem.domain.terms import index_terms
from dure_mem.errors import LlmFailureReason, LlmUnavailableError
from dure_mem.ports.embedder import EMBEDDING_DIM, EmbedCallMeta, Vector

HASH_MODEL = "hash-1024"

# A text with no terms still needs a vector of length 1: a zero vector has no cosine distance to anything.
_NO_TERMS: Vector = (1.0,) + (0.0,) * (EMBEDDING_DIM - 1)


def hash_vector(text: str) -> Vector:
    """The unit vector of text's index terms by feature hashing: each term adds its count, with a sign, to one of
    EMBEDDING_DIM slots. Texts that share terms point the same way, so a nearest-neighbour test can tell them apart
    from texts that share none.

    The slot and sign come from SHA-256, not hash(), so the vector is the same in every process.
    """
    values = [0.0] * EMBEDDING_DIM
    for term, count in index_terms(text).items():
        digest = hashlib.sha256(term.encode()).digest()
        slot = int.from_bytes(digest[:4], "big") % EMBEDDING_DIM
        values[slot] += count if digest[4] & 1 else -count
    norm = math.sqrt(sum(v * v for v in values))
    # Terms can cancel out in one slot, so a text with terms can still sum to zero.
    return _NO_TERMS if norm == 0 else tuple(v / norm for v in values)


class HashEmbedder:
    """Embeds with hash_vector for both passages and queries. Set `fail_with` to make every call fail like the real
    port."""

    passage_model = HASH_MODEL
    query_model = HASH_MODEL

    def __init__(self, *, fail_with: LlmFailureReason | None = None) -> None:
        self._fail_with: LlmFailureReason | None = fail_with
        self.calls: list[tuple[str, int]] = []  # (method, number of texts)

    def _fail_if_set(self) -> None:
        # A new exception each time: re-raising one object grows its traceback with every raise.
        if self._fail_with is not None:
            raise LlmUnavailableError(self._fail_with, "fake")

    def embed_passages(
        self, texts: Sequence[str], *, scope: ScopeRef, record_id: int | None = None
    ) -> tuple[list[Vector], EmbedCallMeta]:
        if isinstance(texts, str):
            # The same refusal as SolarEmbedder, so a test on the fake finds the mistake too.
            raise TypeError("texts must be a sequence of texts, not one string")
        self.calls.append(("passages", len(texts)))
        self._fail_if_set()
        return [hash_vector(t) for t in texts], EmbedCallMeta(HASH_MODEL, 0, 0.0)

    def embed_query(self, text: str, *, scope: ScopeRef) -> tuple[Vector, EmbedCallMeta]:
        self.calls.append(("query", 1))
        self._fail_if_set()
        return hash_vector(text), EmbedCallMeta(HASH_MODEL, 0, 0.0)
