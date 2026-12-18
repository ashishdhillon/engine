"""verify_embedding_model: the startup check that every stored revision vector belongs to the configured model.

Search compares a query vector only with revisions of the configured passage model, so revisions embedded by another
model would drop out of search without a word. Startup stops instead, naming each other model and its number of
revisions, until they are embedded again. It reads model names and counts only, never a text or a vector.
"""

from __future__ import annotations

from dure_mem.errors import EmbeddingModelError
from dure_mem.infra.postgres.connection_type import Connection

_OTHER_MODELS = (
    "SELECT emb_model, count(*) FROM knowledge_revisions"
    " WHERE emb_model IS NOT NULL AND emb_model <> %s GROUP BY emb_model"
)


def verify_embedding_model(conn: Connection, passage_model: str) -> None:
    """Raise EmbeddingModelError when a revision's vector belongs to a model other than passage_model. A database
    with no vectors passes."""
    counts: dict[str, int] = {}
    for row in conn.execute(_OTHER_MODELS, (passage_model,)).fetchall():
        match row:
            case (str() as model, int() as n):
                counts[model] = n
            case _:
                raise TypeError(f"unexpected row from the model check: {row!r}")
    if counts:
        raise EmbeddingModelError(passage_model, counts)
