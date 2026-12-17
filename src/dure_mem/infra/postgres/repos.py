"""Repositories. Every query applies the caller's scope filter and takes the request's pinned release id,
both as bind parameters."""

from __future__ import annotations

from typing import Any

from psycopg import sql

from dure_mem.domain.models import KnowledgeRevision, ScopeRef
from dure_mem.errors import StoreError
from dure_mem.infra.postgres.session import Query, Session

# The SQL form of domain.access.can_see_scope. It is written apart from that function on purpose:
# tests/test_access_contract.py compares the two for every caller and scope.
_CALLER_SCOPES = sql.SQL(
    """org_id = %(scope_org)s AND (
         (scope_type = 'org' AND owner_id = '*')
      OR (scope_type = 'team' AND owner_id = %(scope_team)s)
      OR (scope_type = 'personal' AND owner_id = %(scope_principal)s))"""
)
# Admin review opens every scope of the caller's own org, never another org.
_WHOLE_ORG = sql.SQL("org_id = %(scope_org)s")


def _scope_filter(session: Session) -> tuple[sql.SQL, dict[str, str]]:
    caller = session.caller
    params = {"scope_org": caller.org_id, "scope_team": caller.team_id, "scope_principal": caller.principal_id}
    return (_WHOLE_ORG if session.admin_review is True else _CALLER_SCOPES), params


# Each method guards its whole body, not only fetch (which guards itself), so that a failure in its own checks
# or row mapping also refuses the commit.

_CURRENT_RELEASE = sql.SQL("SELECT current_release_id FROM release_pointers WHERE org_id = %(org)s")


class PgReleases:
    """The caller's org release pointer; the only code that reads release_pointers."""

    def __init__(self, session: Session) -> None:
        self._session: Session = session

    def current_id(self) -> int:
        return self._pointer(_CURRENT_RELEASE)

    def lock_current(self) -> int:
        """Lock the pointer with FOR UPDATE until the transaction ends, and return the release it names once
        the lock is granted."""
        return self._pointer(sql.SQL("{} FOR UPDATE").format(_CURRENT_RELEASE))

    def _pointer(self, query: Query) -> int:
        with self._session.guarded():
            rows = self._session.fetch(query, {"org": self._session.caller.org_id})
            match rows:
                case [row]:
                    return row["current_release_id"]
                case _:
                    raise StoreError("the caller's org has no release pointer; it has not been seeded")


# Active and live at the pinned release: added at or before it, and not closed at or before it.
_LIVE_AT = sql.SQL(
    """status = 'active' AND from_release_id <= %(release_id)s
       AND (to_release_id IS NULL OR to_release_id > %(release_id)s)"""
)
_REVISION_COLUMNS = sql.SQL("revision_id, knowledge_id, org_id, scope_type, owner_id, claim_text, quote_text")


def _revision(row: dict[str, Any]) -> KnowledgeRevision:
    return KnowledgeRevision(
        revision_id=row["revision_id"],
        knowledge_id=row["knowledge_id"],
        scope=ScopeRef(row["org_id"], row["scope_type"], row["owner_id"]),
        claim_text=row["claim_text"],
        quote_text=row["quote_text"],
    )


class PgKnowledge:
    def __init__(self, session: Session) -> None:
        self._session: Session = session

    def list_visible(self, release_id: int, *, limit: int) -> list[KnowledgeRevision]:
        with self._session.guarded():
            if limit < 1:
                raise ValueError(f"limit must be at least 1, got {limit}")
            scope, params = _scope_filter(self._session)
            query = sql.SQL(
                "SELECT {columns} FROM knowledge_revisions WHERE {scope} AND {live}"
                + " ORDER BY revision_id LIMIT %(limit)s"
            ).format(columns=_REVISION_COLUMNS, scope=scope, live=_LIVE_AT)
            rows = self._session.fetch(query, {**params, "release_id": release_id, "limit": limit})
            return [_revision(row) for row in rows]

    def get(self, revision_id: int, release_id: int) -> KnowledgeRevision | None:
        with self._session.guarded():
            scope, params = _scope_filter(self._session)
            query = sql.SQL(
                "SELECT {columns} FROM knowledge_revisions"
                + " WHERE revision_id = %(revision_id)s AND {scope} AND {live}"
            ).format(columns=_REVISION_COLUMNS, scope=scope, live=_LIVE_AT)
            rows = self._session.fetch(query, {**params, "release_id": release_id, "revision_id": revision_id})
            match rows:
                case [row]:
                    return _revision(row)
                case _:
                    return None
