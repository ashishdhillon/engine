"""Engine settings, read from the environment."""

from __future__ import annotations

import os
from dataclasses import dataclass

import psycopg
from psycopg import conninfo


def redact_url(url: str) -> str:
    """user@host:port/dbname, with no password. Accepts a URL or a key=value conninfo string."""
    try:
        parts = conninfo.conninfo_to_dict(url)
    except psycopg.Error:
        return "<unparseable database url>"
    return f"{parts.get('user', '')}@{parts.get('host', '')}:{parts.get('port', '')}/{parts.get('dbname', '')}"


@dataclass(frozen=True)
class DbSettings:
    """app_url connects as dure_app, the restricted role that serves requests."""

    app_url: str

    def __post_init__(self) -> None:
        if not self.app_url:
            raise ValueError("the app database URL is empty: set DURE_DB_URL")

    @classmethod
    def from_env(cls) -> DbSettings:
        # Unset and empty both mean "not set": libpq reads "" as "use the defaults".
        return cls(app_url=os.environ.get("DURE_DB_URL", ""))

    def __repr__(self) -> str:
        return f"DbSettings(app_url={redact_url(self.app_url)!r})"
