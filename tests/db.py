"""Shared test helpers for the database tests. Fixtures that use them live in conftest.py."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

SQL_DIR = Path(__file__).resolve().parents[1] / "sql"


@dataclass(frozen=True)
class DbUnderTest:
    name: str
    migrator_url: str
    app_url: str
