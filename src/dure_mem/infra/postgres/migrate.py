"""Applies the SQL files in sql/ in name order. Each file is written to be safe to run again (IF NOT EXISTS,
CREATE OR REPLACE), so there is no applied-versions table: running all of them is the upgrade.

A file named NNN_*_candidate.sql is a draft for a later release, kept next to the others (for example
002_rls_v0_2_candidate.sql), and is never applied."""

from __future__ import annotations

from pathlib import Path

from dure_mem.infra.postgres.connection_type import Connection


def migration_files(sql_dir: Path) -> list[Path]:
    return sorted(p for p in sql_dir.glob("[0-9][0-9][0-9]_*.sql") if not p.name.endswith("_candidate.sql"))


def apply_migrations(conn: Connection, sql_dir: Path) -> list[str]:
    """Run every migration in one transaction as the connected role, which must be the table owner.
    Returns the file names applied."""
    files = migration_files(sql_dir)
    if not files:
        raise FileNotFoundError(f"no migrations in {sql_dir}")
    with conn.transaction():
        for path in files:
            conn.execute(path.read_bytes())
    return [p.name for p in files]
