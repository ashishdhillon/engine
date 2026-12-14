"""Which files in sql/ the migration runner applies."""

from __future__ import annotations

from pathlib import Path

from dure_mem.infra.postgres.migrate import migration_files


def test_candidate_migrations_are_not_applied(tmp_path: Path) -> None:
    # A candidate for a later release sits next to the real migrations and must not run.
    for name in ("001_init_v0_1.sql", "002_rls_v0_2_candidate.sql", "003_next.sql", "notes.sql"):
        (tmp_path / name).write_text("SELECT 1;")
    assert [p.name for p in migration_files(tmp_path)] == ["001_init_v0_1.sql", "003_next.sql"]
