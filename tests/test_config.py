"""DbSettings refuses an empty database URL, however it was given."""

from __future__ import annotations

import pytest

from dure_mem.config import DbSettings


def test_settings_refuse_an_empty_url() -> None:
    with pytest.raises(ValueError, match="DURE_DB_URL"):
        DbSettings(app_url="")


@pytest.mark.parametrize("value", [None, ""], ids=["unset", "empty"])
def test_from_env_refuses_a_missing_url(monkeypatch: pytest.MonkeyPatch, value: str | None) -> None:
    if value is None:
        monkeypatch.delenv("DURE_DB_URL", raising=False)
    else:
        monkeypatch.setenv("DURE_DB_URL", value)
    with pytest.raises(ValueError, match="DURE_DB_URL"):
        DbSettings.from_env()
