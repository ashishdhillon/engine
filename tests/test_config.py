"""The settings objects refuse an empty database URL, however it was given, and hide its password."""

from __future__ import annotations

import pytest

from dure_mem.config import DbSettings, OperatorSettings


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


def test_operator_settings_refuse_an_empty_url() -> None:
    with pytest.raises(ValueError, match="DURE_MIGRATOR_DB_URL"):
        OperatorSettings(migrator_url="")


@pytest.mark.parametrize("value", [None, ""], ids=["unset", "empty"])
def test_operator_from_env_refuses_a_missing_url(monkeypatch: pytest.MonkeyPatch, value: str | None) -> None:
    if value is None:
        monkeypatch.delenv("DURE_MIGRATOR_DB_URL", raising=False)
    else:
        monkeypatch.setenv("DURE_MIGRATOR_DB_URL", value)
    with pytest.raises(ValueError, match="DURE_MIGRATOR_DB_URL"):
        OperatorSettings.from_env()


def test_operator_settings_repr_hides_the_password() -> None:
    settings = OperatorSettings(migrator_url="postgresql://dure_migrator:s3cret-9q8w@db.internal:5432/dure")
    assert repr(settings) == "OperatorSettings(migrator_url='dure_migrator@db.internal:5432/dure')"
