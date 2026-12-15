"""The settings objects refuse an empty database URL or LLM key, however it was given, and hide the secrets."""

from __future__ import annotations

import logging

import pytest

from dure_mem.config import (
    DbSettings,
    LlmSettings,
    OperatorSettings,
    llm_api_key_problem,
)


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


@pytest.fixture
def llm_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    monkeypatch.setenv("UPSTAGE_API_KEY", "test-key")
    monkeypatch.delenv("DURE_LLM_BUDGET_USD", raising=False)
    return monkeypatch


@pytest.mark.parametrize("value", ["nan", "inf", "-1", "abc"])
def test_llm_from_env_rejects_a_budget_that_is_not_a_finite_non_negative_number(
    llm_env: pytest.MonkeyPatch, value: str
) -> None:
    llm_env.setenv("DURE_LLM_BUDGET_USD", value)
    with pytest.raises(ValueError, match="DURE_LLM_BUDGET_USD"):
        LlmSettings.from_env()


@pytest.mark.parametrize("value", [None, ""], ids=["unset", "empty"])
def test_llm_from_env_without_a_budget_has_no_cap_and_says_so(
    llm_env: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, value: str | None
) -> None:
    if value is not None:
        llm_env.setenv("DURE_LLM_BUDGET_USD", value)
    with caplog.at_level(logging.WARNING):
        settings = LlmSettings.from_env()
    assert settings.budget_usd is None
    assert [r.getMessage() for r in caplog.records] == [
        "DURE_LLM_BUDGET_USD is not set: LLM calls have no cost cap (development only)"
    ]


def test_llm_from_env_reads_the_budget(llm_env: pytest.MonkeyPatch) -> None:
    llm_env.setenv("DURE_LLM_BUDGET_USD", "2.5")
    assert LlmSettings.from_env().budget_usd == 2.5


@pytest.mark.parametrize("value", [None, "", "\n"], ids=["unset", "empty", "newline"])
def test_llm_from_env_names_a_missing_key(llm_env: pytest.MonkeyPatch, value: str | None) -> None:
    if value is None:
        llm_env.delenv("UPSTAGE_API_KEY")
    else:
        llm_env.setenv("UPSTAGE_API_KEY", value)
    with pytest.raises(ValueError, match="UPSTAGE_API_KEY"):
        LlmSettings.from_env()


@pytest.mark.parametrize("key", ["abc def", "abc\tdef", "ключ", "abc\x00"], ids=["space", "tab", "non-ascii", "control"])
def test_llm_settings_refuse_a_key_that_cannot_be_sent_and_name_the_variable(key: str) -> None:
    with pytest.raises(ValueError, match="UPSTAGE_API_KEY"):
        LlmSettings(api_key=key, budget_usd=None)


def test_llm_api_key_problem_accepts_a_printable_ascii_key() -> None:
    assert llm_api_key_problem("up_abc-123.XYZ") is None


def test_llm_from_env_strips_a_trailing_newline_from_the_key(llm_env: pytest.MonkeyPatch) -> None:
    llm_env.setenv("UPSTAGE_API_KEY", "test-key\n")
    assert LlmSettings.from_env().api_key == "test-key"


@pytest.mark.parametrize("budget", [float("nan"), float("inf"), -1.0])
def test_llm_settings_built_in_code_follow_the_same_budget_rule(budget: float) -> None:
    with pytest.raises(ValueError, match="DURE_LLM_BUDGET_USD"):
        LlmSettings(api_key="test-key", budget_usd=budget)


def test_llm_settings_repr_hides_the_key() -> None:
    assert repr(LlmSettings(api_key="s3cret-key", budget_usd=1.0)) == "LlmSettings(budget_usd=1.0)"
