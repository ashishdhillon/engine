"""The Solar prompts and their strict JSON schemas."""

from collections.abc import Mapping, Sequence

import pytest

from dure_mem.domain.text_norm import JsonValue
from dure_mem.infra.upstage.prompts import EXTRACT_SCHEMA, JUDGE_SCHEMA


def member(value: JsonValue, *path: str) -> JsonValue:
    for key in path:
        assert isinstance(value, Mapping)
        value = value.get(key)
    return value


def assert_strict(schema: JsonValue) -> None:
    match member(schema, "type"):
        case "object":
            properties = member(schema, "properties")
            required = member(schema, "required")
            assert isinstance(properties, Mapping)
            assert isinstance(required, Sequence)
            assert member(schema, "additionalProperties") is False
            assert set(required) == set(properties)
            for sub in properties.values():
                assert_strict(sub)
        case "array":
            assert_strict(member(schema, "items"))
        case _:
            pass


@pytest.mark.parametrize("schema", [EXTRACT_SCHEMA, JUDGE_SCHEMA], ids=["extract", "judge"])
def test_schemas_follow_strict_mode_rules(schema: JsonValue):
    assert_strict(schema)


def test_judge_schema_lists_every_verdict():
    verdicts = member(JUDGE_SCHEMA, "properties", "verdict", "enum")
    assert isinstance(verdicts, Sequence)
    assert set(verdicts) == {"same", "update", "contradict", "new", "deleted"}


def test_judge_schema_lists_every_rationale_code():
    codes = member(JUDGE_SCHEMA, "properties", "rationale_code", "enum")
    assert isinstance(codes, Sequence)
    assert set(codes) == {
        "exact_match",
        "value_changed",
        "negated",
        "scope_differs",
        "unrelated",
        "source_removed",
    }
