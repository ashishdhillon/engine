"""index_terms and doc_len: the terms revision_terms stores and a search query is split into."""

import unicodedata
from collections import Counter

import pytest

from dure_mem.domain.terms import doc_len, index_terms, passage_text


@pytest.mark.parametrize("text", ["", "   ", "\n\t ", "!?.,-_", "\u3000"])
def test_text_without_letters_or_digits_has_no_terms(text: str):
    assert index_terms(text) == Counter()
    assert doc_len(index_terms(text)) == 0


def test_latin_words_and_numbers_are_kept_whole_and_case_folded():
    assert index_terms("Deploys FREEZE on Fridays, deploys 2026") == Counter(
        {"deploys": 2, "freeze": 1, "on": 1, "fridays": 1, "2026": 1}
    )


def test_case_folding_goes_beyond_lowercase():
    assert index_terms("STRASSE Straße") == Counter({"strasse": 2})


def test_hangul_runs_become_overlapping_two_syllable_pieces():
    assert index_terms("배포는 금요일") == Counter({"배포": 1, "포는": 1, "금요": 1, "요일": 1})


def test_a_word_with_different_particles_shares_its_stem_piece():
    shared = set(index_terms("검색을")) & set(index_terms("검색은"))
    assert shared == {"검색"}


def test_a_single_hangul_syllable_stays_whole():
    assert index_terms("이 값") == Counter({"이": 1, "값": 1})


def test_a_run_mixing_scripts_is_split_where_the_script_changes():
    assert index_terms("API를 v2로") == Counter({"api": 1, "를": 1, "v2": 1, "로": 1})


def test_composed_and_decomposed_hangul_give_the_same_terms():
    text = "배포 일정"
    assert index_terms(unicodedata.normalize("NFD", text)) == index_terms(text)


def test_underscore_separates_terms():
    assert index_terms("snake_case") == Counter({"snake": 1, "case": 1})


def test_doc_len_counts_every_occurrence():
    assert doc_len(Counter({"a": 2, "b": 1})) == 3


def test_a_passage_is_the_claim_then_one_line_per_condition_in_order():
    conditions = [("env", "prod"), ("region", "eu")]
    assert passage_text("Deploys freeze on Fridays", conditions) == "Deploys freeze on Fridays\nenv: prod\nregion: eu"
    assert passage_text("Deploys freeze on Fridays", []) == "Deploys freeze on Fridays"


def test_condition_order_and_values_change_the_passage():
    claim = "Deploys freeze on Fridays"
    base = passage_text(claim, [("env", "prod"), ("region", "eu")])
    assert passage_text(claim, [("region", "eu"), ("env", "prod")]) != base
    assert passage_text(claim, [("env", "dev"), ("region", "eu")]) != base
    assert index_terms(base) - index_terms(claim) == Counter({"env": 1, "prod": 1, "region": 1, "eu": 1})
