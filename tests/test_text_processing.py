from __future__ import annotations

import pytest

from jouzetsu.config import SpellingReplacement
from jouzetsu.text_processing import apply_case_preserving_word_replacements


def test_case_preserving_word_replacements_keep_common_case_shapes() -> None:
    replacements = [SpellingReplacement("mom", "mum")]

    result = apply_case_preserving_word_replacements("mom Mom MOM MoM", replacements)

    assert result == "mum Mum MUM MuM"


def test_word_replacements_do_not_replace_inside_identifiers() -> None:
    replacements = [SpellingReplacement("color", "colour")]

    result = apply_case_preserving_word_replacements("color my_color color2 color-coded", replacements)

    assert result == "colour my_color color2 colour-coded"


@pytest.mark.parametrize("word", ["organİzation", "organızation"])
def test_unicode_regex_near_matches_preserve_distinct_casefolded_words(word: str) -> None:
    replacements = [SpellingReplacement("organization", "organisation")]

    assert apply_case_preserving_word_replacements(word, replacements) == word


def test_unicode_spelling_rules_still_replace_their_own_case_variants() -> None:
    replacements = [SpellingReplacement("ı", "i"), SpellingReplacement("café", "bistro")]

    assert apply_case_preserving_word_replacements("ı İ café CAFÉ", replacements) == "i İ bistro BISTRO"
