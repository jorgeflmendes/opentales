import pytest

from opentales.alignment import (
    AnchorResolutionError,
    resolve_anchor,
    resolve_anchor_end,
    resolve_word_boundary,
    word_error_rate,
)
from opentales.models import TextAnchor, WordTiming

WORDS = [
    WordTiming(word="The", start_s=0.1, end_s=0.2),
    WordTiming(word="door", start_s=0.2, end_s=0.5),
    WordTiming(word="opened", start_s=0.5, end_s=0.8),
    WordTiming(word="and", start_s=1.0, end_s=1.1),
    WordTiming(word="the", start_s=1.1, end_s=1.2),
    WordTiming(word="door", start_s=1.2, end_s=1.5),
    WordTiming(word="closed", start_s=1.5, end_s=1.8),
]


def test_resolves_occurrence_and_offset():
    anchor = TextAnchor(text="the door", occurrence=2, offset_ms=-100)
    assert resolve_anchor(WORDS, anchor) == pytest.approx(1.0)


def test_resolves_anchor_end_for_post_line_sound():
    anchor = TextAnchor(text="the door", occurrence=2, offset_ms=200)
    assert resolve_anchor_end(WORDS, anchor) == pytest.approx(1.7)


def test_missing_anchor_fails_closed():
    with pytest.raises(AnchorResolutionError):
        resolve_anchor(WORDS, TextAnchor(text="window broke"))


def test_marker_boundary_survives_asr_insertion():
    words = [
        WordTiming(word="the", start_s=0.0, end_s=0.2),
        WordTiming(word="old", start_s=0.22, end_s=0.35),
        WordTiming(word="door", start_s=0.36, end_s=0.6),
        WordTiming(word="opened", start_s=0.62, end_s=0.9),
    ]

    assert resolve_word_boundary("the door opened", words, 2) == pytest.approx(0.61)


def test_word_error_rate_counts_substitution_and_deletion():
    assert word_error_rate("one two three four", ["one", "two", "five"]) == pytest.approx(0.5)


def test_word_error_rate_normalizes_spoken_dates_and_addresses():
    reference = (
        "Episode one. Apartment two thirteen. July twenty-second, nineteen ninety-one. "
        "Move back fifty-six days and call nine one one."
    )
    hypothesis = [
        "Episode",
        "1",
        "Apartment",
        "213",
        "July",
        "22nd",
        "1991",
        "Move",
        "back",
        "56",
        "days",
        "and",
        "call",
        "911",
    ]
    assert word_error_rate(reference, hypothesis) == 0
