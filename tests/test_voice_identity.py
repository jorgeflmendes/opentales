import pytest

from opentales.voice_identity import select_global_take


def test_select_global_take_locks_one_identity_across_utterances():
    candidates = {
        ("opening", 0): [
            {"take": 0, "score": 0.2},
            {"take": 1, "score": 0.1},
        ],
        ("opening", 1): [
            {"take": 0, "score": 0.2},
            {"take": 1, "score": 0.4},
        ],
    }

    selected, scores = select_global_take(candidates)

    assert selected == 0
    assert scores == {0: pytest.approx(0.2), 1: pytest.approx(0.25)}


def test_select_global_take_rejects_incomplete_take_sets():
    candidates = {
        "first": [{"take": 0, "score": 0.2}, {"take": 1, "score": 0.1}],
        "second": [{"take": 0, "score": 0.3}],
    }

    with pytest.raises(ValueError, match="missing"):
        select_global_take(candidates)
