from __future__ import annotations

from collections import defaultdict
from collections.abc import Hashable, Mapping, Sequence
from statistics import fmean
from typing import Any, TypeVar

Key = TypeVar("Key", bound=Hashable)


def select_global_take(
    candidates: Mapping[Key, Sequence[Mapping[str, Any]]],
) -> tuple[int, dict[int, float]]:
    """Select one take index for every utterance using aggregate quality."""
    if not candidates:
        raise ValueError("voice identity selection requires candidates")

    scores_by_take: dict[int, list[float]] = defaultdict(list)
    for options in candidates.values():
        seen: set[int] = set()
        for option in options:
            take = int(option["take"])
            if take in seen:
                raise ValueError(f"duplicate voice take {take} for one utterance")
            seen.add(take)
            scores_by_take[take].append(float(option["score"]))

    expected = len(candidates)
    incomplete = sorted(take for take, scores in scores_by_take.items() if len(scores) != expected)
    if incomplete:
        raise ValueError(f"voice takes missing from some utterances: {incomplete}")

    aggregate = {take: fmean(scores) for take, scores in scores_by_take.items()}
    selected = min(aggregate, key=lambda take: (aggregate[take], take))
    return selected, aggregate
