from __future__ import annotations

import difflib
import re
import unicodedata

from .models import TextAnchor, WordTiming


class AnchorResolutionError(ValueError):
    pass


def _token(text: str) -> str:
    value = unicodedata.normalize("NFKD", text.casefold())
    return "".join(ch for ch in value if ch.isalnum())


def _anchor_match(words: list[WordTiming], anchor: TextAnchor) -> tuple[int, int]:
    target = [_token(item) for item in re.findall(r"\w+", anchor.text, flags=re.UNICODE)]
    target = [item for item in target if item]
    spoken = [_token(item.word) for item in words]
    if not target:
        raise AnchorResolutionError(f"Empty anchor: {anchor.text!r}")
    matches: list[int] = []
    width = len(target)
    for index in range(0, len(spoken) - width + 1):
        if spoken[index : index + width] == target:
            matches.append(index)
    if len(matches) < anchor.occurrence:
        raise AnchorResolutionError(
            f"Anchor {anchor.text!r}, occurrence {anchor.occurrence}, not found in alignment"
        )
    index = matches[anchor.occurrence - 1]
    return index, width


def resolve_anchor(words: list[WordTiming], anchor: TextAnchor) -> float:
    index, _ = _anchor_match(words, anchor)
    start = words[index].start_s
    return max(0.0, start + anchor.offset_ms / 1000)


def resolve_anchor_end(words: list[WordTiming], anchor: TextAnchor) -> float:
    index, width = _anchor_match(words, anchor)
    end = words[index + width - 1].end_s
    return max(0.0, end + anchor.offset_ms / 1000)


def resolve_word_boundary(
    reference: str,
    words: list[WordTiming],
    word_index: int,
    offset_ms: int = 0,
) -> float:
    """Map a source-script word boundary onto aligned audio.

    Sequence opcodes make marker resolution robust to small ASR insertions,
    deletions and substitutions. A marker is a boundary, so index zero maps to
    the beginning and ``len(reference_words)`` maps to the final word end.
    """
    source = [_token(value) for value in reference.split()]
    spoken = [_token(item.word) for item in words]
    if word_index < 0 or word_index > len(source):
        raise AnchorResolutionError(f"marker word index {word_index} is outside narration")
    if not words:
        if word_index == 0:
            return max(0.0, offset_ms / 1000)
        raise AnchorResolutionError("cannot resolve a marker without aligned words")
    if word_index == 0:
        base = words[0].start_s
    elif word_index == len(source):
        base = words[-1].end_s
    else:
        matcher = difflib.SequenceMatcher(a=source, b=spoken, autojunk=False)
        target = word_index
        spoken_boundary: int | None = None
        for tag, a0, a1, b0, b1 in matcher.get_opcodes():
            if not (a0 <= target <= a1):
                continue
            if tag == "equal":
                spoken_boundary = b0 + (target - a0)
            elif a1 == a0:
                spoken_boundary = b1
            else:
                ratio = (target - a0) / (a1 - a0)
                spoken_boundary = round(b0 + ratio * (b1 - b0))
            break
        if spoken_boundary is None:
            raise AnchorResolutionError(f"could not map marker boundary {word_index}")
        if spoken_boundary <= 0:
            base = words[0].start_s
        elif spoken_boundary >= len(words):
            base = words[-1].end_s
        else:
            base = (words[spoken_boundary - 1].end_s + words[spoken_boundary].start_s) / 2
    return max(0.0, base + offset_ms / 1000)


_WER_NUMBER_PHRASES = {
    "nineteen seventy eight": "1978",
    "nineteen eighty seven": "1987",
    "nineteen eighty nine": "1989",
    "nineteen ninety one": "1991",
    "twenty second": "22",
    "twenty fifth": "25",
    "twenty seventh": "27",
    "fifty six": "56",
    "eleven thirty": "1130",
    "two thirteen": "213",
    "nine one one": "911",
    "fourteen year old": "14 year old",
    "thirteen year old": "13 year old",
    "seventeen year old": "17 year old",
    "episode one": "episode 1",
    "chapter one": "chapter 1",
    "eleven victims": "11 victims",
    "seventeen men": "17 men",
    "five more": "5 more",
}


def _wer_tokens(text: str) -> list[str]:
    value = unicodedata.normalize("NFKD", text.casefold())
    value = "".join(ch for ch in value if not unicodedata.combining(ch))
    value = re.sub(r"[-–—]", " ", value)
    for phrase, replacement in _WER_NUMBER_PHRASES.items():
        value = re.sub(rf"\b{re.escape(phrase)}\b", replacement, value)
    value = re.sub(r"\b(\d+)(?:st|nd|rd|th)\b", r"\1", value)
    return [
        token
        for token in (_token(item) for item in re.findall(r"\w+", value, flags=re.UNICODE))
        if token
    ]


def word_error_rate(reference: str, hypothesis_words: list[str]) -> float:
    reference_tokens = _wer_tokens(reference)
    hypothesis = _wer_tokens(" ".join(hypothesis_words))
    if not reference_tokens:
        return 0.0 if not hypothesis else 1.0
    previous = list(range(len(hypothesis) + 1))
    for row, expected in enumerate(reference_tokens, start=1):
        current = [row]
        for column, actual in enumerate(hypothesis, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[column] + 1,
                    previous[column - 1] + (expected != actual),
                )
            )
        previous = current
    return previous[-1] / len(reference_tokens)
