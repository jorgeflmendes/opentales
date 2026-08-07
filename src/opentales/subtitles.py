import json
import math
from pathlib import Path
from typing import Any


def _format_time(seconds: float, sep: str) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds - math.floor(seconds)) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def _subtitle_chunks(
    words: list[dict[str, Any]], offset_s: float
) -> list[tuple[float, float, str]]:
    chunks: list[tuple[float, float, str]] = []
    current: list[dict[str, Any]] = []
    for index, word in enumerate(words):
        current.append(word)
        duration_s = float(word["end_s"]) - float(current[0]["start_s"])
        next_gap_s = (
            float(words[index + 1]["start_s"]) - float(word["end_s"])
            if index + 1 < len(words)
            else 0.0
        )
        sentence_end = str(word["word"]).rstrip().endswith((".", "?", "!"))
        if not (
            len(current) >= 12
            or duration_s >= 6.0
            or next_gap_s >= 1.0
            or (sentence_end and len(current) >= 4)
            or index + 1 == len(words)
        ):
            continue
        chunks.append(
            (
                offset_s + float(current[0]["start_s"]),
                offset_s + float(current[-1]["end_s"]),
                " ".join(str(item["word"]) for item in current).strip(),
            )
        )
        current = []
    return chunks


def export_subtitles(timing_file: Path, output_dir: Path) -> None:
    if not timing_file.exists():
        return
    data = json.loads(timing_file.read_text(encoding="utf-8"))

    if "scenes" in data and isinstance(data["scenes"], list):
        scenes_data = [(item["words"], float(item.get("start_s", 0.0))) for item in data["scenes"]]
    elif "outputs" in data and isinstance(data["outputs"], list):
        scenes_data = [(item["words"], 0.0) for item in data["outputs"]]
    else:
        scenes_data = [(words, 0.0) for words in data.values()]

    srt_lines, vtt_lines = [], ["WEBVTT\n\n"]
    counter = 1

    for words, offset_s in scenes_data:
        for start_time, end_time, text in _subtitle_chunks(words, offset_s):
            srt_lines.append(
                f"{counter}\n{_format_time(start_time, ',')} --> "
                f"{_format_time(end_time, ',')}\n{text}\n\n"
            )
            vtt_lines.append(
                f"{_format_time(start_time, '.')} --> {_format_time(end_time, '.')}\n{text}\n\n"
            )
            counter += 1

    (output_dir / "master.srt").write_text("".join(srt_lines), encoding="utf-8")
    (output_dir / "master.vtt").write_text("".join(vtt_lines), encoding="utf-8")
