import json
from pathlib import Path

from opentales.subtitles import export_subtitles


def test_subtitle_export(tmp_path: Path):
    align_data = {
        "s1": [
            {"word": "Hello", "start_s": 0.0, "end_s": 0.5},
            {"word": "world.", "start_s": 0.5, "end_s": 1.0},
        ]
    }
    align_file = tmp_path / "alignment.json"
    align_file.write_text(json.dumps(align_data))

    export_subtitles(align_file, tmp_path)

    srt_file = tmp_path / "master.srt"
    vtt_file = tmp_path / "master.vtt"

    assert srt_file.exists()
    assert vtt_file.exists()
    assert "00:00:00,000 --> 00:00:01,000\nHello world." in srt_file.read_text(encoding="utf-8")
    assert "00:00:00.000 --> 00:00:01.000\nHello world." in vtt_file.read_text(encoding="utf-8")


def test_subtitle_export_uses_global_scene_offset_and_readable_chunks(tmp_path: Path):
    timeline = {
        "scenes": [
            {
                "scene_id": "opening",
                "start_s": 65.0,
                "words": [
                    {"word": "First", "start_s": 0.0, "end_s": 0.4},
                    {"word": "sentence.", "start_s": 0.4, "end_s": 1.0},
                    {"word": "A", "start_s": 1.2, "end_s": 1.3},
                    {"word": "second", "start_s": 1.3, "end_s": 1.7},
                    {"word": "short", "start_s": 1.7, "end_s": 2.0},
                    {"word": "sentence.", "start_s": 2.0, "end_s": 2.5},
                ],
            }
        ]
    }
    timing_file = tmp_path / "timeline.json"
    timing_file.write_text(json.dumps(timeline), encoding="utf-8")

    export_subtitles(timing_file, tmp_path)

    subtitles = (tmp_path / "master.srt").read_text(encoding="utf-8")
    assert "00:01:05,000 --> 00:01:07,500" in subtitles
    assert "First sentence. A second short sentence." in subtitles
