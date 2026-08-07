from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soundfile as sf

from opentales.quality import (
    audio_metrics,
    build_quality_report,
    format_inspection,
    format_quality_markdown,
    inspect_run,
    write_quality_report,
)


def _write(path: Path, audio: np.ndarray, sample_rate: int = 1000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, audio.astype(np.float32), sample_rate, subtype="FLOAT")


def test_audio_metrics_detects_clipping_silence_dc_and_stereo():
    audio = np.zeros((3000, 2), dtype=np.float32)
    audio[:100, 0] = 1.0
    audio[:100, 1] = -1.0
    audio[100:500] += 0.05
    audio[1000:] = 0.0
    path = Path("metrics.wav")

    try:
        _write(path, audio)
        metrics = audio_metrics(path)
    finally:
        if path.exists():
            path.unlink()

    assert metrics["sample_rate"] == 1000
    assert metrics["channels"] == 2
    assert metrics["clipping_fraction"] > 0
    assert metrics["silence_fraction"] > 0.4
    assert metrics["dc_offset"] > 0
    assert metrics["stereo_correlation"] < 0


def test_quality_report_writes_json_markdown_and_checkpoints(tmp_path: Path):
    master = np.zeros((2000, 2), dtype=np.float32)
    master[100:1800] = 0.2
    for relative in [
        "master.wav",
        "premaster.wav",
        "stems/voice.wav",
        "stems/archival.wav",
        "stems/bgm_preduck.wav",
        "stems/bgm_ducked.wav",
        "stems/sfx.wav",
    ]:
        _write(tmp_path / relative, master)
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "master": str(tmp_path / "master.wav"),
                "quality_control": {
                    "integrated_lufs": -16.1,
                    "true_peak_dbtp": -1.2,
                    "loudness_range_lu": 6.0,
                    "narration_wer": 0.02,
                },
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "timeline.json").write_text(
        json.dumps(
            {
                "duration_s": 2.0,
                "scenes": [{"scene_id": "scene-01", "start_s": 0.0, "end_s": 2.0}],
                "archival_clips": [
                    {
                        "clip_id": "call-01",
                        "scene_id": "scene-01",
                        "start_s": 1.0,
                        "source_url": "https://example.com/call.wav",
                    }
                ],
                "sfx": [
                    {"cue_id": "hit-01", "scene_id": "scene-01", "start_s": 0.5, "role": "hero"}
                ],
            }
        ),
        encoding="utf-8",
    )

    report = write_quality_report(tmp_path)
    markdown = (tmp_path / "quality-report.md").read_text(encoding="utf-8")

    assert (tmp_path / "quality-report.json").exists()
    assert report["duration_s"] == 2.0
    assert [item["kind"] for item in report["listening_checkpoints"]] == [
        "hero_sfx",
        "archival",
    ]
    assert "Narration WER" in markdown
    assert "## Stems" in format_quality_markdown(report)


def test_inspect_degrades_when_quality_report_is_missing(tmp_path: Path):
    _write(tmp_path / "master.wav", np.ones((100, 2), dtype=np.float32) * 0.1)
    (tmp_path / "manifest.json").write_text(
        json.dumps({"quality_control": {"integrated_lufs": -16.0}}),
        encoding="utf-8",
    )
    (tmp_path / "timeline.json").write_text(
        json.dumps(
            {
                "duration_s": 0.1,
                "scenes": [{"scene_id": "s", "start_s": 0, "end_s": 0.1}],
                "archival_clips": [],
                "sfx": [],
            }
        ),
        encoding="utf-8",
    )

    summary = inspect_run(tmp_path)
    text = format_inspection(summary)

    assert summary["quality_report_present"] is False
    assert "quality-report.json is missing" in text
    assert "Scenes:" in text


def test_build_quality_report_handles_missing_stems(tmp_path: Path):
    _write(tmp_path / "master.wav", np.zeros((100, 2), dtype=np.float32))

    report = build_quality_report(tmp_path)

    assert report["stems"]["master"]["exists"] is True
    assert report["stems"]["voice"]["exists"] is False
