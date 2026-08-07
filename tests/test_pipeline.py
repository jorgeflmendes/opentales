from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from pydantic import ValidationError

from opentales.config import AppConfig, ModelConfig
from opentales.models import (
    ArchivalClip,
    Delivery,
    Emotion,
    ProductionPlan,
    Scene,
    SceneTiming,
    SfxCue,
    TextAnchor,
    WordTiming,
)
from opentales.pipeline import (
    PreflightError,
    _archive_insertion_position,
    _narration_wer_by_scene,
    _preflight_offline_models,
    _require_bgm_assets,
    _require_sfx_assets,
    _resolve_sfx_start,
    _safe_archive_insertion_position,
    _shift_words_for_insertions,
)
from opentales.seeds import derive_seed

WORDS = [
    WordTiming(word="alpha", start_s=0.0, end_s=0.5),
    WordTiming(word="beta", start_s=0.5, end_s=1.0),
    WordTiming(word="gamma", start_s=1.0, end_s=1.4),
]


def test_stable_seed_depends_on_identity_not_render_order():
    first = derive_seed(42, "sfx", "door")

    assert first == derive_seed(42, "sfx", "door")
    assert first != derive_seed(42, "sfx", "rain")
    assert first != derive_seed(42, "music", "door")


def test_tts_reference_config_must_include_audio_and_text():
    assert ModelConfig().tts_enable_time_stretch is False

    with pytest.raises(ValidationError, match="must be set together"):
        ModelConfig(tts_reference_audio=Path("voice.wav"))


def _cue(cue_id: str = "sfx-01", *, offset_ms: int = 0) -> SfxCue:
    return SfxCue(
        id=cue_id,
        prompt="Sharp wooden door knock",
        anchor=TextAnchor(text="alpha beta", offset_ms=offset_ms),
        duration_s=1.0,
        placement="after_anchor",
    )


def test_require_sfx_assets_fails_on_rejected_or_missing(tmp_path: Path):
    cue = _cue()
    with pytest.raises(RuntimeError, match="rejected"):
        _require_sfx_assets([cue], {}, [cue.id])

    with pytest.raises(RuntimeError, match="no rendered asset"):
        _require_sfx_assets([cue], {}, [])

    asset = tmp_path / "cue.wav"
    asset.write_bytes(b"audio")
    _require_sfx_assets([cue], {cue.id: asset}, [])


def test_require_bgm_assets_fails_when_selector_rejects_planned_track(tmp_path: Path):
    items = [{"id": "opening"}, {"id": "title"}]
    opening = tmp_path / "opening.wav"

    with pytest.raises(RuntimeError, match="title"):
        _require_bgm_assets(items, {"opening": opening})

    _require_bgm_assets(items, {"opening": opening, "title": tmp_path / "title.wav"})


def test_narration_wer_is_measured_per_scene():
    plan = ProductionPlan(
        title="QC",
        language="en-US",
        synopsis="Per-scene narration quality control.",
        narrator_persona="A clear and restrained test narrator.",
        scenes=[
            Scene(
                id="clean",
                narration="one two",
                delivery=Delivery(
                    emotion=Emotion.neutral,
                    intensity=0.2,
                    pace_wpm=100,
                    style="documentary",
                    direction="Read clearly for the test.",
                ),
            ),
            Scene(
                id="bad",
                narration="three four",
                delivery=Delivery(
                    emotion=Emotion.neutral,
                    intensity=0.2,
                    pace_wpm=100,
                    style="documentary",
                    direction="Read clearly for the test.",
                ),
            ),
        ],
    )

    result = _narration_wer_by_scene(
        plan,
        {
            "clean": [
                WordTiming(word="one", start_s=0, end_s=0.1),
                WordTiming(word="two", start_s=0.1, end_s=0.2),
            ],
            "bad": [WordTiming(word="unexpected", start_s=0, end_s=0.2)],
        },
    )

    assert result == {"clean": 0.0, "bad": 1.0}


def test_after_anchor_negative_offset_is_preserved():
    scene = SimpleNamespace(pre_silence_ms=0, music_lead_in_ms=0)
    timing = SceneTiming(
        scene_id="s",
        start_s=10.0,
        end_s=12.0,
        voice_file=Path("voice.wav"),
        words=WORDS,
    )

    assert _resolve_sfx_start(scene, timing, _cue(offset_ms=-200)) == pytest.approx(10.8)
    assert _resolve_sfx_start(scene, timing, _cue(offset_ms=-5000)) == pytest.approx(10.0)


def test_shift_words_for_insertion_at_boundary_shifts_following_word():
    shifted = _shift_words_for_insertions(WORDS, [(1.0, 500)])

    assert shifted[1].end_s == pytest.approx(1.0)
    assert shifted[2].start_s == pytest.approx(1.5)
    assert shifted[2].end_s == pytest.approx(1.9)


def test_shift_words_rejects_mid_word_insertion():
    with pytest.raises(PreflightError, match="falls inside word"):
        _shift_words_for_insertions(WORDS, [(0.75, 500)])


def _archive_clip(offset_ms: int = 0) -> ArchivalClip:
    return ArchivalClip(
        id="call-01",
        speaker="Caller",
        source_kind="emergency_call",
        source_url="https://example.com/call.wav",
        source_title="Public call",
        license_or_public_basis="Released by a public authority.",
        verification_notes="Matched against a public transcript.",
        transcript="Hello.",
        local_file=Path("call.wav"),
        sha256="a" * 64,
        anchor=TextAnchor(text="beta gamma", offset_ms=offset_ms),
    )


def test_archive_insertion_position_uses_anchor_end():
    assert _archive_insertion_position(WORDS, _archive_clip()) == pytest.approx(1.4)


def test_safe_archive_insertion_snaps_forward_to_quiet_gap():
    sample_rate = 1000
    audio = np.zeros((2000, 2), dtype=np.float32)
    audio[1000:1140] = np.linspace(0.2, 0.02, 140, dtype=np.float32)[:, None]
    words = [
        WordTiming(word="final", start_s=0.5, end_s=1.0),
        WordTiming(word="next", start_s=1.6, end_s=1.9),
    ]

    position = _safe_archive_insertion_position(
        audio,
        sample_rate,
        words,
        1.0,
        release_ms=100,
        search_ms=700,
        min_quiet_ms=40,
        quiet_threshold_dbfs=-40,
        next_word_guard_ms=20,
    )

    assert 1.13 <= position < 1.6


def test_safe_archive_insertion_does_not_enter_next_word():
    sample_rate = 1000
    audio = np.ones((1400, 2), dtype=np.float32) * 0.2
    words = [
        WordTiming(word="final", start_s=0.5, end_s=1.0),
        WordTiming(word="next", start_s=1.08, end_s=1.3),
    ]

    position = _safe_archive_insertion_position(
        audio,
        sample_rate,
        words,
        1.0,
        release_ms=140,
        search_ms=700,
        min_quiet_ms=40,
        quiet_threshold_dbfs=-60,
        next_word_guard_ms=20,
    )

    assert position == pytest.approx(1.06)


def test_safe_archive_insertion_falls_back_to_release_guard():
    sample_rate = 1000
    audio = np.ones((2000, 2), dtype=np.float32) * 0.2
    words = [WordTiming(word="final", start_s=0.5, end_s=1.0)]

    position = _safe_archive_insertion_position(
        audio,
        sample_rate,
        words,
        1.0,
        release_ms=140,
        search_ms=700,
        min_quiet_ms=40,
        quiet_threshold_dbfs=-60,
        next_word_guard_ms=20,
    )

    assert position == pytest.approx(1.14)
    shifted = _shift_words_for_insertions(words, [(position, 500)])
    assert shifted[0].end_s == pytest.approx(1.0)


def _minimal_plan() -> ProductionPlan:
    return ProductionPlan(
        title="Test",
        language="en-US",
        synopsis="A short test.",
        narrator_persona="Adult voice, restrained, deep, and credible.",
        scenes=[
            Scene(
                id="scene-01",
                narration="Alpha beta gamma.",
                delivery=Delivery(
                    emotion=Emotion.neutral,
                    intensity=0.2,
                    pace_wpm=110,
                    style="documentary",
                    direction="Read plainly and carefully.",
                ),
            )
        ],
    )


def test_offline_preflight_rejects_remote_active_tts_model(tmp_path: Path):
    config = AppConfig.model_validate(
        {
            "models": {
                "offline": True,
                "tts_model": "owner/remote-model",
                "aligner_model": str(tmp_path / "aligner"),
                "sfx_assets_dir": str(tmp_path / "sfx"),
                "bgm_assets_dir": str(tmp_path / "bgm"),
            }
        }
    )
    (tmp_path / "aligner").mkdir()

    with pytest.raises(PreflightError, match="TTS model"):
        _preflight_offline_models(_minimal_plan(), config, tmp_path)


def test_offline_preflight_accepts_approved_assets_without_generator_models(tmp_path: Path):
    for name in ["voice", "sfx", "bgm", "aligner"]:
        (tmp_path / name).mkdir()
    config = AppConfig.model_validate(
        {
            "models": {
                "offline": True,
                "voice_assets_dir": str(tmp_path / "voice"),
                "sfx_assets_dir": str(tmp_path / "sfx"),
                "bgm_assets_dir": str(tmp_path / "bgm"),
                "aligner_model": str(tmp_path / "aligner"),
            }
        }
    )

    _preflight_offline_models(_minimal_plan(), config, tmp_path)
