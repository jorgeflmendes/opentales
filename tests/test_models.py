import pytest
from pydantic import ValidationError

from opentales.models import ProductionPlan


def valid_plan() -> dict:
    return {
        "title": "Test",
        "language": "en-US",
        "synopsis": "A short test.",
        "narrator_persona": "Adult voice, intimate, deep, and credible.",
        "scenes": [
            {
                "id": "scene-01",
                "narration": "The door opened slowly. Then, there was silence.",
                "delivery": {
                    "emotion": "suspense",
                    "intensity": 0.7,
                    "pace_wpm": 115,
                    "style": "intimate",
                    "direction": "Start restrained and end almost in a whisper.",
                },
                "pauses": [{"after_text": "slowly.", "occurrence": 1, "duration_ms": 900}],
                "sfx": [
                    {
                        "id": "door-01",
                        "prompt": "Old oak door slowly creaking in a narrow hallway",
                        "anchor": {
                            "text": "The door opened",
                            "occurrence": 1,
                            "offset_ms": -150,
                        },
                        "duration_s": 2.5,
                    }
                ],
                "bgm": {
                    "prompt": "Low dark cello drone, sparse and unresolved",
                    "intensity": 0.35,
                },
            }
        ],
    }


def test_plan_accepts_exact_anchors() -> None:
    assert ProductionPlan.model_validate(valid_plan()).scenes[0].id == "scene-01"


def test_plan_defaults_to_english() -> None:
    data = valid_plan()
    del data["language"]

    assert ProductionPlan.model_validate(data).language == "en-US"


def test_plan_rejects_missing_anchor() -> None:
    data = valid_plan()
    data["scenes"][0]["sfx"][0]["anchor"]["text"] = "nonexistent text"
    with pytest.raises(ValidationError, match="Textual anchor"):
        ProductionPlan.model_validate(data)


def test_performance_beats_must_cover_narration_in_order() -> None:
    data = valid_plan()
    data["scenes"][0]["performance_beats"] = [
        {
            "text": "The door opened slowly.",
            "emotion": "suspense",
            "intensity": 0.7,
            "pace_wpm": 102,
            "style": "restrained suspense",
            "direction": "Restrained, with rising tension.",
            "pause_after_ms": 700,
            "emphasis_words": ["slowly"],
        },
        {
            "text": "Then, there was silence.",
            "emotion": "fear",
            "intensity": 0.8,
            "pace_wpm": 88,
            "style": "restrained suspense",
            "direction": "Slows down and ends almost voiceless.",
        },
    ]
    plan = ProductionPlan.model_validate(data)
    assert plan.scenes[0].performance_beats[1].pace_wpm == 88

    data["scenes"][0]["performance_beats"][1]["text"] = "Different text."
    with pytest.raises(ValidationError, match="performance_beats"):
        ProductionPlan.model_validate(data)


def test_archival_voice_requires_verifiable_public_source() -> None:
    data = valid_plan()
    data["scenes"][0]["archival_clips"] = [
        {
            "id": "call-01",
            "speaker": "Named emergency caller",
            "source_kind": "emergency_call",
            "source_url": "invented recording",
            "source_title": "Public emergency call release",
            "license_or_public_basis": "Released by the responsible public authority.",
            "verification_notes": "Matched against the authority's published transcript.",
            "transcript": "Please send someone.",
            "local_file": "archive/call.wav",
            "sha256": "a" * 64,
            "anchor": {"text": "Then, there was silence."},
        }
    ]
    with pytest.raises(ValidationError, match="source_url"):
        ProductionPlan.model_validate(data)


def _archive_clip(clip_id: str) -> dict:
    return {
        "id": clip_id,
        "speaker": "Named emergency caller",
        "source_kind": "emergency_call",
        "source_url": "https://example.com/call.wav",
        "source_title": "Public emergency call release",
        "license_or_public_basis": "Released by the responsible public authority.",
        "verification_notes": "Matched against the authority's published transcript.",
        "transcript": "Please send someone.",
        "local_file": "archive/call.wav",
        "sha256": "a" * 64,
        "anchor": {"text": "Then, there was silence."},
    }


def test_duplicate_archival_ids_are_rejected() -> None:
    data = valid_plan()
    data["scenes"][0]["archival_clips"] = [_archive_clip("call-01"), _archive_clip("call-01")]

    with pytest.raises(ValidationError, match="archival clip ids"):
        ProductionPlan.model_validate(data)


def test_archival_id_cannot_collide_with_sfx_id() -> None:
    data = valid_plan()
    data["scenes"][0]["archival_clips"] = [_archive_clip("door-01")]

    with pytest.raises(ValidationError, match="render asset ids"):
        ProductionPlan.model_validate(data)


def test_region_id_cannot_collide_with_sfx_or_archive_id() -> None:
    data = valid_plan()
    scene = data["scenes"][0]
    scene["markers"] = [
        {"id": "start", "word_index": 0},
        {"id": "end", "word_index": 2},
    ]
    scene["regions"] = [
        {
            "id": "door-01",
            "source": {
                "kind": "music",
                "mode": "generate",
                "prompt": "Low sustained investigative underscore",
                "negative_prompt": "vocals, speech",
            },
            "from_marker": "start",
            "to_marker": "end",
            "fit": "loop",
            "gain_db": -24,
            "fade_in_ms": 0,
            "fade_out_ms": 0,
            "fade_curve": "linear",
            "pan": 0,
            "width": 1,
            "role": "ambience",
        }
    ]

    with pytest.raises(ValidationError, match="render asset ids"):
        ProductionPlan.model_validate(data)
