import re
from pathlib import Path

import yaml

from opentales.config import load_config

ROOT = Path(__file__).resolve().parents[1]
REVISION_PATTERN = re.compile(r"[0-9a-f]{40}")


def test_production_model_manifest_is_pinned_and_matches_config() -> None:
    manifest = yaml.safe_load((ROOT / "configs" / "models.lock.yaml").read_text("utf-8"))
    models = manifest["models"]

    assert manifest["schema_version"] == 1
    assert len({entry["local_dir"] for entry in models.values()}) == len(models)
    assert all(REVISION_PATTERN.fullmatch(entry["revision"]) for entry in models.values())

    config = load_config(ROOT / "configs" / "production.yaml")
    assert config.models.tts_model == models["voxcpm2"]["local_dir"]
    assert config.models.sfx_model == models["stable_audio_3_medium"]["local_dir"]
    assert config.models.music_model == models["stable_audio_3_medium"]["local_dir"]
    assert config.models.aligner_model == models["faster_whisper_large_v3"]["local_dir"]
    assert config.models.audio_selector_model == models["clap_audio_selector"]["local_dir"]


def test_source_repositories_are_pinned() -> None:
    manifest = yaml.safe_load((ROOT / "configs" / "models.lock.yaml").read_text("utf-8"))
    assert all(
        REVISION_PATTERN.fullmatch(entry["revision"])
        for entry in manifest["source_repositories"].values()
    )


def test_demo_uses_pinned_production_voice_and_keeps_qwen_optional() -> None:
    manifest = yaml.safe_load((ROOT / "configs" / "models.lock.yaml").read_text("utf-8"))
    voxcpm2 = manifest["models"]["voxcpm2"]
    qwen = manifest["optional_models"]["qwen3_tts_voice_design"]
    config = load_config(ROOT / "configs" / "demo.yaml")

    assert REVISION_PATTERN.fullmatch(qwen["revision"])
    assert config.models.offline is True
    assert config.models.tts_backend == "voxcpm2"
    assert config.models.tts_model == voxcpm2["local_dir"]
