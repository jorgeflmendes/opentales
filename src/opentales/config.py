from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class ModelConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    planner_url: str = "http://127.0.0.1:8080/v1/chat/completions"
    planner_model: str = "Qwen3.5-9B-Q5_K_M"
    tts_backend: Literal["voice_design", "voice_clone", "custom_voice", "voxcpm2"] = "voice_design"
    tts_python: Path = Path(".venvs/qwen-tts/Scripts/python.exe")
    tts_model: str = "models/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
    tts_speaker: str | None = None
    tts_reference_audio: Path | None = None
    tts_reference_text: str | None = None
    tts_enable_time_stretch: bool = False
    tts_min_time_stretch: float = Field(default=0.95, ge=0.9, le=1)
    tts_max_time_stretch: float = Field(default=1.05, ge=1, le=1.2)
    tts_cfg_value: float = Field(default=2.0, ge=0.5, le=5)
    tts_inference_steps: int = Field(default=20, ge=5, le=100)
    tts_reference_audition_takes: int = Field(default=6, ge=1, le=12)
    sfx_backend: Literal["stable_audio_3", "tangoflux", "moss_sfx_v2"] = "stable_audio_3"
    sfx_python: Path = Path(".venvs/stable-audio-3/Scripts/python.exe")
    sfx_model: str = "medium"
    acestep_python: Path = Path(".venvs/acestep/Scripts/python.exe")
    bgm_backend: Literal["acestep", "stable_audio_3", "inspiremusic"] = "acestep"
    music_python: Path = Path(".venvs/stable-audio-3/Scripts/python.exe")
    music_model: str = "models/Stable-Audio-3-Medium"
    music_takes_per_group: int = Field(default=4, ge=1, le=6)
    music_steps: int = Field(default=8, ge=4, le=100)
    music_cfg_scale: float = Field(default=1.0, ge=0.1, le=15)
    music_min_semantic_margin: float = Field(default=0.15, ge=-1, le=1)
    music_identity_groups: list[str] = Field(default_factory=list)
    inspiremusic_root: Path = Path("vendor/FunMusic")
    inspiremusic_model: Path = Path("models/InspireMusic-1.5B-Long")
    inspiremusic_takes_per_group: int = Field(default=2, ge=1, le=4)
    inspiremusic_max_generation_s: float = Field(default=40, ge=10, le=120)
    acestep_root: Path = Path("vendor/ACE-Step-1.5")
    acestep_model: str = "acestep-v15-sft"
    acestep_lm: str = "acestep-5Hz-lm-1.7B"
    acestep_steps: int = Field(default=8, ge=4, le=100)
    aligner_python: Path = Path(".venvs/aligner/Scripts/python.exe")
    aligner_model: str = "large-v3-turbo"
    offline: bool = True
    voice_assets_dir: Path | None = None
    sfx_assets_dir: Path | None = None
    bgm_assets_dir: Path | None = None
    tts_takes_per_beat: int = Field(default=2, ge=1, le=6)
    tts_batch_size: int = Field(default=8, ge=1, le=32)
    sfx_steps: int = Field(default=50, ge=4, le=200)
    sfx_cfg_scale: float = Field(default=4.5, ge=0.5, le=15)
    sfx_sigma_shift: float = Field(default=5.0, ge=1, le=10)
    sfx_hero_takes: int = Field(default=2, ge=1, le=4)
    sfx_other_takes: int = Field(default=1, ge=1, le=3)
    sfx_min_semantic_score: float = Field(default=0.15, ge=-1, le=1)
    sfx_min_semantic_margin: float = Field(default=0.1, ge=-1, le=1)
    audio_selector_python: Path = Path(".venvs/stable-audio-3/Scripts/python.exe")
    audio_selector_model: str = "laion/clap-htsat-unfused"
    acestep_group_render: bool = False
    acestep_takes_per_group: int = Field(default=1, ge=1, le=3)
    acestep_guidance_scale: float = Field(default=7.0, ge=1, le=15)
    acestep_shift: float = Field(default=1.0, ge=0.5, le=5)
    acestep_offload_to_cpu: bool = True
    acestep_offload_dit_to_cpu: bool = True
    worker_timeout_s: int = Field(default=7200, ge=1)

    @model_validator(mode="after")
    def reference_is_complete(self) -> "ModelConfig":
        if (self.tts_reference_audio is None) != (self.tts_reference_text is None):
            raise ValueError("tts_reference_audio and tts_reference_text must be set together")
        return self


class AudioConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sample_rate: int = Field(default=48000, ge=44100)
    target_lufs: float = Field(default=-16, ge=-24, le=-9)
    true_peak_dbtp: float = Field(default=-1.0, ge=-3, le=-0.1)
    lra: float = Field(default=7, ge=1, le=20)
    voice_target_dbfs: float = Field(default=-20, ge=-30, le=-10)
    duck_threshold_dbfs: float = Field(default=-42, ge=-70, le=-10)
    duck_reduction_db: float = Field(default=-12, ge=-30, le=-1)
    duck_attack_ms: int = Field(default=35, ge=1, le=500)
    duck_release_ms: int = Field(default=420, ge=20, le=3000)
    sfx_headroom_db: float = Field(default=-3, ge=-12, le=-0.1)
    bgm_highpass_hz: float = Field(default=35, ge=15, le=120)
    bgm_bass_cut_db: float = Field(default=-4, ge=-12, le=0)
    bgm_presence_db: float = Field(default=3.5, ge=0, le=9)
    bgm_default_width: float = Field(default=1.3, ge=0.5, le=2)
    sfx_default_width: float = Field(default=1.2, ge=0.5, le=2)
    bgm_gain_offset_db: float = Field(default=0, ge=-6, le=6)
    bgm_min_side_db: float = Field(default=-7, ge=-20, le=-1)
    bgm_max_side_db: float = Field(default=-6, ge=-20, le=-1)
    sfx_min_side_db: float = Field(default=-9, ge=-20, le=-1)
    music_loop_crossfade_ms: int = Field(default=1500, ge=50, le=10000)
    music_natural_end_tail_ms: int = Field(default=3500, ge=250, le=15000)
    music_natural_end_crossfade_ms: int = Field(default=1200, ge=50, le=8000)
    music_min_fade_out_ms: int = Field(default=1800, ge=0, le=15000)
    archive_split_release_ms: int = Field(default=140, ge=0, le=1000)
    archive_split_search_ms: int = Field(default=700, ge=0, le=3000)
    archive_split_min_quiet_ms: int = Field(default=45, ge=5, le=500)
    archive_split_quiet_threshold_dbfs: float = Field(default=-46, ge=-80, le=-20)
    archive_split_next_word_guard_ms: int = Field(default=20, ge=0, le=500)
    archive_splice_microfade_ms: int = Field(default=10, ge=0, le=100)
    ffmpeg_timeout_s: int = Field(default=900, ge=1)


class AppConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    models: ModelConfig = ModelConfig()
    audio: AudioConfig = AudioConfig()
    seed: int = Field(default=20260630, ge=0, le=2**63 - 1)
    ffmpeg: str = "ffmpeg"
    ffprobe: str = "ffprobe"


def load_config(path: Path) -> AppConfig:
    with path.open("r", encoding="utf-8") as handle:
        return AppConfig.model_validate(yaml.safe_load(handle) or {})
