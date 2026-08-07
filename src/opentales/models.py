from __future__ import annotations

import re
from enum import Enum
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Emotion(str, Enum):
    neutral = "neutral"
    intimate = "intimate"
    suspense = "suspense"
    fear = "fear"
    urgency = "urgency"
    melancholy = "melancholy"
    anger = "anger"
    relief = "relief"
    wonder = "wonder"


class Delivery(StrictModel):
    emotion: Emotion
    intensity: float = Field(ge=0, le=1)
    pace_wpm: int = Field(ge=70, le=220)
    style: str = Field(min_length=2, max_length=120)
    direction: str = Field(min_length=4, max_length=500)
    gain_db: float = Field(default=0, ge=-9, le=6)


class PerformanceBeat(StrictModel):
    text: str = Field(min_length=1)
    emotion: Emotion
    intensity: float = Field(ge=0, le=1)
    pace_wpm: int = Field(ge=70, le=220)
    style: str = Field(min_length=2, max_length=120)
    direction: str = Field(min_length=4, max_length=500)
    pause_before_ms: int = Field(default=0, ge=0, le=5000)
    pause_after_ms: int = Field(default=0, ge=0, le=5000)
    breath_before: bool = False
    emphasis_words: list[str] = Field(default_factory=list, max_length=12)
    voice_persona: str | None = Field(default=None, min_length=10, max_length=1000)
    speaker: str | None = Field(default=None, min_length=1, max_length=160)
    speaker_reference_audio: Path | None = None
    speaker_reference_text: str | None = Field(default=None, min_length=1, max_length=1000)
    speaker_reference_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")

    @model_validator(mode="after")
    def speaker_reference_is_complete(self) -> "PerformanceBeat":
        reference = (
            self.speaker_reference_audio,
            self.speaker_reference_text,
            self.speaker_reference_sha256,
        )
        if any(value is not None for value in reference) and not all(
            value is not None for value in reference
        ):
            raise ValueError("speaker reference audio, text, and sha256 must be set together")
        return self


class DramaticPause(StrictModel):
    after_text: str = Field(min_length=1, max_length=160)
    occurrence: int = Field(default=1, ge=1)
    duration_ms: int = Field(ge=80, le=5000)


class TextAnchor(StrictModel):
    text: str = Field(min_length=1, max_length=160)
    occurrence: int = Field(default=1, ge=1)
    offset_ms: int = Field(default=0, ge=-10000, le=10000)


class TimelineMarker(StrictModel):
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]*$")
    word_index: int = Field(ge=0)
    offset_ms: int = Field(default=0, ge=-30000, le=30000)


class RegionSource(StrictModel):
    kind: str = Field(pattern=r"^(music|sfx)$")
    mode: str = Field(pattern=r"^(file|generate)$")
    prompt: str = Field(min_length=4, max_length=600)
    negative_prompt: str = Field(max_length=400)
    source_file: Path | None = None
    source_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    generation_seed: int | None = Field(default=None, ge=0, le=2**63 - 1)
    generation_duration_s: float | None = Field(default=None, ge=0.1, le=600)
    intensity: float | None = Field(default=None, ge=0, le=1)
    bpm: int | None = Field(default=None, ge=30, le=300)
    key: str | None = Field(default=None, max_length=24)
    brightness: float = Field(default=0.5, ge=0, le=1)
    perspective: str = Field(default="medium", max_length=80)

    @model_validator(mode="after")
    def source_is_consistent(self) -> "RegionSource":
        fixed = self.source_file is not None or self.source_sha256 is not None
        if self.mode == "file" and (self.source_file is None or self.source_sha256 is None):
            raise ValueError("file region sources require file and sha256")
        if self.mode == "generate" and fixed:
            raise ValueError("generated region sources cannot contain a fixed file")
        return self


class AudioRegion(StrictModel):
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]*$")
    source: RegionSource
    from_marker: str
    to_marker: str
    from_offset_ms: int = Field(default=0, ge=-30000, le=30000)
    to_offset_ms: int = Field(default=0, ge=-30000, le=30000)
    fit: str = Field(pattern=r"^(loop|trim|stretch)$")
    gain_db: float = Field(ge=-60, le=6)
    fade_in_ms: int = Field(ge=0, le=30000)
    fade_out_ms: int = Field(ge=0, le=30000)
    fade_curve: str = Field(pattern=r"^(linear|equal_power|s_curve)$")
    pan: float = Field(ge=-1, le=1)
    width: float = Field(ge=0, le=2)
    role: str = Field(pattern=r"^(hero|support|ambience)$")
    duck_reduction_db: float | None = Field(default=None, ge=-30, le=-1)
    duck_attack_ms: int | None = Field(default=None, ge=1, le=3000)
    duck_release_ms: int | None = Field(default=None, ge=20, le=5000)
    lfo_freq: float | None = Field(default=None, ge=0.1, le=20.0)
    lfo_depth: float | None = Field(default=None, ge=0.0, le=1.0)
    lfo_type: str = Field(default="sine", pattern=r"^(sine|square|triangle|saw)$")
    effect: str | None = Field(default=None, pattern=r"^(telephone|radio|muffled|megaphone)$")
    reverb: float = Field(default=0.0, ge=0.0, le=1.0)
    pan_to: float | None = Field(default=None, ge=-1.0, le=1.0)
    gain_to_db: float | None = Field(default=None, ge=-60.0, le=6.0)
    automation_duration_ms: int | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def modulation_is_complete(self) -> "AudioRegion":
        if (self.lfo_freq is None) != (self.lfo_depth is None):
            raise ValueError("region LFO frequency and depth must be set together")
        if (
            self.automation_duration_ms is not None
            and self.pan_to is None
            and self.gain_to_db is None
        ):
            raise ValueError("region automation duration requires pan_to or gain_to_db")
        return self


class RegionTransition(StrictModel):
    from_region: str
    to_region: str
    at_marker: str
    duration_ms: int = Field(gt=0, le=30000)
    curve: str = Field(pattern=r"^(linear|equal_power|s_curve)$")


class SfxCue(StrictModel):
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]*$")
    prompt: str = Field(min_length=4, max_length=500)
    negative_prompt: str = Field(default="", max_length=300)
    anchor: TextAnchor
    duration_s: float = Field(ge=0.1, le=120)
    gain_db: float = Field(default=-12, ge=-48, le=6)
    pan: float = Field(default=0, ge=-1, le=1)
    pan_to: float | None = Field(default=None, ge=-1, le=1)
    lfo_freq: float | None = Field(default=None, ge=0.1, le=20.0)
    lfo_depth: float | None = Field(default=None, ge=0.0, le=1.0)
    lfo_type: str = Field(default="sine", pattern=r"^(sine|square|triangle|saw)$")
    effect: str | None = Field(default=None, pattern=r"^(telephone|radio|muffled|megaphone)$")
    automation_duration_s: float | None = Field(default=None, gt=0)
    gain_to_db: float | None = Field(default=None, ge=-48, le=6)
    reverb: float | None = Field(default=None, ge=0.0, le=1.0)
    perspective: str = Field(default="medium", max_length=80)
    role: str = Field(default="support", pattern=r"^(hero|support|ambience)$")
    width: float = Field(default=1.0, ge=0, le=2)
    placement: str = Field(default="under", pattern=r"^(under|after_anchor)$")
    narration_pause_ms: int = Field(default=0, ge=0, le=5000)
    source_file: Path | None = None
    source_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    generation_seed: int | None = Field(default=None, ge=0, le=2**63 - 1)
    scene_offset_ms: int | None = Field(default=None, ge=0, le=600000)

    @model_validator(mode="after")
    def source_is_complete(self) -> "SfxCue":
        if (self.source_file is None) != (self.source_sha256 is None):
            raise ValueError("SFX source_file and source_sha256 must be set together")
        if (self.lfo_freq is None) != (self.lfo_depth is None):
            raise ValueError("SFX LFO frequency and depth must be set together")
        if (
            self.automation_duration_s is not None
            and self.pan_to is None
            and self.gain_to_db is None
        ):
            raise ValueError("SFX automation duration requires pan_to or gain_to_db")
        return self


class ArchivalClip(StrictModel):
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]*$")
    speaker: str = Field(min_length=2, max_length=160)
    source_kind: str = Field(
        pattern=r"^(emergency_call|public_statement|public_interview|court_recording|news_archive)$"
    )
    source_url: str = Field(pattern=r"^https?://", max_length=1000)
    source_title: str = Field(min_length=4, max_length=300)
    license_or_public_basis: str = Field(min_length=8, max_length=500)
    verification_notes: str = Field(min_length=8, max_length=1000)
    transcript: str = Field(min_length=1, max_length=5000)
    local_file: Path
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    anchor: TextAnchor
    pre_roll_ms: int = Field(default=250, ge=0, le=5000)
    post_roll_ms: int = Field(default=500, ge=0, le=5000)
    gain_db: float = Field(default=-23, ge=-40, le=-12)
    placement: str = Field(default="blocking", pattern=r"^(blocking|overlay)$")
    effect: str | None = Field(default=None, pattern=r"^(telephone|radio|muffled|megaphone)$")
    reverb: float = Field(default=0.0, ge=0.0, le=1.0)


class BgmCue(StrictModel):
    prompt: str = Field(min_length=4, max_length=600)
    negative_prompt: str = Field(
        default="vocals, singing, speech, lead melody, harsh transients", max_length=300
    )
    intensity: float = Field(ge=0, le=1)
    gain_db: float = Field(default=-25, ge=-48, le=-6)
    continuity_group: str = Field(default="main", min_length=1, max_length=80)
    bpm: int | None = Field(default=None, ge=30, le=300)
    key: str | None = Field(default=None, max_length=24)
    brightness: float = Field(default=0.5, ge=0, le=1)
    width: float = Field(default=1.25, ge=0.5, le=2)
    stop_before_narration: bool = False
    fade_in_ms: int = Field(default=700, ge=0, le=10000)
    fade_out_ms: int = Field(default=1200, ge=0, le=10000)
    duck_reduction_db: float | None = Field(default=None, ge=-30, le=-1)
    duck_attack_ms: int | None = Field(default=None, ge=1, le=3000)
    duck_release_ms: int | None = Field(default=None, ge=20, le=5000)
    post_narration_ms: int | None = Field(default=None, ge=0, le=60000)
    source_file: Path | None = None
    source_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    generation_seed: int | None = Field(default=None, ge=0, le=2**63 - 1)

    @model_validator(mode="after")
    def source_is_complete(self) -> "BgmCue":
        if (self.source_file is None) != (self.source_sha256 is None):
            raise ValueError("BGM source_file and source_sha256 must be set together")
        return self


class Scene(StrictModel):
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]*$")
    narration: str = Field(min_length=1)
    delivery: Delivery
    performance_beats: list[PerformanceBeat] = Field(default_factory=list)
    pauses: list[DramaticPause] = Field(default_factory=list)
    sfx: list[SfxCue] = Field(default_factory=list)
    archival_clips: list[ArchivalClip] = Field(default_factory=list)
    markers: list[TimelineMarker] = Field(default_factory=list)
    regions: list[AudioRegion] = Field(default_factory=list)
    transitions: list[RegionTransition] = Field(default_factory=list)
    bgm: BgmCue | None = None
    pre_silence_ms: int = Field(default=0, ge=0, le=60000)
    music_lead_in_ms: int = Field(default=0, ge=0, le=60000)
    gap_after_ms: int = Field(default=350, ge=0, le=60000)

    @model_validator(mode="after")
    def anchors_exist(self) -> "Scene":
        if self.music_lead_in_ms and self.bgm is None:
            raise ValueError("music_lead_in_ms requires a BGM cue")
        if self.bgm and self.bgm.stop_before_narration and not self.music_lead_in_ms:
            raise ValueError("stop_before_narration requires music_lead_in_ms")
        normalized = _normalize(self.narration)
        anchors = [p.after_text for p in self.pauses]
        anchors.extend(c.anchor.text for c in self.sfx)
        anchors.extend(c.anchor.text for c in self.archival_clips)
        for anchor in anchors:
            if _normalize(anchor) not in normalized:
                raise ValueError(f"Textual anchor not found in narration: {anchor!r}")
        marker_ids = [marker.id for marker in self.markers]
        marker_set = set(marker_ids)
        marker_positions = {marker.id: marker.word_index for marker in self.markers}
        region_dict = {region.id: region for region in self.regions}
        if len(region_dict) != len(self.regions):
            raise ValueError("region ids must be unique inside a scene")

        narration_word_count = len(self.narration.split())
        if any(pos > narration_word_count for pos in marker_positions.values()):
            raise ValueError("marker word index exceeds narration length")

        for region in self.regions:
            if region.from_marker not in marker_set or region.to_marker not in marker_set:
                raise ValueError(f"region {region.id!r} references an unknown marker")
            if marker_positions[region.from_marker] >= marker_positions[region.to_marker]:
                raise ValueError(f"region {region.id!r} must have a positive marker range")

        outgoing_regions = [item.from_region for item in self.transitions]
        incoming_regions = [item.to_region for item in self.transitions]
        if len(outgoing_regions) != len(set(outgoing_regions)):
            raise ValueError("a region cannot have multiple outgoing transitions")
        if len(incoming_regions) != len(set(incoming_regions)):
            raise ValueError("a region cannot have multiple incoming transitions")

        for transition in self.transitions:
            if transition.from_region not in region_dict or transition.to_region not in region_dict:
                raise ValueError("transition references an unknown region")
            if transition.at_marker not in marker_set:
                raise ValueError("transition references an unknown marker")

            outgoing = region_dict[transition.from_region]
            incoming = region_dict[transition.to_region]
            if outgoing.to_marker != transition.at_marker:
                raise ValueError("transition marker must end the outgoing region")
            if incoming.from_marker != transition.at_marker:
                raise ValueError("transition marker must start the incoming region")
            if outgoing.to_offset_ms or incoming.from_offset_ms:
                raise ValueError("transition edges cannot use marker offsets")
        for cue in self.sfx:
            if (
                cue.placement == "after_anchor"
                and cue.narration_pause_ms
                and not cue.anchor.text.rstrip().endswith((".", "!", "?"))
            ):
                raise ValueError(
                    "An after_anchor SFX requesting a pause must anchor to a "
                    f"complete sentence: {cue.anchor.text!r}"
                )
        if self.performance_beats:
            beat_text = _normalize(" ".join(beat.text for beat in self.performance_beats))
            if beat_text != normalized:
                raise ValueError(
                    "performance_beats must fully cover the narration in the exact same order"
                )
            for beat in self.performance_beats:
                for emphasis in beat.emphasis_words:
                    if _normalize(emphasis) not in _normalize(beat.text):
                        raise ValueError(f"Emphasis not found in performance beat: {emphasis!r}")
        return self


class ProductionPlan(StrictModel):
    schema_version: str = Field(default="1.0", pattern=r"^1\.\d+$")
    title: str = Field(min_length=1, max_length=200)
    language: str = Field(default="en-US", pattern=r"^[a-z]{2}(?:-[A-Z]{2})?$")
    synopsis: str = Field(min_length=1, max_length=1000)
    narrator_persona: str = Field(min_length=10, max_length=1000)
    narrator_voice_seed: int | None = Field(default=None, ge=0, le=2**63 - 1)
    narrator_voice_pitch_hz: float | None = Field(default=None, ge=70, le=300)
    narrator_reference_audio: Path | None = None
    narrator_reference_text: str | None = Field(default=None, min_length=1, max_length=1000)
    narrator_reference_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    generation_seed: int | None = Field(default=None, ge=0, le=2**63 - 1)
    scenes: list[Scene] = Field(min_length=1)

    @model_validator(mode="after")
    def unique_ids(self) -> "ProductionPlan":
        reference_fields = (
            self.narrator_reference_audio,
            self.narrator_reference_text,
            self.narrator_reference_sha256,
        )
        if any(value is not None for value in reference_fields) and not all(
            value is not None for value in reference_fields
        ):
            raise ValueError("narrator reference audio, text, and sha256 must be set together")
        scene_ids = [scene.id for scene in self.scenes]
        if len(scene_ids) != len(set(scene_ids)):
            raise ValueError("Scene ids must be unique")

        cue_ids = [cue.id for scene in self.scenes for cue in scene.sfx]
        archive_ids = [clip.id for scene in self.scenes for clip in scene.archival_clips]
        region_ids = [region.id for scene in self.scenes for region in scene.regions]
        render_ids = cue_ids + archive_ids + region_ids
        if len(cue_ids) != len(set(cue_ids)):
            raise ValueError("SFX ids must be unique")
        if len(archive_ids) != len(set(archive_ids)):
            raise ValueError("archival clip ids must be globally unique")
        if len(region_ids) != len(set(region_ids)):
            raise ValueError("audio region ids must be globally unique")
        if len(render_ids) != len(set(render_ids)):
            raise ValueError(
                "render asset ids must be globally unique across sfx, archival clips and regions"
            )
        return self


class WordTiming(StrictModel):
    word: str
    start_s: float = Field(ge=0)
    end_s: float = Field(ge=0)


class SceneTiming(StrictModel):
    scene_id: str
    start_s: float = Field(ge=0)
    end_s: float = Field(ge=0)
    voice_file: Path
    words: list[WordTiming] = Field(default_factory=list)


class ResolvedSfx(StrictModel):
    cue_id: str
    scene_id: str
    start_s: float = Field(ge=0)
    file: Path
    gain_db: float
    pan: float
    pan_to: float | None = None
    lfo_freq: float | None = None
    lfo_depth: float | None = None
    lfo_type: str = Field(default="sine", pattern=r"^(sine|square|triangle|saw)$")
    effect: str | None = None
    automation_duration_s: float | None = Field(default=None, gt=0)
    gain_to_db: float | None = None
    reverb: float | None = None
    role: str = "support"
    width: float = 1.0

    @model_validator(mode="after")
    def modulation_is_complete(self) -> "ResolvedSfx":
        if (self.lfo_freq is None) != (self.lfo_depth is None):
            raise ValueError("resolved SFX LFO frequency and depth must be set together")
        if (
            self.automation_duration_s is not None
            and self.pan_to is None
            and self.gain_to_db is None
        ):
            raise ValueError("resolved SFX automation duration requires pan_to or gain_to_db")
        return self


class ResolvedArchive(StrictModel):
    clip_id: str
    scene_id: str
    start_s: float = Field(ge=0)
    file: Path
    gain_db: float
    speaker: str
    source_url: str
    effect: str | None = None
    reverb: float = 0.0


class ResolvedMarker(StrictModel):
    id: str
    scene_id: str
    time_s: float = Field(ge=0)


class ResolvedAudioRegion(StrictModel):
    id: str
    scene_id: str
    kind: str = Field(pattern=r"^(music|sfx)$")
    start_s: float = Field(ge=0)
    end_s: float = Field(gt=0)
    file: Path
    fit: str = Field(pattern=r"^(loop|trim|stretch)$")
    gain_db: float
    fade_in_ms: int
    fade_out_ms: int
    fade_curve: str
    pan: float
    width: float
    brightness: float = Field(default=0.5, ge=0, le=1)
    role: str
    effect: str | None = None
    duck_reduction_db: float | None = None
    duck_attack_ms: int | None = None
    duck_release_ms: int | None = None
    lfo_freq: float | None = None
    lfo_depth: float | None = None
    lfo_type: str = Field(default="sine", pattern=r"^(sine|square|triangle|saw)$")
    reverb: float = Field(default=0.0, ge=0.0, le=1.0)
    pan_to: float | None = Field(default=None, ge=-1.0, le=1.0)
    gain_to_db: float | None = None
    automation_duration_s: float | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def modulation_is_complete(self) -> "ResolvedAudioRegion":
        if (self.lfo_freq is None) != (self.lfo_depth is None):
            raise ValueError("resolved region LFO frequency and depth must be set together")
        if (
            self.automation_duration_s is not None
            and self.pan_to is None
            and self.gain_to_db is None
        ):
            raise ValueError("resolved region automation duration requires pan_to or gain_to_db")
        return self


class Timeline(StrictModel):
    sample_rate: int = Field(default=48000, ge=44100)
    duration_s: float = Field(gt=0)
    scenes: list[SceneTiming]
    sfx: list[ResolvedSfx] = Field(default_factory=list)
    archival_clips: list[ResolvedArchive] = Field(default_factory=list)
    markers: list[ResolvedMarker] = Field(default_factory=list)
    regions: list[ResolvedAudioRegion] = Field(default_factory=list)


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.casefold().strip())
