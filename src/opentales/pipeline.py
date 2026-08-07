from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soundfile as sf
from rich.progress import BarColumn, Progress, SpinnerColumn, TaskProgressColumn, TextColumn

from .alignment import (
    resolve_anchor,
    resolve_anchor_end,
    word_error_rate,
)
from .audio import (
    analyze_loudness,
    db_to_amp,
    insert_silences,
    load_audio,
    process_voice_ffmpeg,
    write_audio,
)
from .config import AppConfig
from .jobs import run_worker
from .mixer import mix_and_master
from .models import (
    ArchivalClip,
    ProductionPlan,
    ResolvedArchive,
    ResolvedAudioRegion,
    ResolvedSfx,
    SceneTiming,
    SfxCue,
    Timeline,
    WordTiming,
)
from .quality import write_quality_report
from .region_timeline import resolve_region_layout
from .seeds import derive_seed
from .subtitles import export_subtitles


class PreflightError(RuntimeError):
    pass


def _resolve(root: Path, path: Path) -> Path:
    return path if path.is_absolute() else (root / path).resolve()


def _require(path: Path, label: str) -> None:
    if not path.exists():
        raise PreflightError(f"{label} not found: {path}")


def _hash_file_stream(path: Path, chunk_size: int = 65536) -> str:
    """Calculates SHA-256 of a file using streaming chunks to prevent RAM exhaustion."""
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_sfx_assets(
    cues: list[SfxCue],
    sfx_files: dict[str, Path],
    rejected_sfx: list[str],
) -> None:
    expected = {cue.id for cue in cues}
    rejected = sorted(expected.intersection(rejected_sfx))
    if rejected:
        raise RuntimeError(f"SFX rejected by the audio selector: {', '.join(rejected)}")
    missing = sorted(expected - set(sfx_files))
    if missing:
        raise RuntimeError(f"Planned SFX has no rendered asset: {', '.join(missing)}")


def _require_bgm_assets(items: list[dict], bgm_files: dict[str, Path]) -> None:
    expected = {str(item["id"]) for item in items}
    missing = sorted(expected - set(bgm_files))
    if missing:
        raise RuntimeError(f"Planned BGM has no approved asset: {', '.join(missing)}")


def _narration_wer_by_scene(
    plan: ProductionPlan,
    words_by_scene: dict[str, list[WordTiming]],
) -> dict[str, float]:
    return {
        scene.id: word_error_rate(
            scene.narration,
            [word.word for word in words_by_scene[scene.id]],
        )
        for scene in plan.scenes
    }


def _resolve_sfx_start(scene, timing: SceneTiming, cue: SfxCue) -> float:
    if cue.scene_offset_ms is not None:
        scene_origin = timing.start_s - (scene.pre_silence_ms + scene.music_lead_in_ms) / 1000
        return scene_origin + cue.scene_offset_ms / 1000
    relative = (
        resolve_anchor_end(timing.words, cue.anchor)
        if cue.placement == "after_anchor"
        else resolve_anchor(timing.words, cue.anchor)
    )
    return timing.start_s + relative


def _archive_insertion_position(words: list[WordTiming], clip: ArchivalClip) -> float:
    return resolve_anchor_end(words, clip.anchor)


def _safe_archive_insertion_position(
    audio: np.ndarray,
    sample_rate: int,
    words: list[WordTiming],
    requested_s: float,
    *,
    release_ms: int,
    search_ms: int,
    min_quiet_ms: int,
    quiet_threshold_dbfs: float,
    next_word_guard_ms: int,
) -> float:
    duration_s = len(audio) / sample_rate
    requested_s = max(0.0, min(duration_s, requested_s))
    next_word_starts = [word.start_s for word in words if word.start_s > requested_s + 1e-6]
    latest_s = duration_s
    if next_word_starts:
        latest_s = min(latest_s, min(next_word_starts) - next_word_guard_ms / 1000)
    if latest_s <= requested_s:
        return requested_s

    earliest_s = min(latest_s, requested_s + release_ms / 1000)
    search_end_s = min(latest_s, requested_s + search_ms / 1000)
    if search_end_s <= earliest_s:
        return earliest_s

    mono = np.max(np.abs(audio), axis=1) if audio.ndim == 2 else np.abs(audio)
    start = max(0, min(len(mono), round(earliest_s * sample_rate)))
    end = max(start, min(len(mono), round(search_end_s * sample_rate)))
    quiet_samples = max(1, round(min_quiet_ms * sample_rate / 1000))
    frame = max(1, round(sample_rate * 0.01))
    threshold = db_to_amp(quiet_threshold_dbfs)
    for position in range(start, max(start, end - quiet_samples + 1), frame):
        window = mono[position : position + quiet_samples]
        rms = float(np.sqrt(np.mean(window * window))) if len(window) else 0.0
        if rms <= threshold:
            return position / sample_rate
    return earliest_s


def _require_local_model(root: Path, value: str | Path, label: str) -> None:
    path = _resolve(root, Path(value))
    if not path.exists():
        raise PreflightError(f"{label} must point to a local model when offline=true: {value}")


def _preflight_offline_models(plan: ProductionPlan, config: AppConfig, root: Path) -> None:
    if not config.models.offline:
        return
    if config.models.voice_assets_dir is None:
        _require_local_model(root, config.models.tts_model, "TTS model")
    _require_local_model(root, config.models.aligner_model, "Aligner model")

    needs_sfx_generation = config.models.sfx_assets_dir is None and any(
        any(cue.source_file is None for cue in scene.sfx)
        or any(
            region.source.kind == "sfx" and region.source.mode == "generate"
            for region in scene.regions
        )
        for scene in plan.scenes
    )
    needs_selector = needs_sfx_generation and config.models.sfx_backend in {
        "moss_sfx_v2",
        "stable_audio_3",
    }
    if needs_sfx_generation:
        _require_local_model(root, config.models.sfx_model, "SFX model")
    if needs_selector:
        _require_local_model(root, config.models.audio_selector_model, "Audio selector model")

    needs_bgm_generation = config.models.bgm_assets_dir is None and any(
        scene.bgm
        and scene.bgm.source_file is None
        or any(
            region.source.kind == "music" and region.source.mode == "generate"
            for region in scene.regions
        )
        for scene in plan.scenes
    )
    if not needs_bgm_generation:
        return
    if config.models.bgm_backend == "stable_audio_3":
        _require_local_model(root, config.models.music_model, "Music model")
        _require_local_model(root, config.models.audio_selector_model, "Music selector model")
    elif config.models.bgm_backend == "inspiremusic":
        _require_local_model(root, config.models.inspiremusic_model, "InspireMusic model")


def _shift_words_for_insertions(
    words: list[WordTiming],
    insertions: list[tuple[float, int]],
) -> list[WordTiming]:
    for position, _ in insertions:
        for word in words:
            if word.start_s < position < word.end_s:
                raise PreflightError(
                    f"Source-audio insertion at {position:.3f}s falls inside word {word.word!r}"
                )
    shifted_words = []
    for word in words:
        start_shift = sum(
            duration / 1000 for position, duration in insertions if position <= word.start_s
        )
        end_shift = sum(
            duration / 1000 for position, duration in insertions if position < word.end_s
        )
        shifted_words.append(
            WordTiming(
                word=word.word,
                start_s=word.start_s + start_shift,
                end_s=word.end_s + end_shift,
            )
        )
    return shifted_words


def render_production(
    plan: ProductionPlan,
    output_dir: Path,
    config: AppConfig,
    root: Path,
) -> Path:
    output_dir = output_dir.resolve()
    jobs_dir = output_dir / "jobs"
    assets_dir = output_dir / "assets"
    workers = root / "workers"
    tts_python = _resolve(root, config.models.tts_python)
    sfx_python = _resolve(root, config.models.sfx_python)
    selector_python = _resolve(root, config.models.audio_selector_python)
    acestep_python = _resolve(root, config.models.acestep_python)
    music_python = _resolve(root, config.models.music_python)
    aligner_python = _resolve(root, config.models.aligner_python)
    generation_seed = plan.generation_seed if plan.generation_seed is not None else config.seed
    required = [(aligner_python, "Aligner Python")]
    if config.models.sfx_assets_dir is None:
        required.append((sfx_python, "SFX Python"))
    if config.models.bgm_assets_dir is None:
        if config.models.bgm_backend == "acestep":
            required.append((acestep_python, "ACE-Step Python"))
        else:
            required.append((music_python, "Music Python"))
    if config.models.bgm_assets_dir is None and config.models.music_identity_groups:
        required.append((acestep_python, "ACE-Step identity Python"))
    if config.models.voice_assets_dir is None:
        required.append((tts_python, "TTS Python"))
    if config.models.sfx_assets_dir is None and config.models.sfx_backend in {
        "moss_sfx_v2",
        "stable_audio_3",
    }:
        required.append((selector_python, "Audio selector Python"))
    for path, label in required:
        _require(path, label)
    _preflight_offline_models(plan, config, root)

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        transient=False,
    ) as progress:
        task_tts = progress.add_task("[cyan]Generating Voice...", total=1)
        task_align = progress.add_task("[cyan]Aligning Voice...", total=1)
        task_sfx = progress.add_task("[cyan]Generating SFX...", total=1)
        task_music = progress.add_task("[cyan]Generating Music...", total=1)
        task_mix = progress.add_task("[cyan]Mixing and Mastering...", total=1)

        tts_language = {
            "en": "English",
            "pt": "Portuguese",
            "es": "Spanish",
            "fr": "French",
            "de": "German",
            "it": "Italian",
        }.get(plan.language.split("-")[0], "Auto")

        narrator_reference_audio = plan.narrator_reference_audio
        narrator_reference_text = plan.narrator_reference_text
        if narrator_reference_audio is not None:
            narrator_reference_audio = _resolve(root, narrator_reference_audio)
            _require(narrator_reference_audio, "Narrator reference audio")
            digest = _hash_file_stream(narrator_reference_audio)
            if digest != plan.narrator_reference_sha256:
                raise PreflightError("Narrator reference SHA-256 does not match the plan")
        elif config.models.tts_reference_audio is not None:
            narrator_reference_audio = _resolve(root, config.models.tts_reference_audio)
            narrator_reference_text = config.models.tts_reference_text

        checked_speaker_references: set[Path] = set()
        for scene in plan.scenes:
            for beat in scene.performance_beats:
                if beat.speaker_reference_audio is None:
                    continue
                reference = _resolve(root, beat.speaker_reference_audio)
                if reference in checked_speaker_references:
                    continue
                _require(
                    reference, f"Speaker reference audio for {beat.speaker or 'unknown speaker'}"
                )
                if _hash_file_stream(reference) != beat.speaker_reference_sha256:
                    raise PreflightError(
                        f"Speaker reference SHA-256 does not match for {beat.speaker or 'speaker'}"
                    )
                checked_speaker_references.add(reference)

        voice_files: dict[str, Path] = {}
        voice_source_dir: Path | None = None
        voice_identity: dict | None = None
        if config.models.voice_assets_dir is not None:
            voice_source_dir = _resolve(root, config.models.voice_assets_dir)
            _require(voice_source_dir, "Approved voice directory")
            for scene in plan.scenes:
                approved = voice_source_dir / f"{scene.id}.wav"
                _require(approved, f"Approved voice for scene {scene.id}")
                voice_files[scene.id] = approved
            progress.update(task_tts, advance=1, description="[green]Voice Loaded (Cached)")
        else:
            tts_worker = {
                "voice_design": workers / "qwen_tts_worker.py",
                "voice_clone": workers / "qwen_voice_clone_worker.py",
                "custom_voice": workers / "qwen_custom_voice_worker.py",
                "voxcpm2": workers / "voxcpm2_worker.py",
            }[config.models.tts_backend]
            tts_payload = {
                "model": str(_resolve(root, Path(config.models.tts_model))),
                "attention": "sdpa",
                "language": tts_language,
                "narrator_persona": plan.narrator_persona,
                "voice_seed": plan.narrator_voice_seed,
                "target_f0_hz": plan.narrator_voice_pitch_hz,
                "lock_voice_identity": plan.narrator_voice_seed is not None,
                "takes_per_beat": config.models.tts_takes_per_beat,
                "batch_size": config.models.tts_batch_size,
                "seed": generation_seed,
                "output_dir": str(assets_dir / "voice"),
                "cfg_value": config.models.tts_cfg_value,
                "inference_steps": config.models.tts_inference_steps,
                "reference_audition_takes": config.models.tts_reference_audition_takes,
                "minimum_time_stretch": config.models.tts_min_time_stretch,
                "maximum_time_stretch": config.models.tts_max_time_stretch,
                "enable_time_stretch": config.models.tts_enable_time_stretch,
                "scenes": [
                    {
                        "id": scene.id,
                        "narration": scene.narration,
                        "direction": scene.delivery.direction,
                        "pace_wpm": scene.delivery.pace_wpm,
                        "emotion": scene.delivery.emotion.value,
                        "intensity": scene.delivery.intensity,
                        "performance_beats": [
                            {
                                **item.model_dump(mode="json"),
                                "speaker_reference_audio": str(item.speaker_reference_audio)
                                if item.speaker_reference_audio
                                else None,
                            }
                            for item in scene.performance_beats
                        ],
                        "pauses": [item.model_dump() for item in scene.pauses],
                    }
                    for scene in plan.scenes
                ],
            }
            if config.models.tts_backend == "voice_clone":
                if narrator_reference_audio is None or narrator_reference_text is None:
                    raise PreflightError(
                        "Voice clone requires tts_reference_audio and tts_reference_text"
                    )
                tts_payload.update(
                    {
                        "reference_audio": str(narrator_reference_audio),
                        "reference_text": narrator_reference_text,
                        "minimum_time_stretch": config.models.tts_min_time_stretch,
                        "maximum_time_stretch": config.models.tts_max_time_stretch,
                    }
                )
            elif config.models.tts_backend == "custom_voice":
                if not config.models.tts_speaker:
                    raise PreflightError("Custom voice requires tts_speaker")
                tts_payload["speaker"] = config.models.tts_speaker
            elif config.models.tts_backend == "voxcpm2":
                if narrator_reference_audio is not None:
                    tts_payload["reference_audio"] = str(narrator_reference_audio)
                    tts_payload["reference_text"] = narrator_reference_text
            tts_result = run_worker(
                tts_python,
                tts_worker,
                tts_payload,
                jobs_dir / "tts.json",
                offline=config.models.offline,
                timeout_s=config.models.worker_timeout_s,
            )
            voice_identity = tts_result.get("voice_identity")
            raw_voice = {item["scene_id"]: Path(item["path"]) for item in tts_result["outputs"]}
            for scene in plan.scenes:
                processed = assets_dir / "voice" / f"{scene.id}.wav"
                process_voice_ffmpeg(
                    raw_voice[scene.id],
                    processed,
                    config.ffmpeg,
                    config.audio.ffmpeg_timeout_s,
                )
                voice_files[scene.id] = processed

            progress.update(task_tts, advance=1, description="[green]Voice Generated")

        alignment = run_worker(
            aligner_python,
            workers / "faster_whisper_worker.py",
            {
                "model": str(_resolve(root, Path(config.models.aligner_model))),
                "language": plan.language.split("-")[0],
                "items": [
                    {"scene_id": scene.id, "path": str(voice_files[scene.id])}
                    for scene in plan.scenes
                ],
            },
            jobs_dir / "alignment.json",
            offline=config.models.offline,
            timeout_s=config.models.worker_timeout_s,
        )
        words_by_scene = {
            item["scene_id"]: [WordTiming.model_validate(word) for word in item["words"]]
            for item in alignment["outputs"]
        }

        progress.update(task_align, advance=1, description="[green]Voice Aligned")

        narration_wer_by_scene = _narration_wer_by_scene(plan, words_by_scene)
        worst_scene_id, worst_scene_wer = max(
            narration_wer_by_scene.items(), key=lambda item: item[1]
        )
        if worst_scene_wer > 0.12:
            raise RuntimeError(
                f"Narration QC failed in scene {worst_scene_id!r}: WER "
                f"{worst_scene_wer:.1%} exceeds 12% limit. Regenerate the voice or "
                "review pronunciations, abbreviations, and unexpected trailing speech."
            )

        full_reference = " ".join(scene.narration for scene in plan.scenes)
        full_hypothesis = [word.word for scene in plan.scenes for word in words_by_scene[scene.id]]
        narration_wer = word_error_rate(full_reference, full_hypothesis)
        if narration_wer > 0.12:
            raise RuntimeError(
                f"Narration QC failed: WER {narration_wer:.1%} exceeds 12% limit. "
                "Regenerate the voice or review pronunciations and abbreviations."
            )

        archive_files: dict[str, Path] = {}
        for scene in plan.scenes:
            for clip in scene.archival_clips:
                source = _resolve(root, clip.local_file)
                _require(source, f"Source clip {clip.id}")
                digest = _hash_file_stream(source)
                if digest != clip.sha256:
                    raise PreflightError(
                        f"SHA-256 of archival clip {clip.id} does not match the plan"
                    )
                archive_files[clip.id] = source

        inserted_pause_total_s = 0.0
        inserted_archive_total_s = 0.0
        archive_insertions: dict[tuple[str, str], float] = {}
        spotted_voice: dict[str, Path] = {}
        for scene in plan.scenes:
            insertions = []
            blocking_clips = [clip for clip in scene.archival_clips if clip.placement == "blocking"]
            if not blocking_clips:
                spotted_voice[scene.id] = voice_files[scene.id]
                continue
            # Never splice synthesized narration at a raw ASR word boundary. Aligner
            # word ends can land inside a release consonant, breath or room tail;
            # blocking archive insertions therefore snap forward to a quiet point.
            audio = load_audio(voice_files[scene.id], config.audio.sample_rate)
            for clip in blocking_clips:
                duration_ms = round(sf.info(archive_files[clip.id]).duration * 1000)
                pause_ms = clip.pre_roll_ms + duration_ms + clip.post_roll_ms
                requested_position = _archive_insertion_position(words_by_scene[scene.id], clip)
                insertion_position = _safe_archive_insertion_position(
                    audio,
                    config.audio.sample_rate,
                    words_by_scene[scene.id],
                    requested_position,
                    release_ms=config.audio.archive_split_release_ms,
                    search_ms=config.audio.archive_split_search_ms,
                    min_quiet_ms=config.audio.archive_split_min_quiet_ms,
                    quiet_threshold_dbfs=config.audio.archive_split_quiet_threshold_dbfs,
                    next_word_guard_ms=config.audio.archive_split_next_word_guard_ms,
                )
                insertions.append((insertion_position, pause_ms))
                archive_insertions[(scene.id, clip.id)] = insertion_position
                inserted_archive_total_s += pause_ms / 1000
            destination = assets_dir / "voice_spotted" / f"{scene.id}.wav"
            write_audio(
                destination,
                insert_silences(
                    audio,
                    config.audio.sample_rate,
                    insertions,
                    microfade_ms=config.audio.archive_splice_microfade_ms,
                ),
                config.audio.sample_rate,
            )
            spotted_voice[scene.id] = destination
            inserted_pause_total_s += sum(duration for _, duration in insertions) / 1000
            words_by_scene[scene.id] = _shift_words_for_insertions(
                words_by_scene[scene.id], insertions
            )
        voice_files = spotted_voice

        scene_timings: list[SceneTiming] = []
        cursor = 0.0
        for scene in plan.scenes:
            duration = sf.info(voice_files[scene.id]).duration
            voice_start = cursor + (scene.pre_silence_ms + scene.music_lead_in_ms) / 1000
            scene_timings.append(
                SceneTiming(
                    scene_id=scene.id,
                    start_s=voice_start,
                    end_s=voice_start + duration,
                    voice_file=voice_files[scene.id],
                    words=words_by_scene[scene.id],
                )
            )
            cursor = voice_start + duration + scene.gap_after_ms / 1000

        timing_by_id = {item.scene_id: item for item in scene_timings}
        region_layout = resolve_region_layout(plan, scene_timings)
        resolved_markers = region_layout.markers
        region_durations = {
            window.region.id: window.end_s - window.start_s for window in region_layout.windows
        }

        all_cues = [cue for scene in plan.scenes for cue in scene.sfx]
        sfx_files: dict[str, Path] = {}
        for cue in all_cues:
            if cue.source_file is None:
                continue
            source = _resolve(root, cue.source_file)
            _require(source, f"Fixed SFX {cue.id}")
            digest = _hash_file_stream(source)
            if digest != cue.source_sha256:
                raise PreflightError(f"SHA-256 does not match fixed SFX {cue.id}")
            sfx_files[cue.id] = source
        for scene in plan.scenes:
            for region in scene.regions:
                if region.source.kind != "sfx" or region.source.mode != "file":
                    continue
                source_file = region.source.source_file
                if source_file is None:
                    raise PreflightError(f"Fixed SFX region {region.id} has no source file")
                source = _resolve(root, source_file)
                _require(source, f"Fixed SFX region {region.id}")
                digest = _hash_file_stream(source)
                if digest != region.source.source_sha256:
                    raise PreflightError(f"SHA-256 mismatch for SFX region {region.id}")
                sfx_files[region.id] = source
        sfx_items = [
            {
                "id": cue.id,
                "prompt": (
                    f"TrackType: SFX. {cue.prompt}. Perspective: {cue.perspective}. "
                    "Natural production recording, precise transient, realistic room or exterior tail, "
                    "isolated source, no music, no speech."
                ),
                "negative_prompt": cue.negative_prompt or "music, speech, vocals, narration",
                "duration_s": cue.duration_s,
                "seed": (
                    cue.generation_seed
                    if cue.generation_seed is not None
                    else derive_seed(generation_seed, "sfx", cue.id)
                ),
                "steps": config.models.sfx_steps,
                "cfg_scale": config.models.sfx_cfg_scale,
                "sigma_shift": config.models.sfx_sigma_shift,
                "takes": (
                    config.models.sfx_hero_takes
                    if cue.role == "hero"
                    else config.models.sfx_other_takes
                ),
            }
            for cue in all_cues
            if cue.source_file is None
        ]
        for scene in plan.scenes:
            for region in scene.regions:
                if region.source.kind != "sfx" or region.source.mode != "generate":
                    continue
                span_duration = region_durations[region.id]
                duration = (
                    region.source.generation_duration_s if region.fit == "loop" else span_duration
                )
                sfx_items.append(
                    {
                        "id": region.id,
                        "prompt": (
                            f"TrackType: SFX. {region.source.prompt}. "
                            f"Perspective: {region.source.perspective}. "
                            "Natural production recording, no music, no speech."
                        ),
                        "negative_prompt": region.source.negative_prompt,
                        "duration_s": duration,
                        "seed": (
                            region.source.generation_seed
                            if region.source.generation_seed is not None
                            else derive_seed(generation_seed, "sfx-region", region.id)
                        ),
                        "steps": config.models.sfx_steps,
                        "cfg_scale": config.models.sfx_cfg_scale,
                        "sigma_shift": config.models.sfx_sigma_shift,
                        "takes": config.models.sfx_other_takes,
                    }
                )
        rejected_sfx: list[str] = []
        if sfx_items and config.models.sfx_assets_dir is not None:
            approved_dir = _resolve(root, config.models.sfx_assets_dir)
            _require(approved_dir, "Approved SFX directory")
            for item in sfx_items:
                approved = approved_dir / f"{item['id']}.wav"
                _require(approved, f"Approved SFX {item['id']}")
                sfx_files[item["id"]] = approved
        elif sfx_items:
            sfx_worker = {
                "tangoflux": workers / "tangoflux_worker.py",
                "stable_audio_3": workers / "stable_audio3_worker.py",
                "moss_sfx_v2": workers / "moss_sfx_v2_worker.py",
            }[config.models.sfx_backend]
            sfx_job_base = {
                "model": config.models.sfx_model,
                "local_files_only": config.models.offline,
                "output_dir": str(
                    assets_dir
                    / (
                        "sfx_generated"
                        if config.models.sfx_backend in {"moss_sfx_v2", "stable_audio_3"}
                        else "sfx"
                    )
                ),
            }
            if config.models.sfx_backend == "moss_sfx_v2":
                batches: list[list[dict]] = []
                batch: list[dict] = []
                take_count = 0
                for item in sfx_items:
                    item_takes = int(item["takes"])
                    if batch and take_count + item_takes > 6:
                        batches.append(batch)
                        batch = []
                        take_count = 0
                    batch.append(item)
                    take_count += item_takes
                if batch:
                    batches.append(batch)
                generated_outputs = []
                for batch_index, batch_items in enumerate(batches, start=1):
                    batch_result = run_worker(
                        sfx_python,
                        sfx_worker,
                        {**sfx_job_base, "items": batch_items},
                        jobs_dir / f"sfx-{batch_index:02d}.json",
                        offline=config.models.offline,
                        timeout_s=config.models.worker_timeout_s,
                    )
                    generated_outputs.extend(batch_result["outputs"])
                result = {"outputs": generated_outputs}
            else:
                result = run_worker(
                    sfx_python,
                    sfx_worker,
                    {**sfx_job_base, "items": sfx_items},
                    jobs_dir / "sfx.json",
                    offline=config.models.offline,
                    timeout_s=config.models.worker_timeout_s,
                )
            if config.models.sfx_backend in {"moss_sfx_v2", "stable_audio_3"}:
                selection = run_worker(
                    selector_python,
                    workers / "clap_audio_selector.py",
                    {
                        "model": config.models.audio_selector_model,
                        "local_files_only": config.models.offline,
                        "minimum_semantic_similarity": config.models.sfx_min_semantic_score,
                        "minimum_semantic_margin": config.models.sfx_min_semantic_margin,
                        "defect_labels": [
                            "reversed audio playing backwards",
                            "static glitch and digital noise",
                            "warped tape and broken sound",
                            "random incoherent sound",
                            "music or human speech contaminating a sound effect",
                            "fantasy magic spell or mana sound effect",
                            "shimmering chime and synthetic energy",
                            "synthetic whoosh riser or transition sweep",
                            "tonal synthesizer drone or ambient music pad",
                            "digital video game sound effect",
                        ],
                        "output_dir": str(assets_dir / "sfx"),
                        "items": result["outputs"],
                    },
                    jobs_dir / "sfx_selection.json",
                    offline=config.models.offline,
                    timeout_s=config.models.worker_timeout_s,
                )
                sfx_files.update(
                    {
                        item["id"]: Path(item["path"])
                        for item in selection["outputs"]
                        if item["accepted"]
                    }
                )
                rejected_sfx = [item["id"] for item in selection["outputs"] if not item["accepted"]]
            else:
                sfx_files.update({item["id"]: Path(item["path"]) for item in result["outputs"]})

        progress.update(task_sfx, advance=1, description="[green]SFX Generated")

        _require_sfx_assets(all_cues, sfx_files, rejected_sfx)

        resolved_sfx = []
        for scene in plan.scenes:
            timing = timing_by_id[scene.id]
            for cue in scene.sfx:
                resolved_start = _resolve_sfx_start(scene, timing, cue)
                resolved_sfx.append(
                    ResolvedSfx(
                        cue_id=cue.id,
                        scene_id=scene.id,
                        start_s=resolved_start,
                        file=sfx_files[cue.id],
                        gain_db=cue.gain_db,
                        pan=cue.pan,
                        pan_to=cue.pan_to,
                        lfo_freq=cue.lfo_freq,
                        lfo_depth=cue.lfo_depth,
                        lfo_type=cue.lfo_type,
                        effect=cue.effect,
                        automation_duration_s=cue.automation_duration_s,
                        gain_to_db=cue.gain_to_db,
                        reverb=cue.reverb,
                        role=cue.role,
                        width=cue.width,
                    )
                )

        resolved_archives = []
        archival_ledger = []
        for scene in plan.scenes:
            timing = timing_by_id[scene.id]
            for clip in scene.archival_clips:
                relative = archive_insertions.get(
                    (scene.id, clip.id), resolve_anchor_end(timing.words, clip.anchor)
                )
                resolved_archives.append(
                    ResolvedArchive(
                        clip_id=clip.id,
                        scene_id=scene.id,
                        start_s=timing.start_s + relative + clip.pre_roll_ms / 1000,
                        file=archive_files[clip.id],
                        gain_db=clip.gain_db,
                        speaker=clip.speaker,
                        source_url=clip.source_url,
                        effect=clip.effect,
                        reverb=clip.reverb,
                    )
                )
                archival_ledger.append(clip.model_dump(mode="json"))

        bgm_items = []
        bgm_files: dict[str, Path] = {}
        for scene in plan.scenes:
            if not scene.bgm:
                continue
            if scene.bgm.source_file is not None:
                source = _resolve(root, scene.bgm.source_file)
                _require(source, f"Fixed BGM {scene.id}")
                digest = _hash_file_stream(source)
                if digest != scene.bgm.source_sha256:
                    raise PreflightError(f"SHA-256 does not match fixed BGM {scene.id}")
                bgm_files[scene.id] = source
                continue
            timing = timing_by_id[scene.id]
            bgm_items.append(
                {
                    "id": scene.id,
                    "prompt": (
                        f"{scene.bgm.prompt}. Instrumental underscore for spoken-word media, "
                        f"intensity {scene.bgm.intensity:.2f} out of 1. "
                        "Full-bandwidth professional mix with controlled sub-bass, articulate low-mids, "
                        "clear 2 to 6 kHz texture and subtle air. Sparse arrangement, no vocals, "
                        "no spoken words, no trailer booms."
                    ),
                    "negative_prompt": scene.bgm.negative_prompt,
                    "continuity_group": scene.bgm.continuity_group,
                    "duration_s": max(
                        10,
                        (
                            scene.music_lead_in_ms / 1000
                            if scene.bgm.stop_before_narration
                            else (
                                scene.music_lead_in_ms / 1000
                                + timing.end_s
                                - timing.start_s
                                + (
                                    scene.bgm.post_narration_ms / 1000
                                    if scene.bgm.post_narration_ms is not None
                                    else scene.gap_after_ms / 1000 + 0.75
                                )
                            )
                        )
                        + config.audio.music_natural_end_tail_ms / 1000,
                    ),
                    "bpm": scene.bgm.bpm,
                    "key": scene.bgm.key,
                    "seed": (
                        scene.bgm.generation_seed
                        if scene.bgm.generation_seed is not None
                        else derive_seed(
                            generation_seed,
                            "music",
                            scene.bgm.continuity_group,
                        )
                    ),
                    "steps": config.models.acestep_steps,
                    "guidance_scale": config.models.acestep_guidance_scale,
                    "shift": config.models.acestep_shift,
                }
            )
        for scene in plan.scenes:
            for region in scene.regions:
                if region.source.kind != "music":
                    continue
                if region.source.mode == "file":
                    source_file = region.source.source_file
                    if source_file is None:
                        raise PreflightError(f"Fixed music region {region.id} has no source file")
                    source = _resolve(root, source_file)
                    _require(source, f"Fixed music region {region.id}")
                    digest = _hash_file_stream(source)
                    if digest != region.source.source_sha256:
                        raise PreflightError(f"SHA-256 mismatch for music region {region.id}")
                    bgm_files[region.id] = source
                    continue
                span_duration = region_durations[region.id]
                duration = (
                    region.source.generation_duration_s
                    if region.fit == "loop" and region.source.generation_duration_s
                    else span_duration
                )
                bgm_items.append(
                    {
                        "id": region.id,
                        "prompt": (
                            f"{region.source.prompt}. Instrumental underscore for "
                            "spoken-word media, no vocals or speech. End with a "
                            "natural decay suitable for an editorial transition."
                        ),
                        "negative_prompt": region.source.negative_prompt,
                        "continuity_group": region.id,
                        "duration_s": max(
                            1,
                            duration + config.audio.music_natural_end_tail_ms / 1000,
                        ),
                        "bpm": region.source.bpm,
                        "key": region.source.key,
                        "seed": (
                            region.source.generation_seed
                            if region.source.generation_seed is not None
                            else derive_seed(generation_seed, "music-region", region.id)
                        ),
                        "steps": config.models.acestep_steps,
                        "guidance_scale": config.models.acestep_guidance_scale,
                        "shift": config.models.acestep_shift,
                    }
                )
        if bgm_items and config.models.bgm_assets_dir is not None:
            approved_dir = _resolve(root, config.models.bgm_assets_dir)
            _require(approved_dir, "Approved BGM directory")
            for item in bgm_items:
                approved = approved_dir / f"{item['id']}.wav"
                _require(approved, f"Approved BGM {item['id']}")
                bgm_files[item["id"]] = approved
        elif bgm_items:
            if config.models.bgm_backend == "inspiremusic":
                identity_items = [
                    item
                    for item in bgm_items
                    if item["continuity_group"] in config.models.music_identity_groups
                ]
                underscore_items = [
                    item
                    for item in bgm_items
                    if item["continuity_group"] not in config.models.music_identity_groups
                ]
                if identity_items:
                    acestep_root = _resolve(root, config.models.acestep_root)
                    _require(acestep_root, "ACE-Step")
                    identity_result = run_worker(
                        acestep_python,
                        workers / "acestep_worker.py",
                        {
                            "project_root": str(acestep_root),
                            "model": config.models.acestep_model,
                            "lm_model": config.models.acestep_lm,
                            "backend": "pt",
                            "group_render": True,
                            "takes_per_group": config.models.acestep_takes_per_group,
                            "guidance_scale": config.models.acestep_guidance_scale,
                            "shift": config.models.acestep_shift,
                            "offload_to_cpu": config.models.acestep_offload_to_cpu,
                            "offload_dit_to_cpu": (config.models.acestep_offload_dit_to_cpu),
                            "output_dir": str(assets_dir / "music_identity"),
                            "items": identity_items,
                        },
                        jobs_dir / "music_identity.json",
                        cwd=acestep_root,
                        offline=config.models.offline,
                        timeout_s=config.models.worker_timeout_s,
                    )
                    bgm_files.update(
                        {item["id"]: Path(item["path"]) for item in identity_result["outputs"]}
                    )
                if underscore_items:
                    inspire_root = _resolve(root, config.models.inspiremusic_root)
                    _require(inspire_root, "InspireMusic")
                    underscore_result = run_worker(
                        music_python,
                        workers / "inspiremusic_worker.py",
                        {
                            "project_root": str(inspire_root),
                            "model": str(_resolve(root, config.models.inspiremusic_model)),
                            "takes_per_group": (config.models.inspiremusic_takes_per_group),
                            "max_generation_duration_s": (
                                config.models.inspiremusic_max_generation_s
                            ),
                            "output_dir": str(assets_dir / "bgm"),
                            "items": underscore_items,
                        },
                        jobs_dir / "bgm.json",
                        cwd=inspire_root,
                        offline=config.models.offline,
                        timeout_s=config.models.worker_timeout_s,
                    )
                    bgm_files.update(
                        {item["id"]: Path(item["path"]) for item in underscore_result["outputs"]}
                    )
            elif config.models.bgm_backend == "acestep":
                acestep_root = _resolve(root, config.models.acestep_root)
                _require(acestep_root, "ACE-Step")
                result = run_worker(
                    acestep_python,
                    workers / "acestep_worker.py",
                    {
                        "project_root": str(acestep_root),
                        "model": config.models.acestep_model,
                        "lm_model": config.models.acestep_lm,
                        "backend": "pt",
                        "group_render": config.models.acestep_group_render,
                        "takes_per_group": config.models.acestep_takes_per_group,
                        "guidance_scale": config.models.acestep_guidance_scale,
                        "shift": config.models.acestep_shift,
                        "offload_to_cpu": config.models.acestep_offload_to_cpu,
                        "offload_dit_to_cpu": (config.models.acestep_offload_dit_to_cpu),
                        "output_dir": str(assets_dir / "bgm"),
                        "items": bgm_items,
                    },
                    jobs_dir / "bgm.json",
                    cwd=acestep_root,
                    offline=config.models.offline,
                    timeout_s=config.models.worker_timeout_s,
                )
                bgm_files.update({item["id"]: Path(item["path"]) for item in result["outputs"]})
            else:
                music_items = [
                    {
                        **item,
                        "prompt": (
                            f"{item['prompt']} End with a natural musical decay or cadence "
                            "suitable for an editorial transition."
                        ),
                        "steps": config.models.music_steps,
                        "cfg_scale": config.models.music_cfg_scale,
                        "takes": config.models.music_takes_per_group,
                    }
                    for item in bgm_items
                ]
                generated = run_worker(
                    music_python,
                    workers / "stable_audio3_worker.py",
                    {
                        "model": config.models.music_model,
                        "local_files_only": config.models.offline,
                        "output_dir": str(assets_dir / "bgm_generated"),
                        "items": music_items,
                    },
                    jobs_dir / "bgm_generation.json",
                    offline=config.models.offline,
                    timeout_s=config.models.worker_timeout_s,
                )
                selected = run_worker(
                    selector_python,
                    workers / "clap_audio_selector.py",
                    {
                        "model": config.models.audio_selector_model,
                        "local_files_only": config.models.offline,
                        "minimum_semantic_similarity": 0.15,
                        "minimum_semantic_margin": config.models.music_min_semantic_margin,
                        "defect_labels": [
                            "reversed audio playing backwards",
                            "static glitch and digital noise",
                            "warped tape and broken sound",
                            "random incoherent sound",
                            "carnival fairground circus music",
                            "Portuguese fado folk music",
                            "whimsical video game simulation music",
                            "catchy song with a prominent lead melody",
                        ],
                        "output_dir": str(assets_dir / "bgm"),
                        "items": generated["outputs"],
                    },
                    jobs_dir / "bgm_selection.json",
                    offline=config.models.offline,
                    timeout_s=config.models.worker_timeout_s,
                )
                bgm_files.update(
                    {
                        item["id"]: Path(item["path"])
                        for item in selected["outputs"]
                        if item["accepted"]
                    }
                )

        progress.update(task_music, advance=1, description="[green]Music Generated")

        _require_bgm_assets(bgm_items, bgm_files)

        resolved_regions: list[ResolvedAudioRegion] = []
        for window in region_layout.windows:
            region = window.region
            source_file = (
                bgm_files.get(region.id)
                if region.source.kind == "music"
                else sfx_files.get(region.id)
            )
            if source_file is None:
                raise RuntimeError(f"No rendered asset for region {region.id!r}")
            resolved_regions.append(
                ResolvedAudioRegion(
                    id=region.id,
                    scene_id=window.scene_id,
                    kind=region.source.kind,
                    start_s=window.start_s,
                    end_s=window.end_s,
                    file=source_file,
                    fit=region.fit,
                    gain_db=region.gain_db,
                    fade_in_ms=window.fade_in_ms,
                    fade_out_ms=window.fade_out_ms,
                    fade_curve=window.fade_curve,
                    pan=region.pan,
                    width=region.width,
                    brightness=region.source.brightness,
                    role=region.role,
                    duck_reduction_db=region.duck_reduction_db,
                    duck_attack_ms=region.duck_attack_ms,
                    duck_release_ms=region.duck_release_ms,
                    effect=region.effect,
                    lfo_freq=region.lfo_freq,
                    lfo_depth=region.lfo_depth,
                    lfo_type=region.lfo_type,
                    reverb=region.reverb,
                    pan_to=region.pan_to,
                    gain_to_db=region.gain_to_db,
                    automation_duration_s=(
                        region.automation_duration_ms / 1000
                        if region.automation_duration_ms is not None
                        else None
                    ),
                )
            )

        timeline_duration = cursor
        if scene_timings:
            timeline_duration = max(timeline_duration, scene_timings[-1].end_s + 0.75)
        for cue in resolved_sfx:
            timeline_duration = max(timeline_duration, cue.start_s + sf.info(cue.file).duration)
        for clip in resolved_archives:
            timeline_duration = max(timeline_duration, clip.start_s + sf.info(clip.file).duration)
        for region in resolved_regions:
            timeline_duration = max(timeline_duration, region.end_s)
        timeline = Timeline(
            sample_rate=config.audio.sample_rate,
            duration_s=max(timeline_duration, 0.01),
            scenes=scene_timings,
            sfx=resolved_sfx,
            archival_clips=resolved_archives,
            markers=resolved_markers,
            regions=resolved_regions,
        )
        (output_dir / "timeline.json").write_text(
            timeline.model_dump_json(indent=2), encoding="utf-8"
        )
        (output_dir / "plan.json").write_text(plan.model_dump_json(indent=2), encoding="utf-8")
        (output_dir / "archival-sources.json").write_text(
            json.dumps(archival_ledger, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        master = mix_and_master(plan, timeline, bgm_files, output_dir, config)

        progress.update(task_mix, advance=1, description="[green]Mixed and Mastered")

        loudness = analyze_loudness(master, config.ffmpeg, config.audio.ffmpeg_timeout_s)
        loudness_tolerance = 1.0 if timeline.duration_s < 60 else 0.5
        if abs(loudness["integrated_lufs"] - config.audio.target_lufs) > loudness_tolerance:
            raise RuntimeError(
                f"Loudness QC failed: {loudness['integrated_lufs']:.2f} LUFS "
                f"(target {config.audio.target_lufs:.2f})"
            )
        if loudness["true_peak_dbtp"] > config.audio.true_peak_dbtp + 0.1:
            raise RuntimeError(f"True peak QC failed: {loudness['true_peak_dbtp']:.2f} dBTP")
        manifest = {
            "master": str(master),
            "sample_rate": config.audio.sample_rate,
            "target_lufs": config.audio.target_lufs,
            "true_peak_dbtp": config.audio.true_peak_dbtp,
            "offline_runtime": config.models.offline,
            "generation_seed": generation_seed,
            "asset_seeds": {
                "sfx": [{"id": item["id"], "seed": item["seed"]} for item in sfx_items],
                "music": [{"id": item["id"], "seed": item["seed"]} for item in bgm_items],
            },
            "voice_assets_reused": str(voice_source_dir) if voice_source_dir else None,
            "voice_identity": voice_identity,
            "inserted_editorial_pause_s": inserted_pause_total_s,
            "inserted_archival_pause_s": inserted_archive_total_s,
            "archival_clip_count": len(resolved_archives),
            "rejected_sfx": rejected_sfx,
            "quality_control": {
                "narration_wer": narration_wer,
                "narration_wer_by_scene": narration_wer_by_scene,
                "max_narration_wer": 0.12,
                **loudness,
            },
            "models": config.models.model_dump(mode="json"),
        }
        (output_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        export_subtitles(output_dir / "timeline.json", output_dir)
        write_quality_report(output_dir)
        return master
