from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, resample, sosfilt

from .audio import (
    apply_effect,
    apply_gain_automation,
    apply_lfo_gain,
    apply_reverb,
    db_to_amp,
    fit_music_to_slot,
    load_audio,
    loop_with_crossfade,
    master_ffmpeg,
    overlay,
    pan_stereo,
    pan_stereo_automated,
    region_duck_envelope,
    voice_duck_envelope,
    write_audio,
)
from .config import AppConfig
from .models import ProductionPlan, Timeline


def _active_rms(audio: np.ndarray) -> float:
    mono = np.max(np.abs(audio), axis=1)
    active = mono[mono > db_to_amp(-50)]
    if not len(active):
        return 0
    return float(np.sqrt(np.mean(active * active)))


def _normalize_voice(audio: np.ndarray, target_dbfs: float) -> np.ndarray:
    rms = _active_rms(audio)
    if rms == 0:
        return audio
    gain = min(db_to_amp(target_dbfs) / rms, db_to_amp(12))
    peak = float(np.max(np.abs(audio))) * gain
    if peak > db_to_amp(-2):
        gain *= db_to_amp(-2) / peak
    return audio * gain


def _set_active_rms(audio: np.ndarray, target_dbfs: float) -> np.ndarray:
    rms = _active_rms(audio)
    if rms == 0:
        return audio
    gain = min(db_to_amp(target_dbfs) / rms, db_to_amp(24))
    peak = float(np.max(np.abs(audio))) * gain
    if peak > db_to_amp(-1):
        gain *= db_to_amp(-1) / peak
    return audio * gain


def _set_peak(audio: np.ndarray, target_dbfs: float) -> np.ndarray:
    peak = float(np.max(np.abs(audio)))
    if peak == 0:
        return audio
    return audio * (db_to_amp(target_dbfs) / peak)


def _peak_cap(audio: np.ndarray, target_dbfs: float = -2) -> np.ndarray:
    peak = float(np.max(np.abs(audio)))
    ceiling = db_to_amp(target_dbfs)
    if peak > ceiling:
        return audio * (ceiling / peak)
    return audio


def _stereo_width(audio: np.ndarray, width: float) -> np.ndarray:
    mid = (audio[:, 0] + audio[:, 1]) * 0.5
    side = (audio[:, 0] - audio[:, 1]) * 0.5 * width
    output = np.column_stack((mid + side, mid - side)).astype(np.float32)
    return _peak_cap(output)


def _limit_side(audio: np.ndarray, maximum_side_db: float) -> np.ndarray:
    mid = (audio[:, 0] + audio[:, 1]) * 0.5
    side = (audio[:, 0] - audio[:, 1]) * 0.5
    mid_rms = float(np.sqrt(np.mean(mid * mid)))
    side_rms = float(np.sqrt(np.mean(side * side)))
    maximum_side_rms = mid_rms * db_to_amp(maximum_side_db)
    if mid_rms <= 1e-9:
        return np.column_stack((mid, mid)).astype(np.float32)
    if side_rms <= maximum_side_rms or side_rms <= 1e-9:
        return audio
    side *= maximum_side_rms / side_rms
    return np.column_stack((mid + side, mid - side)).astype(np.float32)


def _ensure_side(
    audio: np.ndarray,
    sample_rate: int,
    minimum_side_db: float,
    delay_ms: float = 13,
) -> np.ndarray:
    mid = (audio[:, 0] + audio[:, 1]) * 0.5
    side = (audio[:, 0] - audio[:, 1]) * 0.5
    mid_rms = float(np.sqrt(np.mean(mid * mid)))
    side_rms = float(np.sqrt(np.mean(side * side)))
    target_side_rms = mid_rms * db_to_amp(minimum_side_db)
    if mid_rms <= 1e-9 or side_rms >= target_side_rms:
        return audio
    delay = max(1, round(sample_rate * delay_ms / 1000))
    delayed = np.zeros_like(mid)
    delayed[delay:] = mid[:-delay]
    synthetic = delayed - mid
    highpass = butter(2, 180, btype="highpass", fs=sample_rate, output="sos")
    synthetic = np.asarray(sosfilt(highpass, synthetic))
    synthetic_rms = float(np.sqrt(np.mean(synthetic * synthetic)))
    if synthetic_rms <= 1e-9:
        return audio
    required = np.sqrt(max(target_side_rms**2 - side_rms**2, 0))
    side = side + synthetic * (required / synthetic_rms)
    output = np.column_stack((mid + side, mid - side)).astype(np.float32)
    return _peak_cap(output)


def _peaking_sos(sample_rate: int, frequency: float, q: float, gain_db: float) -> np.ndarray:
    amplitude = 10 ** (gain_db / 40)
    omega = 2 * np.pi * frequency / sample_rate
    alpha = np.sin(omega) / (2 * q)
    cosine = np.cos(omega)
    b0 = 1 + alpha * amplitude
    b1 = -2 * cosine
    b2 = 1 - alpha * amplitude
    a0 = 1 + alpha / amplitude
    a1 = -2 * cosine
    a2 = 1 - alpha / amplitude
    return np.asarray([[b0 / a0, b1 / a0, b2 / a0, 1, a1 / a0, a2 / a0]])


def _prepare_bgm(
    audio: np.ndarray,
    sample_rate: int,
    highpass_hz: float,
    bass_cut_db: float,
    presence_db: float,
    brightness: float,
    width: float,
    maximum_side_db: float,
) -> np.ndarray:
    highpass = butter(2, highpass_hz, btype="highpass", fs=sample_rate, output="sos")
    output = sosfilt(highpass, audio, axis=0)
    output = sosfilt(_peaking_sos(sample_rate, 110, 0.75, bass_cut_db), output, axis=0)
    presence_gain = presence_db * (0.55 + 0.9 * brightness)
    output = sosfilt(_peaking_sos(sample_rate, 3500, 0.8, presence_gain), output, axis=0)
    output = _stereo_width(np.asarray(output, dtype=np.float32), width)
    # Delayed, polarity-opposed pseudo-stereo creates comb filtering on sustained
    # music and makes mono generations sound phasey or reversed. Preserve only
    # genuine stereo information; a mono underscore should remain centred.
    return _limit_side(output, maximum_side_db)


def _fade(audio: np.ndarray, sample_rate: int, fade_in_s: float, fade_out_s: float) -> None:
    fade_in = min(len(audio), int(fade_in_s * sample_rate))
    fade_out = min(len(audio), int(fade_out_s * sample_rate))
    if fade_in:
        audio[:fade_in] *= np.linspace(0, 1, fade_in, dtype=np.float32)[:, None]
    if fade_out:
        audio[-fade_out:] *= np.linspace(1, 0, fade_out, dtype=np.float32)[:, None]


def _curve(size: int, name: str) -> np.ndarray:
    values = np.linspace(0, 1, size, dtype=np.float32)
    if name == "linear":
        return values
    if name == "equal_power":
        return np.sin(values * np.pi / 2).astype(np.float32)
    if name == "s_curve":
        return values * values * (3 - 2 * values)
    raise ValueError(f"Unknown fade curve {name!r}")


def _region_audio(
    path: Path,
    sample_rate: int,
    samples: int,
    fit: str,
    *,
    natural_music_end: bool = False,
    loop_crossfade: int | None = None,
    end_tail: int | None = None,
    end_crossfade: int | None = None,
) -> np.ndarray:
    source = load_audio(path, sample_rate)
    if fit == "loop":
        if natural_music_end:
            return fit_music_to_slot(
                source,
                samples,
                loop_crossfade=loop_crossfade or int(sample_rate * 1.5),
                end_tail=end_tail or int(sample_rate * 3.5),
                end_crossfade=end_crossfade or int(sample_rate * 1.2),
            )
        return loop_with_crossfade(source, samples, loop_crossfade or int(sample_rate * 1.5))
    if fit == "trim":
        if len(source) < samples:
            raise ValueError(
                f"Region source {path} is shorter than its trim range; use loop or stretch"
            )
        return source[:samples].copy()
    if fit == "stretch":
        return np.asarray(resample(source, samples, axis=0), dtype=np.float32)
    raise ValueError(f"Unknown region fit {fit!r}")


def _region_fade(
    audio: np.ndarray,
    sample_rate: int,
    fade_in_ms: int,
    fade_out_ms: int,
    curve: str,
) -> None:
    fade_in = min(len(audio), round(sample_rate * fade_in_ms / 1000))
    fade_out = min(len(audio), round(sample_rate * fade_out_ms / 1000))
    if fade_in:
        audio[:fade_in] *= _curve(fade_in, curve)[:, None]
    if fade_out:
        audio[-fade_out:] *= _curve(fade_out, curve)[::-1, None]


def mix_and_master(
    plan: ProductionPlan,
    timeline: Timeline,
    bgm_files: dict[str, Path],
    output_dir: Path,
    config: AppConfig,
) -> Path:
    sample_rate = config.audio.sample_rate
    total_samples = int(np.ceil(timeline.duration_s * sample_rate))
    voice_bus = np.zeros((total_samples, 2), dtype=np.float32)
    bgm_bus = np.zeros_like(voice_bus)
    bgm_preduck_bus = np.zeros_like(voice_bus)
    archival_bus = np.zeros_like(voice_bus)
    hero_sfx_bus = np.zeros_like(voice_bus)
    support_sfx_bus = np.zeros_like(voice_bus)
    ambience_sfx_bus = np.zeros_like(voice_bus)
    timing_by_id = {item.scene_id: item for item in timeline.scenes}
    speech_regions: list[tuple[float, float]] = []
    for timing in timeline.scenes:
        if not timing.words:
            speech_regions.append((timing.start_s, timing.end_s))
            continue
        region_start = timing.start_s + timing.words[0].start_s
        previous_end = timing.start_s + timing.words[0].end_s
        for word in timing.words[1:]:
            word_start = timing.start_s + word.start_s
            if word_start - previous_end > 0.7:
                speech_regions.append((region_start, previous_end))
                region_start = word_start
            previous_end = timing.start_s + word.end_s
        speech_regions.append((region_start, previous_end))
    for clip in timeline.archival_clips:
        speech_regions.append((clip.start_s, clip.start_s + sf.info(clip.file).duration))

    for scene in plan.scenes:
        timing = timing_by_id[scene.id]
        start = round(timing.start_s * sample_rate)
        voice = _normalize_voice(
            load_audio(timing.voice_file, sample_rate),
            config.audio.voice_target_dbfs + scene.delivery.gain_db,
        )
        overlay(voice_bus, voice, start)
        bgm_path = bgm_files.get(scene.id)
        if scene.bgm and bgm_path:
            lead_in_s = scene.music_lead_in_ms / 1000
            music_start = round((timing.start_s - lead_in_s) * sample_rate)
            length = max(
                1,
                round(
                    (
                        lead_in_s
                        if scene.bgm.stop_before_narration
                        else (
                            lead_in_s
                            + timing.end_s
                            - timing.start_s
                            + (
                                scene.bgm.post_narration_ms / 1000
                                if scene.bgm.post_narration_ms is not None
                                else scene.gap_after_ms / 1000 + 0.75
                            )
                        )
                    )
                    * sample_rate
                ),
            )
            music = fit_music_to_slot(
                load_audio(bgm_path, sample_rate),
                length,
                loop_crossfade=round(sample_rate * config.audio.music_loop_crossfade_ms / 1000),
                end_tail=round(sample_rate * config.audio.music_natural_end_tail_ms / 1000),
                end_crossfade=round(
                    sample_rate * config.audio.music_natural_end_crossfade_ms / 1000
                ),
            )
            music = _prepare_bgm(
                music,
                sample_rate,
                config.audio.bgm_highpass_hz,
                config.audio.bgm_bass_cut_db,
                config.audio.bgm_presence_db,
                scene.bgm.brightness,
                scene.bgm.width or config.audio.bgm_default_width,
                config.audio.bgm_max_side_db,
            )
            music = _set_active_rms(music, scene.bgm.gain_db + config.audio.bgm_gain_offset_db)
            fade_in_s = scene.bgm.fade_in_ms / 1000
            fade_out_s = max(scene.bgm.fade_out_ms, config.audio.music_min_fade_out_ms) / 1000
            _fade(music, sample_rate, fade_in_s, fade_out_s)
            overlay(bgm_preduck_bus, music, music_start)
            music_start_s = music_start / sample_rate
            local_regions = [
                (
                    max(0.0, start_s - music_start_s),
                    min(len(music) / sample_rate, end_s - music_start_s),
                )
                for start_s, end_s in speech_regions
                if end_s > music_start_s and start_s < music_start_s + len(music) / sample_rate
            ]
            duck = region_duck_envelope(
                len(music),
                sample_rate,
                local_regions,
                scene.bgm.duck_reduction_db or config.audio.duck_reduction_db,
                scene.bgm.duck_attack_ms or config.audio.duck_attack_ms,
                scene.bgm.duck_release_ms or config.audio.duck_release_ms,
            )
            music *= duck[:, None]
            overlay(bgm_bus, music, music_start)

    for region in timeline.regions:
        start = round(region.start_s * sample_rate)
        samples = max(1, round((region.end_s - region.start_s) * sample_rate))
        item = _region_audio(
            region.file,
            sample_rate,
            samples,
            region.fit,
            natural_music_end=region.kind == "music",
            loop_crossfade=round(sample_rate * config.audio.music_loop_crossfade_ms / 1000),
            end_tail=round(sample_rate * config.audio.music_natural_end_tail_ms / 1000),
            end_crossfade=round(sample_rate * config.audio.music_natural_end_crossfade_ms / 1000),
        )
        _region_fade(
            item,
            sample_rate,
            region.fade_in_ms,
            region.fade_out_ms,
            region.fade_curve,
        )
        if region.effect:
            item = apply_effect(item, sample_rate, region.effect)
        if region.reverb:
            item = apply_reverb(item, sample_rate, region.reverb)
        if region.lfo_freq is not None and region.lfo_depth is not None:
            item = apply_lfo_gain(
                item, sample_rate, region.lfo_freq, region.lfo_depth, region.lfo_type
            )

        if region.kind == "music":
            item = _prepare_bgm(
                item,
                sample_rate,
                config.audio.bgm_highpass_hz,
                config.audio.bgm_bass_cut_db,
                config.audio.bgm_presence_db,
                region.brightness,
                region.width,
                config.audio.bgm_max_side_db,
            )
            if region.pan_to is not None:
                item = pan_stereo_automated(
                    item,
                    sample_rate,
                    region.pan,
                    region.pan_to,
                    region.automation_duration_s,
                )
            else:
                item = pan_stereo(item, region.pan)
            item = _set_active_rms(item, region.gain_db + config.audio.bgm_gain_offset_db)
            if region.gain_to_db is not None:
                item = apply_gain_automation(
                    item,
                    sample_rate,
                    region.gain_db,
                    region.gain_to_db,
                    region.automation_duration_s,
                )
            overlay(bgm_preduck_bus, item, start)
            if region.duck_reduction_db is not None:
                local_regions = [
                    (
                        max(0.0, speech_start - region.start_s),
                        min(samples / sample_rate, speech_end - region.start_s),
                    )
                    for speech_start, speech_end in speech_regions
                    if speech_end > region.start_s and speech_start < region.end_s
                ]
                envelope = region_duck_envelope(
                    len(item),
                    sample_rate,
                    local_regions,
                    region.duck_reduction_db,
                    region.duck_attack_ms or config.audio.duck_attack_ms,
                    region.duck_release_ms or config.audio.duck_release_ms,
                )
                item *= envelope[:, None]
            overlay(bgm_bus, item, start)
            continue
        if region.pan_to is not None:
            item = pan_stereo_automated(
                item,
                sample_rate,
                region.pan,
                region.pan_to,
                region.automation_duration_s,
            )
        else:
            item = pan_stereo(item, region.pan)
        item = _stereo_width(item, region.width)
        item = _ensure_side(item, sample_rate, config.audio.sfx_min_side_db, delay_ms=9)
        item = _set_active_rms(item, region.gain_db)
        if region.gain_to_db is not None:
            item = apply_gain_automation(
                item,
                sample_rate,
                region.gain_db,
                region.gain_to_db,
                region.automation_duration_s,
            )
        item = _peak_cap(item, -6)
        bus = {
            "hero": hero_sfx_bus,
            "support": support_sfx_bus,
            "ambience": ambience_sfx_bus,
        }[region.role]
        overlay(bus, item, start)

    for cue in timeline.sfx:
        item = load_audio(cue.file, sample_rate)
        if cue.effect:
            item = apply_effect(item, sample_rate, cue.effect)
        if cue.reverb:
            item = apply_reverb(item, sample_rate, cue.reverb)
        if cue.lfo_freq and cue.lfo_depth:
            item = apply_lfo_gain(item, sample_rate, cue.lfo_freq, cue.lfo_depth, cue.lfo_type)
        if cue.pan_to is not None:
            item = pan_stereo_automated(
                item, sample_rate, cue.pan, cue.pan_to, cue.automation_duration_s
            )
        else:
            item = pan_stereo(item, cue.pan)
        width = cue.width or config.audio.sfx_default_width
        item = _stereo_width(item, width)
        item = _ensure_side(item, sample_rate, config.audio.sfx_min_side_db, delay_ms=9)
        item = _set_active_rms(item, cue.gain_db)
        if cue.gain_to_db is not None:
            item = apply_gain_automation(
                item,
                sample_rate,
                cue.gain_db,
                cue.gain_to_db,
                cue.automation_duration_s,
            )
        item = _peak_cap(item, -6)
        _fade(item, sample_rate, 0.01, 0.08)
        bus = {
            "hero": hero_sfx_bus,
            "support": support_sfx_bus,
            "ambience": ambience_sfx_bus,
        }[cue.role]
        overlay(bus, item, round(cue.start_s * sample_rate))

    for clip in timeline.archival_clips:
        item = load_audio(clip.file, sample_rate)
        if clip.effect:
            item = apply_effect(item, sample_rate, clip.effect)
        if clip.reverb:
            item = apply_reverb(item, sample_rate, clip.reverb)
        item = _set_active_rms(item, clip.gain_db)
        item = _peak_cap(item, -3)
        _fade(item, sample_rate, 0.02, 0.12)
        overlay(archival_bus, item, round(clip.start_s * sample_rate))

    stems = output_dir / "stems"
    write_audio(stems / "bgm_preduck.wav", bgm_preduck_bus, sample_rate)

    spoken_bus = voice_bus + archival_bus
    support_duck = voice_duck_envelope(
        spoken_bus,
        sample_rate,
        config.audio.duck_threshold_dbfs,
        -4,
        20,
        240,
    )
    ambience_duck = voice_duck_envelope(
        spoken_bus,
        sample_rate,
        config.audio.duck_threshold_dbfs,
        -7,
        30,
        360,
    )
    support_sfx_bus *= support_duck[:, None]
    ambience_sfx_bus *= ambience_duck[:, None]
    sfx_bus = _peak_cap(hero_sfx_bus + support_sfx_bus + ambience_sfx_bus, -5)
    premaster = voice_bus + archival_bus + bgm_bus + sfx_bus
    peak = float(np.max(np.abs(premaster)))
    if peak > db_to_amp(config.audio.sfx_headroom_db):
        premaster *= db_to_amp(config.audio.sfx_headroom_db) / peak

    write_audio(stems / "voice.wav", voice_bus, sample_rate)
    write_audio(stems / "archival.wav", archival_bus, sample_rate)
    write_audio(stems / "bgm_ducked.wav", bgm_bus, sample_rate)
    write_audio(stems / "sfx.wav", sfx_bus, sample_rate)
    premaster_path = output_dir / "premaster.wav"
    write_audio(premaster_path, premaster, sample_rate)
    master_path = output_dir / "master.wav"
    master_ffmpeg(
        premaster_path,
        master_path,
        config.ffmpeg,
        config.audio.target_lufs,
        config.audio.true_peak_dbtp,
        config.audio.lra,
        sample_rate,
        config.audio.ffmpeg_timeout_s,
    )
    return master_path
