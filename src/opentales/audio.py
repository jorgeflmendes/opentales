from __future__ import annotations

import json
import math
import re
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfilt


def _run_media_process(
    command: list[str],
    *,
    label: str,
    timeout_s: int | float = 900,
) -> subprocess.CompletedProcess[str]:
    try:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )

        try:
            stdout, stderr = process.communicate(timeout=timeout_s)
            return subprocess.CompletedProcess(process.args, process.returncode, stdout, stderr)
        except subprocess.TimeoutExpired as error:
            process.kill()
            stdout, stderr = process.communicate()
            raise subprocess.TimeoutExpired(
                process.args, timeout_s, output=stdout, stderr=stderr
            ) from error

    except subprocess.TimeoutExpired as error:
        raise RuntimeError(
            f"{label} exceeded the timeout of {timeout_s}s.\n"
            f"stdout:\n{(error.stdout or '')[-4000:]}\n"
            f"stderr:\n{(error.stderr or '')[-4000:]}"
        ) from error
    except OSError as error:
        raise RuntimeError(f"{label} invocation failed: {error}") from error


def load_audio(path: Path, sample_rate: int) -> np.ndarray:
    audio, source_rate = sf.read(path, dtype="float32", always_2d=True)
    audio = np.ascontiguousarray(audio)
    if source_rate != sample_rate:
        divisor = math.gcd(source_rate, sample_rate)
        audio = resample_poly(audio, sample_rate // divisor, source_rate // divisor, axis=0)
    if audio.shape[1] == 1:
        audio = np.repeat(audio, 2, axis=1)
    elif audio.shape[1] > 2:
        audio = audio[:, :2]
    return np.asarray(audio, dtype=np.float32)


def write_audio(path: Path, audio: np.ndarray, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.clip(audio, -1, 1), sample_rate, subtype="PCM_24")


def _fade_in_place(audio: np.ndarray, samples: int) -> None:
    count = min(len(audio), samples)
    if count:
        audio[:count] *= np.linspace(0, 1, count, dtype=np.float32)[:, None]


def _fade_out_place(audio: np.ndarray, samples: int) -> None:
    count = min(len(audio), samples)
    if count:
        audio[-count:] *= np.linspace(1, 0, count, dtype=np.float32)[:, None]


def insert_silences(
    audio: np.ndarray,
    sample_rate: int,
    insertions: list[tuple[float, int]],
    microfade_ms: int = 0,
) -> np.ndarray:
    if not insertions:
        return audio.copy()
    parts = []
    cursor = 0
    fade_samples = max(0, round(sample_rate * microfade_ms / 1000))
    pending_fade_in = False
    for time_s, duration_ms in sorted(insertions):
        position = min(len(audio), max(cursor, round(time_s * sample_rate)))
        segment = audio[cursor:position].copy()
        if fade_samples and pending_fade_in:
            _fade_in_place(segment, fade_samples)
        if fade_samples:
            _fade_out_place(segment, fade_samples)
        parts.append(segment)
        parts.append(
            np.zeros(
                (round(sample_rate * duration_ms / 1000), audio.shape[1]),
                dtype=np.float32,
            )
        )
        cursor = position
        pending_fade_in = True
    tail = audio[cursor:].copy()
    if fade_samples and pending_fade_in:
        _fade_in_place(tail, fade_samples)
    parts.append(tail)
    return np.concatenate(parts, axis=0)


def apply_lfo_gain(
    audio: np.ndarray, sample_rate: int, freq: float, depth: float, lfo_type: str
) -> np.ndarray:
    if not freq or not depth:
        return audio

    samples = len(audio)
    t = np.arange(samples) / sample_rate
    phase = 2 * np.pi * freq * t

    if lfo_type == "sine":
        lfo = np.sin(phase)
    elif lfo_type == "square":
        lfo = np.sign(np.sin(phase))
    elif lfo_type == "triangle":
        lfo = 2 * np.abs(2 * (t * freq - np.floor(t * freq + 0.5))) - 1
    elif lfo_type == "saw":
        lfo = 2 * (t * freq - np.floor(0.5 + t * freq))
    else:
        lfo = np.sin(phase)

    gain_envelope = 1.0 - (depth * 0.5 * (1.0 - lfo))
    return audio * gain_envelope[:, None]


def apply_reverb(audio: np.ndarray, sample_rate: int, amount: float) -> np.ndarray:
    """Apply a deterministic short-room ambience without changing clip duration."""
    mix = float(np.clip(amount, 0.0, 1.0))
    source = np.asarray(audio, dtype=np.float32)
    if mix == 0 or len(source) == 0:
        return source.copy()

    wet = np.zeros_like(source)
    taps = ((0.029, 0.55), (0.043, 0.38), (0.071, 0.25), (0.113, 0.16))
    total_gain = sum(gain for _, gain in taps)
    for delay_s, gain in taps:
        delay = round(delay_s * sample_rate)
        if delay < len(source):
            wet[delay:] += source[:-delay] * gain
    wet /= total_gain
    return np.asarray(source * (1.0 - 0.35 * mix) + wet * (0.75 * mix), dtype=np.float32)


def apply_gain_automation(
    audio: np.ndarray,
    sample_rate: int,
    start_db: float,
    end_db: float,
    duration_s: float | None = None,
) -> np.ndarray:
    """Ramp gain from ``start_db`` to ``end_db`` while preserving the initial level."""
    source = np.asarray(audio, dtype=np.float32)
    if len(source) == 0 or start_db == end_db:
        return source.copy()
    automated_samples = len(source)
    if duration_s is not None and duration_s > 0:
        automated_samples = min(len(source), max(1, round(duration_s * sample_rate)))
    relative_end = db_to_amp(end_db - start_db)
    envelope = np.empty(len(source), dtype=np.float32)
    envelope[:automated_samples] = np.linspace(
        1.0, relative_end, automated_samples, dtype=np.float32
    )
    if automated_samples < len(source):
        envelope[automated_samples:] = relative_end
    return source * envelope[:, None]


def db_to_amp(db: float) -> float:
    return 10 ** (db / 20)


def loop_with_crossfade(audio: np.ndarray, samples: int, crossfade: int) -> np.ndarray:
    if len(audio) >= samples:
        return audio[:samples].copy()
    if len(audio) == 0:
        return np.zeros((samples, 2), dtype=np.float32)

    crossfade = min(crossfade, max(0, len(audio) // 4))

    output = np.zeros((samples, audio.shape[1]), dtype=np.float32)
    chunk_len = len(audio)
    output[:chunk_len] = audio
    cursor = chunk_len

    while cursor < samples:
        remaining = samples - cursor
        if crossfade and remaining > crossfade:
            fade_out = np.linspace(1, 0, crossfade, dtype=np.float32)[:, None]
            fade_in = 1 - fade_out

            joined = output[cursor - crossfade : cursor] * fade_out + audio[:crossfade] * fade_in
            output[cursor - crossfade : cursor] = joined

            write_len = min(remaining, len(audio) - crossfade)
            output[cursor : cursor + write_len] = audio[crossfade : crossfade + write_len]
            cursor += write_len
        else:
            write_len = min(remaining, len(audio))
            output[cursor : cursor + write_len] = audio[:write_len]
            cursor += write_len

    return output


def fit_music_to_slot(
    audio: np.ndarray,
    samples: int,
    *,
    loop_crossfade: int,
    end_tail: int,
    end_crossfade: int,
) -> np.ndarray:
    """Return exact-length music that resolves into the source's own ending.

    ``loop_with_crossfade`` is intentionally a simple fit primitive: when the
    source is long enough it slices from the beginning. That is useful for beds,
    but it can make musical material sound chopped. This helper keeps the exact
    timeline length while crossfading the final seconds into the source tail.
    """
    if samples <= 0:
        channels = audio.shape[1] if audio.ndim == 2 else 2
        return np.zeros((0, channels), dtype=np.float32)
    if len(audio) == 0:
        return np.zeros((samples, 2), dtype=np.float32)

    base = loop_with_crossfade(audio, samples, loop_crossfade).astype(np.float32, copy=True)
    tail_len = min(max(0, end_tail), len(audio), samples)
    if tail_len < 2:
        return base

    tail = np.asarray(audio[-tail_len:], dtype=np.float32)
    tail_start = samples - tail_len
    xfade = min(max(0, end_crossfade), tail_len // 2)
    if xfade:
        phase = np.linspace(0, np.pi / 2, xfade, dtype=np.float32)[:, None]
        base[tail_start : tail_start + xfade] = base[tail_start : tail_start + xfade] * np.cos(
            phase
        ) + tail[:xfade] * np.sin(phase)
        base[tail_start + xfade :] = tail[xfade:]
    else:
        base[tail_start:] = tail
    return base


def voice_duck_envelope(
    voice: np.ndarray,
    sample_rate: int,
    threshold_dbfs: float,
    reduction_db: float,
    attack_ms: int,
    release_ms: int,
) -> np.ndarray:
    mono = np.max(np.abs(voice), axis=1)
    window = max(1, int(sample_rate * 0.02))
    power = np.convolve(mono * mono, np.ones(window) / window, mode="same")
    active = power >= db_to_amp(threshold_dbfs) ** 2
    target = np.where(active, db_to_amp(reduction_db), 1.0)
    envelope = np.empty_like(target, dtype=np.float32)
    envelope[0] = target[0]
    attack = math.exp(-1 / max(1, sample_rate * attack_ms / 1000))
    release = math.exp(-1 / max(1, sample_rate * release_ms / 1000))
    for i in range(1, len(target)):
        coefficient = attack if target[i] < envelope[i - 1] else release
        envelope[i] = coefficient * envelope[i - 1] + (1 - coefficient) * target[i]
    return envelope


def region_duck_envelope(
    samples: int,
    sample_rate: int,
    regions: list[tuple[float, float]],
    reduction_db: float,
    attack_ms: int,
    release_ms: int,
) -> np.ndarray:
    envelope = np.ones(samples, dtype=np.float32)
    reduced = db_to_amp(reduction_db)
    attack_samples = round(sample_rate * attack_ms / 1000)
    release_samples = round(sample_rate * release_ms / 1000)
    for start_s, end_s in regions:
        start = max(0, min(samples, round(start_s * sample_rate)))
        end = max(start, min(samples, round(end_s * sample_rate)))
        attack_start = max(0, start - attack_samples)
        release_end = min(samples, end + release_samples)
        candidate = np.ones(release_end - attack_start, dtype=np.float32)
        attack_count = start - attack_start
        if attack_count:
            phase = np.linspace(0, np.pi, attack_count, endpoint=False, dtype=np.float32)
            candidate[:attack_count] = 1 - (1 - reduced) * (1 - np.cos(phase)) * 0.5
        candidate[attack_count : attack_count + end - start] = reduced
        release_count = release_end - end
        if release_count:
            phase = np.linspace(0, np.pi, release_count, dtype=np.float32)
            candidate[-release_count:] = reduced + (1 - reduced) * (1 - np.cos(phase)) * 0.5
        envelope[attack_start:release_end] = np.minimum(
            envelope[attack_start:release_end], candidate
        )
    return envelope


def pan_stereo(audio: np.ndarray, pan: float) -> np.ndarray:
    if abs(pan) < 1e-9:
        return np.asarray(audio, dtype=np.float32).copy()
    output = np.asarray(audio, dtype=np.float32).copy()
    if pan < 0:
        output[:, 1] *= math.cos(abs(pan) * math.pi / 2)
    else:
        output[:, 0] *= math.cos(abs(pan) * math.pi / 2)
    return output


def overlay(base: np.ndarray, item: np.ndarray, start_sample: int, gain_db: float = 0) -> None:
    if start_sample >= len(base):
        return
    source_start = max(0, -start_sample)
    destination_start = max(0, start_sample)
    count = min(len(item) - source_start, len(base) - destination_start)
    if count > 0:
        base[destination_start : destination_start + count] += item[
            source_start : source_start + count
        ] * db_to_amp(gain_db)


def master_ffmpeg(
    input_path: Path,
    output_path: Path,
    ffmpeg: str,
    target_lufs: float,
    true_peak: float,
    lra: float,
    sample_rate: int = 48000,
    timeout_s: int | float = 900,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    premaster_filters = "highpass=f=25,alimiter=limit=0.55000000:attack=5:release=80:level=false"
    analysis_filter = (
        f"{premaster_filters},loudnorm=I={target_lufs}:TP={true_peak}:LRA={lra}:print_format=json"
    )
    analysis = _run_media_process(
        [
            ffmpeg,
            "-hide_banner",
            "-nostats",
            "-i",
            str(input_path),
            "-af",
            analysis_filter,
            "-f",
            "null",
            "-",
        ],
        label="FFmpeg LUFS analysis",
        timeout_s=timeout_s,
    )
    if analysis.returncode:
        raise RuntimeError(f"FFmpeg LUFS analysis failed: {analysis.stderr}")
    matches = re.findall(r"\{\s*\"input_i\".*?\}", analysis.stderr, flags=re.DOTALL)
    if not matches:
        raise RuntimeError("FFmpeg did not return loudnorm measurements in JSON")
    measured = json.loads(matches[-1])
    filters = (
        f"{premaster_filters},"
        f"loudnorm=I={target_lufs}:TP={true_peak}:LRA={lra}:"
        f"measured_I={measured['input_i']}:"
        f"measured_TP={measured['input_tp']}:"
        f"measured_LRA={measured['input_lra']}:"
        f"measured_thresh={measured['input_thresh']}:"
        f"offset={measured['target_offset']}:linear=true,"
        f"alimiter=limit={db_to_amp(true_peak):.8f}:level=false"
    )
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(input_path),
        "-af",
        filters,
        "-ar",
        str(sample_rate),
        "-c:a",
        "pcm_s24le" if output_path.suffix.lower() == ".wav" else "libmp3lame",
        str(output_path),
    ]
    completed = _run_media_process(command, label="FFmpeg mastering", timeout_s=timeout_s)
    if completed.returncode:
        raise RuntimeError(f"FFmpeg mastering failed: {completed.stderr}")


def process_voice_ffmpeg(
    input_path: Path,
    output_path: Path,
    ffmpeg: str,
    timeout_s: int | float = 900,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    filters = (
        "highpass=f=70,"
        "lowpass=f=16500,"
        "equalizer=f=250:t=q:w=1.1:g=-1.5,"
        "equalizer=f=3200:t=q:w=0.8:g=2,"
        "deesser=i=0.2:m=0.45:f=0.5,"
        "acompressor=threshold=0.12:ratio=1.8:attack=14:release=180:makeup=1.15"
    )
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(input_path),
        "-af",
        filters,
        "-ar",
        "48000",
        "-c:a",
        "pcm_s24le",
        str(output_path),
    ]
    completed = _run_media_process(command, label="FFmpeg voice processing", timeout_s=timeout_s)
    if completed.returncode:
        raise RuntimeError(f"Voice processing failed: {completed.stderr}")


def analyze_loudness(
    input_path: Path,
    ffmpeg: str,
    timeout_s: int | float = 900,
) -> dict[str, float]:
    """Measure EBU R128 loudness and true peak with FFmpeg oversampling."""
    completed = _run_media_process(
        [
            ffmpeg,
            "-hide_banner",
            "-nostats",
            "-i",
            str(input_path),
            "-af",
            "loudnorm=I=-16:TP=-1:LRA=7:print_format=json",
            "-f",
            "null",
            "-",
        ],
        label="FFmpeg loudness measurement",
        timeout_s=timeout_s,
    )
    if completed.returncode:
        raise RuntimeError(f"Loudness measurement failed: {completed.stderr}")
    matches = re.findall(r"\{\s*\"input_i\".*?\}", completed.stderr, flags=re.DOTALL)
    if not matches:
        raise RuntimeError("FFmpeg did not return final measurement in JSON")
    raw = json.loads(matches[-1])
    return {
        "integrated_lufs": float(raw["input_i"]),
        "true_peak_dbtp": float(raw["input_tp"]),
        "loudness_range_lu": float(raw["input_lra"]),
        "threshold_lufs": float(raw["input_thresh"]),
    }


def apply_effect(audio: np.ndarray, sample_rate: int, effect: str | None) -> np.ndarray:
    if not effect or effect not in ("telephone", "radio", "muffled", "megaphone"):
        return audio

    sos = None
    if effect == "telephone":
        sos = butter(4, [300, 3400], btype="bandpass", fs=sample_rate, output="sos")
    elif effect == "radio":
        sos = butter(4, [400, 4000], btype="bandpass", fs=sample_rate, output="sos")
    elif effect == "muffled":
        sos = butter(4, 1000, btype="lowpass", fs=sample_rate, output="sos")
    elif effect == "megaphone":
        sos = butter(4, [500, 2500], btype="bandpass", fs=sample_rate, output="sos")

    if sos is not None:
        from typing import cast

        filtered = cast(np.ndarray, sosfilt(sos, audio, axis=0))
        return np.asarray(filtered, dtype=np.float32)
    return audio


def pan_stereo_automated(
    audio: np.ndarray,
    sample_rate: int,
    start_pan: float,
    end_pan: float,
    duration_s: float | None = None,
) -> np.ndarray:
    if abs(start_pan) < 1e-9 and abs(end_pan) < 1e-9:
        return np.asarray(audio, dtype=np.float32).copy()

    samples = len(audio)
    auto_samples = samples
    if duration_s is not None and duration_s > 0:
        auto_samples = min(samples, int(duration_s * sample_rate))

    pan_envelope = np.empty(samples, dtype=np.float32)
    pan_envelope[:auto_samples] = np.linspace(start_pan, end_pan, auto_samples, dtype=np.float32)
    if auto_samples < samples:
        pan_envelope[auto_samples:] = end_pan

    output = np.asarray(audio, dtype=np.float32).copy()

    # Cosine panning mapping: pan [-1, 1] to angle [0, pi/2] -> angle = (pan + 1) * pi / 4
    angle = (pan_envelope + 1.0) * (np.pi / 4.0)
    left_gain = np.cos(angle)
    right_gain = np.sin(angle)

    output[:, 0] *= left_gain
    output[:, 1] *= right_gain
    return output
