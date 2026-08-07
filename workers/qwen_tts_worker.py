from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from opentales.voice_identity import select_global_take  # noqa: E402


def nth_end(text: str, needle: str, occurrence: int) -> int:
    matches = list(re.finditer(re.escape(needle), text, flags=re.IGNORECASE))
    if len(matches) < occurrence:
        raise ValueError(f"Pause anchor not found: {needle!r} occurrence {occurrence}")
    return matches[occurrence - 1].end()


def legacy_beats(scene: dict) -> list[dict]:
    points = sorted(
        (
            nth_end(scene["narration"], pause["after_text"], pause.get("occurrence", 1)),
            pause["duration_ms"],
        )
        for pause in scene.get("pauses", [])
    )
    beats: list[dict] = []
    cursor = 0
    for end, pause_ms in points:
        text = scene["narration"][cursor:end].strip()
        if text:
            beats.append(
                {
                    "text": text,
                    "emotion": scene.get("emotion", "neutral"),
                    "intensity": scene.get("intensity", 0.5),
                    "pace_wpm": scene["pace_wpm"],
                    "direction": scene["direction"],
                    "pause_before_ms": 0,
                    "pause_after_ms": pause_ms,
                    "breath_before": False,
                    "emphasis_words": [],
                    "voice_persona": None,
                }
            )
        cursor = end
    tail = scene["narration"][cursor:].strip()
    if tail:
        beats.append(
            {
                "text": tail,
                "emotion": scene.get("emotion", "neutral"),
                "intensity": scene.get("intensity", 0.5),
                "pace_wpm": scene["pace_wpm"],
                "direction": scene["direction"],
                "pause_before_ms": 0,
                "pause_after_ms": 0,
                "breath_before": False,
                "emphasis_words": [],
                "voice_persona": None,
            }
        )
    return beats


def scene_beats(scene: dict) -> list[dict]:
    return scene.get("performance_beats") or legacy_beats(scene)


def instruction_for(job: dict, scene: dict, beat: dict) -> str:
    persona = beat.get("voice_persona") or job["narrator_persona"]
    emphasis = ", ".join(beat.get("emphasis_words", []))
    breath = (
        "Begin with one quiet, natural inhale that belongs to the performance. "
        if beat.get("breath_before")
        else ""
    )
    emphasis_instruction = (
        f"Give subtle, non-theatrical emphasis to: {emphasis}. " if emphasis else ""
    )
    return (
        f"{persona} Keep this exact speaker identity and recording distance. "
        f"Performance style: {beat.get('style', 'natural')}. "
        f"Emotion: {beat['emotion']}; emotional intensity {beat['intensity']:.2f} out of 1. "
        f"{beat['direction']} {breath}{emphasis_instruction}"
        f"Target an average of {beat['pace_wpm']} words per minute, but vary timing naturally "
        "inside the sentence. Use meaningful micro-pauses, natural breaths, and a clear "
        "performance intention. Follow the declared genre and style without adding an "
        "announcer cadence unless explicitly requested."
    )


def acoustic_metrics(wav: np.ndarray, sample_rate: int, text: str) -> dict[str, float]:
    mono = np.asarray(wav, dtype=np.float32).reshape(-1)
    duration = max(len(mono) / sample_rate, 0.001)
    word_count = len(re.findall(r"\b[\w'-]+\b", text))
    achieved_wpm = word_count / (duration / 60)
    rms = librosa.feature.rms(y=mono, frame_length=2048, hop_length=512)[0]
    rms_db = librosa.amplitude_to_db(rms, ref=1.0)
    active = rms_db[rms_db > -48]
    rms_spread = float(np.percentile(active, 90) - np.percentile(active, 10)) if len(active) else 0
    f0, _, _ = librosa.pyin(
        mono,
        fmin=librosa.note_to_hz("C2"),
        fmax=librosa.note_to_hz("F4"),
        sr=sample_rate,
        frame_length=2048,
        hop_length=512,
    )
    voiced = f0[np.isfinite(f0)]
    if len(voiced) > 8:
        semitones = 12 * np.log2(voiced / np.median(voiced))
        pitch_iqr = float(np.percentile(semitones, 75) - np.percentile(semitones, 25))
    else:
        pitch_iqr = 0.0
    return {
        "duration_s": round(duration, 3),
        "achieved_wpm": round(achieved_wpm, 2),
        "pitch_iqr_semitones": round(pitch_iqr, 2),
        "rms_spread_db": round(rms_spread, 2),
        "peak_dbfs": round(20 * np.log10(max(float(np.max(np.abs(mono))), 1e-9)), 2),
    }


def candidate_score(metrics: dict[str, float], beat: dict) -> float:
    pace_error = abs(metrics["achieved_wpm"] - beat["pace_wpm"]) / 18
    desired_pitch = 3.8 if beat["intensity"] >= 0.65 else 2.8
    pitch_penalty = max(0.0, desired_pitch - metrics["pitch_iqr_semitones"]) / 1.5
    over_pitch = max(0.0, metrics["pitch_iqr_semitones"] - 8) / 2
    dynamics_penalty = max(0.0, 8 - metrics["rms_spread_db"]) / 4
    clipping_penalty = 4 if metrics["peak_dbfs"] > -0.1 else 0
    return pace_error + pitch_penalty + over_pitch + dynamics_penalty + clipping_penalty


def soften_edges(wav: np.ndarray, sample_rate: int) -> np.ndarray:
    output = np.asarray(wav, dtype=np.float32).reshape(-1).copy()
    length = min(len(output) // 2, round(sample_rate * 0.008))
    if length:
        output[:length] *= np.linspace(0, 1, length, dtype=np.float32)
        output[-length:] *= np.linspace(1, 0, length, dtype=np.float32)
    return output


def main(job_path: Path) -> None:
    job = json.loads(job_path.read_text(encoding="utf-8"))
    model = Qwen3TTSModel.from_pretrained(
        job["model"],
        device_map="cuda:0",
        dtype=torch.bfloat16,
        attn_implementation=job.get("attention", "sdpa"),
    )
    takes = int(job.get("takes_per_beat", 1))
    lock_voice_identity = bool(job.get("lock_voice_identity", False))
    configured_voice_seed = job.get("voice_seed")
    voice_seed = int(job.get("seed", 0) if configured_voice_seed is None else configured_voice_seed)
    batch_size = 1 if lock_voice_identity else int(job.get("batch_size", 8))
    tasks = []
    beat_lookup: dict[tuple[str, int], dict] = {}
    for scene in job["scenes"]:
        for beat_index, beat in enumerate(scene_beats(scene)):
            key = (scene["id"], beat_index)
            beat_lookup[key] = beat
            instruction = instruction_for(job, scene, beat)
            for take in range(takes):
                tasks.append(
                    {
                        "key": key,
                        "take": take,
                        "text": beat["text"],
                        "instruction": instruction,
                    }
                )

    candidates: dict[tuple[str, int], list[dict]] = defaultdict(list)
    sample_rate = 24000
    for batch_start in range(0, len(tasks), batch_size):
        batch = tasks[batch_start : batch_start + batch_size]
        torch.manual_seed(
            voice_seed + int(batch[0]["take"]) * 7919
            if lock_voice_identity
            else int(job.get("seed", 0)) + batch_start
        )
        wavs, sample_rate = model.generate_voice_design(
            text=[task["text"] for task in batch],
            language=[job.get("language", "English")] * len(batch),
            instruct=[task["instruction"] for task in batch],
            max_new_tokens=4096,
        )
        for task, wav in zip(batch, wavs):
            audio = np.asarray(wav, dtype=np.float32).reshape(-1)
            metrics = acoustic_metrics(audio, sample_rate, task["text"])
            candidates[task["key"]].append(
                {
                    "take": task["take"],
                    "audio": audio,
                    "metrics": metrics,
                    "score": candidate_score(metrics, beat_lookup[task["key"]]),
                }
            )
        print(
            f"Generated TTS candidates {min(batch_start + len(batch), len(tasks))}/{len(tasks)}",
            flush=True,
        )

    output_dir = Path(job["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    selections = []
    selected_global_take = None
    aggregate_take_scores = None
    if lock_voice_identity:
        selected_global_take, aggregate_take_scores = select_global_take(candidates)
    for scene in job["scenes"]:
        parts: list[np.ndarray] = []
        for beat_index, beat in enumerate(scene_beats(scene)):
            if beat.get("pause_before_ms"):
                parts.append(
                    np.zeros(round(sample_rate * beat["pause_before_ms"] / 1000), dtype=np.float32)
                )
            options = candidates[(scene["id"], beat_index)]
            selected = (
                next(item for item in options if item["take"] == selected_global_take)
                if selected_global_take is not None
                else min(options, key=lambda item: item["score"])
            )
            parts.append(soften_edges(selected["audio"], sample_rate))
            if beat.get("pause_after_ms"):
                parts.append(
                    np.zeros(round(sample_rate * beat["pause_after_ms"] / 1000), dtype=np.float32)
                )
            selections.append(
                {
                    "scene_id": scene["id"],
                    "beat_index": beat_index,
                    "selected_take": selected["take"],
                    "score": round(float(selected["score"]), 3),
                    "target_wpm": beat["pace_wpm"],
                    **selected["metrics"],
                }
            )
        path = output_dir / f"{scene['id']}.raw.wav"
        sf.write(path, np.concatenate(parts), sample_rate, subtype="PCM_24")
        outputs.append({"scene_id": scene["id"], "path": str(path.resolve())})
    result = {
        "sample_rate": sample_rate,
        "voice_identity": {
            "seed": voice_seed,
            "locked": lock_voice_identity,
            "selected_take": selected_global_take,
            "aggregate_take_scores": aggregate_take_scores,
        },
        "outputs": outputs,
        "selections": selections,
    }
    job_path.with_suffix(".result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
