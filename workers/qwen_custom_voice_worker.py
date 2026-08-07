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
from qwen_tts_worker import scene_beats, soften_edges


def delivery_instruction(beat: dict, speaker: str) -> str:
    synthesis_pace = max(70, min(180, int(beat["pace_wpm"])))
    persona = beat.get("voice_persona")
    persona_instruction = f"Performance persona: {persona} " if persona else ""
    return (
        f"Keep the exact native {speaker} speaker identity, age, accent, vocal tract and "
        f"recording quality. {persona_instruction}Performance style: "
        f"{beat.get('style', 'natural')}. "
        f"Emotion: {beat['emotion']}; emotional "
        f"intensity {beat['intensity']:.2f} out of 1. {beat['direction']} "
        f"Speak at approximately {synthesis_pace} words per minute. "
        "Use natural phrasing and follow the declared genre without adding an announcer "
        "cadence or a different character unless explicitly requested."
    )


def score(metrics: dict[str, float], beat: dict) -> float:
    selection_pace = max(70, min(180, int(beat["pace_wpm"])))
    intensity = float(beat["intensity"])
    pace_error = abs(metrics["achieved_wpm"] - selection_pace) / 18
    clipping_penalty = 8 if metrics["peak_dbfs"] > -1.0 else 0
    minimum_pitch_range = 1.2 + intensity * 1.8
    maximum_pitch_range = 5.0 + intensity * 6.0
    maximum_dynamic_range = 20 + intensity * 10
    flatness_penalty = max(0.0, minimum_pitch_range - metrics["pitch_iqr_semitones"]) / 3
    excessive_pitch_penalty = max(0.0, metrics["pitch_iqr_semitones"] - maximum_pitch_range) / 0.5
    excessive_dynamics_penalty = max(0.0, metrics["rms_spread_db"] - maximum_dynamic_range) / 1.5
    rushed_penalty = max(0.0, metrics["achieved_wpm"] - selection_pace - 35) / 5
    return (
        pace_error
        + clipping_penalty
        + flatness_penalty
        + excessive_pitch_penalty
        + excessive_dynamics_penalty
        + rushed_penalty
    )


def performance_tier(metrics: dict[str, float], beat: dict) -> int:
    """Reject technically unsafe or stylistically extreme takes before soft scoring."""
    pitch = metrics["pitch_iqr_semitones"]
    dynamics = metrics["rms_spread_db"]
    pace = metrics["achieved_wpm"]
    peak = metrics["peak_dbfs"]
    intensity = float(beat["intensity"])
    pitch_limit = 5.0 + intensity * 6.0
    dynamics_limit = 20 + intensity * 10
    pace_limit = max(128, int(beat["pace_wpm"]) + 30)
    if pitch <= pitch_limit and dynamics <= dynamics_limit and pace <= pace_limit and peak <= -1:
        return 0
    if (
        pitch <= pitch_limit + 1.5
        and dynamics <= dynamics_limit + 4
        and pace <= pace_limit + 15
        and peak <= -0.1
    ):
        return 1
    return 2


def trim_outer_silence(wav: np.ndarray, sample_rate: int) -> np.ndarray:
    audio = np.asarray(wav, dtype=np.float32).reshape(-1)
    _, bounds = librosa.effects.trim(audio, top_db=42)
    margin = round(sample_rate * 0.06)
    start = max(0, int(bounds[0]) - margin)
    end = min(len(audio), int(bounds[1]) + margin)
    return audio[start:end]


def acoustic_metrics(wav: np.ndarray, sample_rate: int, text: str) -> dict[str, float]:
    audio = np.asarray(wav, dtype=np.float32).reshape(-1)
    duration = max(len(audio) / sample_rate, 0.001)
    word_count = len(re.findall(r"\b[\w'-]+\b", text))
    rms = librosa.feature.rms(y=audio, frame_length=2048, hop_length=512)[0]
    rms_db = librosa.amplitude_to_db(rms, ref=1.0)
    active = rms_db[rms_db > -55]
    rms_spread = (
        float(np.percentile(active, 90) - np.percentile(active, 10)) if len(active) else 0.0
    )
    f0, _, _ = librosa.pyin(
        audio,
        fmin=librosa.note_to_hz("C2"),
        fmax=librosa.note_to_hz("F4"),
        sr=sample_rate,
        frame_length=2048,
        hop_length=512,
    )
    voiced = f0[np.isfinite(f0)]
    pitch_iqr = 0.0
    if len(voiced) > 8:
        semitones = 12 * np.log2(voiced / np.median(voiced))
        pitch_iqr = float(np.percentile(semitones, 75) - np.percentile(semitones, 25))
    return {
        "duration_s": round(duration, 3),
        "achieved_wpm": round(word_count / (duration / 60), 2),
        "pitch_iqr_semitones": round(pitch_iqr, 2),
        "rms_spread_db": round(rms_spread, 2),
        "peak_dbfs": round(20 * np.log10(max(float(np.max(np.abs(audio))), 1e-9)), 2),
    }


def main(job_path: Path) -> None:
    job = json.loads(job_path.read_text(encoding="utf-8"))
    model = Qwen3TTSModel.from_pretrained(
        job["model"],
        device_map="cuda:0",
        dtype=torch.bfloat16,
        attn_implementation=job.get("attention", "sdpa"),
    )
    speaker = job["speaker"]
    supported = {item.casefold() for item in model.get_supported_speakers()}
    if speaker.casefold() not in supported:
        raise ValueError(
            f"Unsupported speaker {speaker!r}; available: {model.get_supported_speakers()}"
        )

    takes = int(job.get("takes_per_beat", 2))
    batch_size = int(job.get("batch_size", 6))
    tasks = []
    beat_lookup: dict[tuple[str, int], dict] = {}
    for scene in job["scenes"]:
        for beat_index, beat in enumerate(scene_beats(scene)):
            key = (scene["id"], beat_index)
            beat_lookup[key] = beat
            instruction = delivery_instruction(beat, speaker)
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
        configured_voice_seed = job.get("voice_seed")
        voice_seed = int(
            job.get("seed", 0) if configured_voice_seed is None else configured_voice_seed
        )
        torch.manual_seed(voice_seed + batch_start)
        wavs, sample_rate = model.generate_custom_voice(
            text=[task["text"] for task in batch],
            language=[job.get("language", "English")] * len(batch),
            speaker=[speaker] * len(batch),
            instruct=[task["instruction"] for task in batch],
            max_new_tokens=4096,
            do_sample=True,
        )
        for task, wav in zip(batch, wavs):
            audio = trim_outer_silence(wav, sample_rate)
            metrics = acoustic_metrics(audio, sample_rate, task["text"])
            candidates[task["key"]].append(
                {
                    "take": task["take"],
                    "audio": audio,
                    "metrics": metrics,
                    "performance_tier": performance_tier(metrics, beat_lookup[task["key"]]),
                    "score": score(metrics, beat_lookup[task["key"]]),
                }
            )
        print(
            f"Generated custom-voice candidates "
            f"{min(batch_start + len(batch), len(tasks))}/{len(tasks)}",
            flush=True,
        )

    output_dir = Path(job["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    selections = []
    for scene in job["scenes"]:
        parts: list[np.ndarray] = []
        for beat_index, beat in enumerate(scene_beats(scene)):
            if beat.get("pause_before_ms"):
                parts.append(
                    np.zeros(
                        round(sample_rate * beat["pause_before_ms"] / 1000),
                        dtype=np.float32,
                    )
                )
            selected = min(
                candidates[(scene["id"], beat_index)],
                key=lambda item: (item["performance_tier"], item["score"]),
            )
            parts.append(soften_edges(selected["audio"], sample_rate))
            if beat.get("pause_after_ms"):
                parts.append(
                    np.zeros(
                        round(sample_rate * beat["pause_after_ms"] / 1000),
                        dtype=np.float32,
                    )
                )
            selections.append(
                {
                    "scene_id": scene["id"],
                    "beat_index": beat_index,
                    "selected_take": selected["take"],
                    "performance_tier": selected["performance_tier"],
                    "score": round(float(selected["score"]), 3),
                    "target_wpm": beat["pace_wpm"],
                    "synthesis_target_wpm": max(70, min(180, int(beat["pace_wpm"]))),
                    **selected["metrics"],
                }
            )
        path = output_dir / f"{scene['id']}.raw.wav"
        sf.write(path, np.concatenate(parts), sample_rate, subtype="PCM_24")
        outputs.append({"scene_id": scene["id"], "path": str(path.resolve())})
    job_path.with_suffix(".result.json").write_text(
        json.dumps(
            {
                "sample_rate": sample_rate,
                "speaker": speaker,
                "outputs": outputs,
                "selections": selections,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
