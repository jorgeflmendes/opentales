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


def scene_beats(scene: dict) -> list[dict]:
    return scene["performance_beats"]


def soften_edges(wav: np.ndarray, sample_rate: int) -> np.ndarray:
    output = np.asarray(wav, dtype=np.float32).reshape(-1).copy()
    length = min(len(output) // 2, round(sample_rate * 0.008))
    if length:
        output[:length] *= np.linspace(0, 1, length, dtype=np.float32)
        output[-length:] *= np.linspace(1, 0, length, dtype=np.float32)
    return output


def mfcc_signature(wav: np.ndarray, sample_rate: int) -> np.ndarray:
    mono = np.asarray(wav, dtype=np.float32).reshape(-1)
    trimmed, _ = librosa.effects.trim(mono, top_db=38)
    if len(trimmed) < 2048:
        trimmed = mono
    values = librosa.feature.mfcc(y=trimmed, sr=sample_rate, n_mfcc=20)[1:16]
    signature = np.median(values, axis=1)
    return signature / max(float(np.linalg.norm(signature)), 1e-9)


def acoustic_metrics(
    wav: np.ndarray,
    sample_rate: int,
    text: str,
    reference_signature: np.ndarray,
) -> dict[str, float]:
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
    timbre_similarity = float(np.dot(mfcc_signature(mono, sample_rate), reference_signature))
    return {
        "duration_s": round(duration, 3),
        "achieved_wpm": round(achieved_wpm, 2),
        "pitch_iqr_semitones": round(pitch_iqr, 2),
        "rms_spread_db": round(rms_spread, 2),
        "timbre_similarity": round(timbre_similarity, 5),
        "peak_dbfs": round(20 * np.log10(max(float(np.max(np.abs(mono))), 1e-9)), 2),
    }


def pace_correct(
    wav: np.ndarray,
    sample_rate: int,
    text: str,
    target_wpm: int,
    minimum_rate: float,
    maximum_rate: float,
) -> tuple[np.ndarray, float]:
    word_count = len(re.findall(r"\b[\w'-]+\b", text))
    duration = max(len(wav) / sample_rate, 0.001)
    achieved_wpm = word_count / (duration / 60)
    rate = float(np.clip(target_wpm / achieved_wpm, minimum_rate, maximum_rate))
    if abs(rate - 1) < 0.015 or len(wav) < 4096:
        return np.asarray(wav, dtype=np.float32), 1.0
    corrected = librosa.effects.time_stretch(
        np.asarray(wav, dtype=np.float32).reshape(-1), rate=rate
    )
    return corrected.astype(np.float32), rate


def candidate_score(metrics: dict[str, float], beat: dict) -> float:
    pace_error = abs(metrics["achieved_wpm"] - beat["pace_wpm"]) / 14
    timbre_penalty = max(0.0, 0.94 - metrics["timbre_similarity"]) * 12
    clipping_penalty = 4 if metrics["peak_dbfs"] > -0.1 else 0
    return pace_error + timbre_penalty + clipping_penalty


def main(job_path: Path) -> None:
    job = json.loads(job_path.read_text(encoding="utf-8"))
    model = Qwen3TTSModel.from_pretrained(
        job["model"],
        device_map="cuda:0",
        dtype=torch.bfloat16,
        attn_implementation=job.get("attention", "sdpa"),
    )

    global_reference_audio = job.get("reference_audio")
    global_reference_text = job.get("reference_text")
    global_prompt = None
    global_reference_signature = None

    if global_reference_audio and global_reference_text:
        global_prompt = model.create_voice_clone_prompt(
            ref_audio=global_reference_audio,
            ref_text=global_reference_text,
            x_vector_only_mode=False,
        )
        global_reference_audio_wav, global_reference_sr = librosa.load(
            global_reference_audio, sr=None, mono=True
        )
        global_reference_signature = mfcc_signature(global_reference_audio_wav, global_reference_sr)

    takes = int(job.get("takes_per_beat", 2))
    batch_size = int(job.get("batch_size", 6))
    tasks = []
    beat_lookup: dict[tuple[str, int], dict] = {}
    for scene in job["scenes"]:
        for beat_index, beat in enumerate(scene_beats(scene)):
            key = (scene["id"], beat_index)
            beat_lookup[key] = beat
            for take in range(takes):
                tasks.append(
                    {
                        "key": key,
                        "take": take,
                        "text": beat["text"],
                        "speaker_reference_audio": beat.get("speaker_reference_audio"),
                        "speaker_reference_text": beat.get("speaker_reference_text"),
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

        prompts = []
        signatures = []
        for task in batch:
            if task.get("speaker_reference_audio"):
                ref_audio = task["speaker_reference_audio"]
                prompts.append(
                    model.create_voice_clone_prompt(
                        ref_audio=ref_audio,
                        ref_text=task["speaker_reference_text"],
                        x_vector_only_mode=False,
                    )
                )
                ref_wav, ref_sr = librosa.load(ref_audio, sr=None, mono=True)
                signatures.append(mfcc_signature(ref_wav, ref_sr))
            else:
                prompts.append(global_prompt)
                signatures.append(global_reference_signature)

        wavs, sample_rate = model.generate_voice_clone(
            text=[task["text"] for task in batch],
            language=[job.get("language", "English")] * len(batch),
            voice_clone_prompt=prompts,  # Assuming model accepts a list of prompts if batch_size > 1
            max_new_tokens=4096,
            do_sample=True,
        )
        for task, wav, sig in zip(batch, wavs, signatures):
            beat = beat_lookup[task["key"]]
            audio, stretch_rate = pace_correct(
                np.asarray(wav, dtype=np.float32).reshape(-1),
                sample_rate,
                task["text"],
                beat["pace_wpm"],
                float(job.get("minimum_time_stretch", 0.82)),
                float(job.get("maximum_time_stretch", 1.05)),
            )
            metrics = acoustic_metrics(audio, sample_rate, task["text"], sig)
            candidates[task["key"]].append(
                {
                    "take": task["take"],
                    "audio": audio,
                    "stretch_rate": stretch_rate,
                    "metrics": metrics,
                    "score": candidate_score(metrics, beat),
                }
            )
        print(
            f"Generated cloned-voice candidates "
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
            options = candidates[(scene["id"], beat_index)]
            selected = min(options, key=lambda item: item["score"])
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
                    "score": round(float(selected["score"]), 3),
                    "target_wpm": beat["pace_wpm"],
                    "time_stretch_rate": round(float(selected["stretch_rate"]), 4),
                    **selected["metrics"],
                }
            )
        path = output_dir / f"{scene['id']}.raw.wav"
        sf.write(path, np.concatenate(parts), sample_rate, subtype="PCM_24")
        outputs.append({"scene_id": scene["id"], "path": str(path.resolve())})
    result = {
        "sample_rate": sample_rate,
        "reference_audio": job["reference_audio"],
        "reference_text": job["reference_text"],
        "outputs": outputs,
        "selections": selections,
    }
    job_path.with_suffix(".result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
