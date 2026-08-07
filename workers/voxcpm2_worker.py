from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
from voxcpm import VoxCPM

REFERENCE_TEXT = (
    "Every story has its own rhythm, from a quiet opening to the moment when an idea becomes clear."
)


def metrics(audio: np.ndarray, sample_rate: int, text: str) -> dict[str, float]:
    mono = np.asarray(audio, dtype=np.float32).reshape(-1)
    duration = max(len(mono) / sample_rate, 0.001)
    words = len(re.findall(r"\b[\w'-]+\b", text))
    rms = librosa.feature.rms(y=mono, frame_length=2048, hop_length=512)[0]
    rms_db = librosa.amplitude_to_db(rms, ref=1.0)
    active = rms_db[rms_db > -55]
    spread = float(np.percentile(active, 90) - np.percentile(active, 10)) if len(active) else 0.0
    f0, _, _ = librosa.pyin(
        mono,
        fmin=librosa.note_to_hz("C2"),
        fmax=librosa.note_to_hz("F4"),
        sr=sample_rate,
        frame_length=2048,
        hop_length=512,
    )
    voiced = f0[np.isfinite(f0)]
    pitch_iqr = 0.0
    median_f0 = 0.0
    if len(voiced) > 8:
        median_f0 = float(np.median(voiced))
        semitones = 12 * np.log2(voiced / np.median(voiced))
        pitch_iqr = float(np.percentile(semitones, 75) - np.percentile(semitones, 25))
    return {
        "duration_s": round(duration, 3),
        "achieved_wpm": round(words / (duration / 60), 2),
        "pitch_iqr_semitones": round(pitch_iqr, 2),
        "median_f0_hz": round(median_f0, 2),
        "rms_spread_db": round(spread, 2),
        "peak_dbfs": round(20 * np.log10(max(float(np.max(np.abs(mono))), 1e-9)), 2),
    }


def score(
    item: dict[str, float], target_wpm: int = 108, target_f0_hz: float | None = None
) -> float:
    pitch_identity_penalty = 0.0
    if target_f0_hz and item["median_f0_hz"] > 0:
        pitch_identity_penalty = abs(12 * np.log2(item["median_f0_hz"] / target_f0_hz)) / 2
    return (
        abs(item["achieved_wpm"] - target_wpm) / 20
        + pitch_identity_penalty
        + max(0.0, item["pitch_iqr_semitones"] - 5.0) / 0.5
        + max(0.0, item["rms_spread_db"] - 22.0) / 2
        + (8 if item["peak_dbfs"] > -0.1 else 0)
    )


def grouped_units(scene: dict) -> list[dict]:
    beats = scene.get("performance_beats") or []
    if not beats:
        return [
            {
                "text": scene["narration"],
                "pause_before_ms": 0,
                "pause_after_ms": 0,
                "speaker": None,
                "speaker_reference_audio": None,
                "speaker_reference_text": None,
                "voice_persona": None,
                "pace_wpm": scene.get("pace_wpm", 108),
            }
        ]
    groups: list[dict] = []
    texts: list[str] = []
    word_count = 0
    pace_total = 0
    before = 0
    current_speaker = None
    current_speaker_reference = None
    current_speaker_reference_text = None
    current_persona = None

    for index, beat in enumerate(beats):
        beat_speaker = beat.get("speaker")
        beat_reference = beat.get("speaker_reference_audio")
        beat_reference_text = beat.get("speaker_reference_text")
        beat_persona = beat.get("voice_persona")

        is_last = index == len(beats) - 1
        if texts and (
            beat_speaker != current_speaker
            or beat_reference != current_speaker_reference
            or beat_reference_text != current_speaker_reference_text
            or beat_persona != current_persona
        ):
            groups.append(
                {
                    "text": " ".join(texts),
                    "pause_before_ms": before,
                    "pause_after_ms": 0,  # Intentionally 0 here to keep it attached to the beat
                    "speaker": current_speaker,
                    "speaker_reference_audio": current_speaker_reference,
                    "speaker_reference_text": current_speaker_reference_text,
                    "voice_persona": current_persona,
                    "pace_wpm": round(pace_total / max(word_count, 1)),
                }
            )
            texts = []
            word_count = 0
            pace_total = 0
            before = 0

        if not texts:
            before = int(beat.get("pause_before_ms", 0))
            current_speaker = beat_speaker
            current_speaker_reference = beat_reference
            current_speaker_reference_text = beat_reference_text
            current_persona = beat_persona

        texts.append(beat["text"])
        beat_words = len(beat["text"].split())
        word_count += beat_words
        pace_total += int(beat.get("pace_wpm", scene.get("pace_wpm", 108))) * beat_words
        pause = int(beat.get("pause_after_ms", 0))

        if word_count >= 45 or pause >= 900 or is_last:
            groups.append(
                {
                    "text": " ".join(texts),
                    "pause_before_ms": before,
                    "pause_after_ms": pause,
                    "speaker": current_speaker,
                    "speaker_reference_audio": current_speaker_reference,
                    "speaker_reference_text": current_speaker_reference_text,
                    "voice_persona": current_persona,
                    "pace_wpm": round(pace_total / max(word_count, 1)),
                }
            )
            texts = []
            word_count = 0
            pace_total = 0
            current_speaker = None
            current_speaker_reference = None
            current_speaker_reference_text = None
            current_persona = None

    return groups


def synthesize(
    model: VoxCPM,
    text: str,
    *,
    reference_audio: str | None,
    reference_text: str | None,
    cfg_value: float,
    inference_steps: int,
) -> np.ndarray:
    return model.generate(
        text=text,
        prompt_wav_path=reference_audio if reference_text else None,
        prompt_text=reference_text,
        reference_wav_path=reference_audio,
        cfg_value=cfg_value,
        inference_timesteps=inference_steps,
        normalize=True,
        retry_badcase=True,
        retry_badcase_max_times=5,
    ).astype(np.float32)


def main(job_path: Path) -> None:
    job = json.loads(job_path.read_text(encoding="utf-8"))
    output_dir = Path(job["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    model = VoxCPM.from_pretrained(
        job["model"],
        load_denoiser=False,
        local_files_only=job.get("local_files_only", True),
        optimize=True,
        device="cuda",
    )
    sample_rate = int(model.tts_model.config.audio_vae_config.out_sample_rate)
    cfg_value = float(job.get("cfg_value", 2.0))
    inference_steps = int(job.get("inference_steps", 20))

    outputs = []
    selections = []
    takes = int(job.get("takes_per_beat", 3))
    configured_voice_seed = job.get("voice_seed")
    voice_seed = int(job.get("seed", 0) if configured_voice_seed is None else configured_voice_seed)
    target_f0_hz = float(job["target_f0_hz"]) if job.get("target_f0_hz") is not None else None
    minimum_time_stretch = float(job.get("minimum_time_stretch", 0.82))
    maximum_time_stretch = float(job.get("maximum_time_stretch", 1.05))
    enable_time_stretch = bool(job.get("enable_time_stretch", False))

    global_reference_audio = job.get("reference_audio")
    global_reference_text = job.get("reference_text")
    reference_selection = None
    if not global_reference_audio and not global_reference_text:
        candidates = []
        reference_dir = output_dir / "_reference_candidates"
        reference_dir.mkdir(parents=True, exist_ok=True)
        for take in range(int(job.get("reference_audition_takes", 6))):
            torch.manual_seed(voice_seed + take * 7919)
            audio = synthesize(
                model,
                REFERENCE_TEXT,
                reference_audio=None,
                reference_text=None,
                cfg_value=cfg_value,
                inference_steps=inference_steps,
            )
            path = reference_dir / f"reference.take-{take + 1}.wav"
            sf.write(path, audio, sample_rate, subtype="PCM_24")
            item_metrics = metrics(audio, sample_rate, REFERENCE_TEXT)
            candidates.append(
                {
                    "take": take + 1,
                    "path": str(path.resolve()),
                    "score": score(item_metrics, target_f0_hz=target_f0_hz),
                    **item_metrics,
                }
            )
        if candidates:
            reference_selection = min(candidates, key=lambda item: item["score"])
            global_reference_audio = reference_selection["path"]
            global_reference_text = REFERENCE_TEXT

    for scene_index, scene in enumerate(job["scenes"]):
        parts: list[np.ndarray] = []
        for unit_index, unit in enumerate(grouped_units(scene)):
            if unit["pause_before_ms"]:
                parts.append(
                    np.zeros(
                        round(sample_rate * unit["pause_before_ms"] / 1000),
                        dtype=np.float32,
                    )
                )

            unit_ref_audio = unit.get("speaker_reference_audio")
            if unit_ref_audio:
                unit_ref_audio = str(Path(unit_ref_audio).resolve())
                unit_ref_text = unit["speaker_reference_text"]
            else:
                unit_ref_audio = global_reference_audio
                unit_ref_text = global_reference_text

            candidates = []
            for take in range(takes):
                torch.manual_seed(
                    int(job.get("seed", 0)) + scene_index * 100003 + unit_index * 1009 + take * 7919
                )
                audio = synthesize(
                    model,
                    unit["text"],
                    reference_audio=unit_ref_audio,
                    reference_text=unit_ref_text,
                    cfg_value=cfg_value,
                    inference_steps=inference_steps,
                )
                item_metrics = metrics(audio, sample_rate, unit["text"])
                candidates.append(
                    {
                        "take": take + 1,
                        "audio": audio,
                        "score": score(
                            item_metrics,
                            target_wpm=int(unit["pace_wpm"]),
                            target_f0_hz=target_f0_hz,
                        ),
                        "metrics": item_metrics,
                    }
                )
            selected = min(candidates, key=lambda item: item["score"])
            raw_metrics = selected["metrics"]
            stretch_rate = 1.0
            if enable_time_stretch:
                stretch_rate = float(
                    np.clip(
                        int(unit["pace_wpm"]) / max(raw_metrics["achieved_wpm"], 1),
                        minimum_time_stretch,
                        maximum_time_stretch,
                    )
                )
            selected_audio = selected["audio"]
            if abs(stretch_rate - 1.0) > 0.01:
                selected_audio = librosa.effects.time_stretch(selected_audio, rate=stretch_rate)
            final_metrics = metrics(selected_audio, sample_rate, unit["text"])
            parts.append(selected_audio)
            if unit["pause_after_ms"]:
                parts.append(
                    np.zeros(
                        round(sample_rate * unit["pause_after_ms"] / 1000),
                        dtype=np.float32,
                    )
                )
            selections.append(
                {
                    "scene_id": scene["id"],
                    "unit_index": unit_index,
                    "selected_take": selected["take"],
                    "score": round(float(selected["score"]), 3),
                    "target_wpm": int(unit["pace_wpm"]),
                    "time_stretch_rate": round(stretch_rate, 4),
                    "raw_metrics": raw_metrics,
                    **final_metrics,
                }
            )
            print(
                f"Generated {scene['id']} unit {unit_index + 1} ({takes} takes)",
                flush=True,
            )
        path = output_dir / f"{scene['id']}.raw.wav"
        sf.write(path, np.concatenate(parts), sample_rate, subtype="PCM_24")
        outputs.append({"scene_id": scene["id"], "path": str(path.resolve())})

    job_path.with_suffix(".result.json").write_text(
        json.dumps(
            {
                "sample_rate": sample_rate,
                "reference_audio": global_reference_audio,
                "reference_text": global_reference_text,
                "reference_selection": reference_selection,
                "voice_identity": {
                    "seed": voice_seed,
                    "locked": True,
                    "time_stretch_enabled": enable_time_stretch,
                    "reference_generated": reference_selection is not None,
                    "reference_take": (
                        reference_selection["take"] if reference_selection is not None else None
                    ),
                },
                "outputs": outputs,
                "selections": selections,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
