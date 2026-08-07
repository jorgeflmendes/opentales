from __future__ import annotations

import json
import shutil
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
INSPIREMUSIC_ROOT = ROOT / "vendor" / "FunMusic"
sys.path.insert(0, str(INSPIREMUSIC_ROOT))
sys.path.insert(0, str(INSPIREMUSIC_ROOT / "third_party" / "Matcha-TTS"))


def extend_with_crossfade(audio: np.ndarray, samples: int, crossfade: int) -> np.ndarray:
    if len(audio) >= samples:
        return audio[:samples].copy()
    crossfade = min(crossfade, max(0, len(audio) // 4))
    output = audio.copy()
    while len(output) < samples:
        remaining = samples - len(output)
        if crossfade and remaining > crossfade:
            fade_out = np.linspace(1, 0, crossfade, dtype=np.float32)[:, None]
            fade_in = 1 - fade_out
            joined = output[-crossfade:] * fade_out + audio[:crossfade] * fade_in
            output = np.concatenate((output[:-crossfade], joined, audio[crossfade:]), axis=0)
        else:
            output = np.concatenate((output, audio[:remaining]), axis=0)
    return output[:samples]


def technical_score(path: Path) -> tuple[float, dict[str, float]]:
    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    mono = np.mean(audio, axis=1)
    peak = float(np.max(np.abs(mono)))
    clipping = float(np.mean(np.abs(mono) > 0.995))
    frame = max(1, rate // 10)
    usable = mono[: len(mono) // frame * frame]
    rms = np.sqrt(np.mean(usable.reshape(-1, frame) ** 2, axis=1) + 1e-12)
    dropout = float(np.mean(rms < 1e-4))
    spectrum = np.abs(np.fft.rfft(mono[: min(len(mono), rate * 60)]))
    frequencies = np.fft.rfftfreq(min(len(mono), rate * 60), 1 / rate)
    total = float(np.sum(spectrum) + 1e-12)
    centroid = float(np.sum(frequencies * spectrum) / total)
    high_band = float(np.sum(spectrum[frequencies >= 6000]) / total)
    score = -clipping * 700 - dropout * 5 + min(centroid, 4000) / 4000 + high_band * 3
    if clipping > 0:
        score -= 100
    if peak < 0.03:
        score -= 3
    return score, {
        "peak": peak,
        "clipping_fraction": clipping,
        "dropout_fraction": dropout,
        "spectral_centroid_hz": centroid,
        "high_band_fraction": high_band,
    }


def main(job_path: Path) -> None:
    from inspiremusic.cli.inference import InspireMusicModel

    job = json.loads(job_path.read_text(encoding="utf-8"))
    output_dir = Path(job["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    candidate_dir = output_dir / "_suite_candidates"
    candidate_dir.mkdir(parents=True, exist_ok=True)
    groups: OrderedDict[str, list[dict]] = OrderedDict()
    for item in job["items"]:
        groups.setdefault(item["continuity_group"], []).append(item)
    max_duration = max(
        sum(float(item["duration_s"]) for item in items) for items in groups.values()
    )
    generation_duration = min(max_duration, float(job.get("max_generation_duration_s", 40)))
    model = InspireMusicModel(
        model_name="InspireMusic-1.5B-Long",
        model_dir=job["model"],
        min_generate_audio_seconds=1,
        max_generate_audio_seconds=generation_duration,
        sample_rate=24000,
        output_sample_rate=48000,
        load_jit=False,
        load_onnx=False,
        dtype="fp16",
        fast=False,
        fp16=True,
        gpu=0,
        result_dir=str(candidate_dir),
        hub="huggingface",
    )
    outputs = []
    selections = []
    for group, items in groups.items():
        duration = sum(float(item["duration_s"]) for item in items)
        take_duration = min(duration, generation_duration)
        evolution = " Then evolve into: ".join(item["prompt"][:150] for item in items)
        prompt = (
            "Instrumental underscore for a voice-led production. "
            f"{evolution}. Coherent recurring "
            "motif, natural forward attacks, no vocals, no speech, no reversed textures, "
            "leave spectral space for narration."
        )
        candidates = []
        for take in range(int(job.get("takes_per_group", 2))):
            seed = int(items[0]["seed"]) + take * 7919
            candidate = candidate_dir / f"{group}.take-{take + 1}.wav"
            if not candidate.exists():
                torch.manual_seed(seed)
                generated = model.inference(
                    task="text-to-music",
                    text=prompt,
                    chorus="verse",
                    time_start=0,
                    time_end=take_duration,
                    output_fn=f"{group}.take-{take + 1}",
                    fade_out_duration=1.5,
                    output_format="wav",
                    fade_out_mode=True,
                    trim=False,
                )
                if Path(generated).resolve() != candidate.resolve():
                    shutil.copy2(generated, candidate)
            item_score, item_metrics = technical_score(candidate)
            candidates.append(
                {
                    "take": take + 1,
                    "seed": seed,
                    "path": str(candidate.resolve()),
                    "selection_score": item_score,
                    **item_metrics,
                }
            )
        selected = max(candidates, key=lambda item: item["selection_score"])
        suite, sample_rate = sf.read(selected["path"], dtype="float32", always_2d=True)
        suite = extend_with_crossfade(
            suite,
            round(duration * sample_rate),
            round(min(4.0, take_duration / 5) * sample_rate),
        )
        cursor = 0
        for item in items:
            samples = round(float(item["duration_s"]) * sample_rate)
            segment = suite[cursor : cursor + samples]
            if len(segment) < samples:
                segment = np.pad(segment, ((0, samples - len(segment)), (0, 0)))
            destination = output_dir / f"{item['id']}.wav"
            sf.write(destination, segment, sample_rate, subtype="PCM_24")
            outputs.append({"id": item["id"], "path": str(destination.resolve())})
            cursor += samples
        selections.append(
            {
                "continuity_group": group,
                "selected_take": selected["take"],
                "duration_s": duration,
                "generated_duration_s": take_duration,
                "candidates": candidates,
            }
        )
        print(f"Selected InspireMusic suite {group} take {selected['take']}", flush=True)

    job_path.with_suffix(".result.json").write_text(
        json.dumps(
            {"sample_rate": 48000, "outputs": outputs, "selections": selections},
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
