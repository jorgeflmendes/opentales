from __future__ import annotations

import json
import shutil
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np
import soundfile as sf
from acestep.handler import AceStepHandler
from acestep.inference import GenerationConfig, GenerationParams, generate_music
from acestep.llm_inference import LLMHandler


def _technical_score(path: Path) -> tuple[float, dict[str, float]]:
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
    envelope_frame = max(1, rate // 50)
    envelope_audio = mono[: len(mono) // envelope_frame * envelope_frame]
    envelope = np.sqrt(np.mean(envelope_audio.reshape(-1, envelope_frame) ** 2, axis=1) + 1e-12)
    envelope_delta = np.diff(np.log(envelope + 1e-6))
    forward_attack = float(np.percentile(envelope_delta, 99))
    abrupt_release = float(abs(np.percentile(envelope_delta, 1)))
    attack_bias = float(np.log((forward_attack + 1e-6) / (abrupt_release + 1e-6)))
    # Reject hard defects first; mildly favour an open, non-muffled spectrum.
    score = (
        -clipping * 500
        - dropout * 4
        + min(centroid, 3500) / 3500
        + high_band * 2
        + float(np.clip(attack_bias, -1, 1)) * 0.8
    )
    if peak < 0.03:
        score -= 2
    return score, {
        "peak": peak,
        "clipping_fraction": clipping,
        "dropout_fraction": dropout,
        "spectral_centroid_hz": centroid,
        "high_band_fraction": high_band,
        "forward_attack_bias": attack_bias,
    }


def _generate(
    dit: AceStepHandler,
    llm: LLMHandler,
    output_dir: Path,
    prompt: str,
    duration: float,
    seed: int,
    item: dict,
    job: dict,
) -> Path:
    params = GenerationParams(
        caption=prompt[:512],
        lyrics="[Instrumental]",
        instrumental=True,
        duration=max(10, duration),
        bpm=item.get("bpm"),
        keyscale=item.get("key") or "",
        inference_steps=item.get("steps", 50),
        guidance_scale=item.get("guidance_scale", job.get("guidance_scale", 7.0)),
        seed=seed,
        thinking=True,
        shift=item.get("shift", job.get("shift", 1.0)),
    )
    generation = generate_music(
        dit,
        llm,
        params,
        GenerationConfig(
            batch_size=1,
            use_random_seed=False,
            seeds=[seed],
            audio_format="wav",
        ),
        save_dir=str(output_dir / "_generated"),
    )
    if not generation.success:
        raise RuntimeError(generation.error)
    return Path(generation.audios[0]["path"])


def _render_groups(
    job: dict,
    dit: AceStepHandler,
    llm: LLMHandler,
    output_dir: Path,
) -> tuple[list[dict], list[dict]]:
    groups: OrderedDict[str, list[dict]] = OrderedDict()
    for item in job["items"]:
        groups.setdefault(item.get("continuity_group", item["id"]), []).append(item)
    outputs: list[dict] = []
    selections: list[dict] = []
    candidate_dir = output_dir / "_suite_candidates"
    candidate_dir.mkdir(parents=True, exist_ok=True)
    for group, items in groups.items():
        duration = sum(float(item["duration_s"]) for item in items)
        evolution = " Then evolve into: ".join(item["prompt"][:120] for item in items)
        prompt = (
            f"One continuous instrumental underscore suite. {evolution}. "
            "Seamless evolution, coherent recurring motif, full-bandwidth studio master, "
            "open high frequencies, controlled bass, natural forward instrumental attacks, "
            "no reversed or backmasked textures, no tape reversal, no vocals, no dialogue."
        )
        candidates = []
        for take in range(int(job.get("takes_per_group", 1))):
            seed = int(items[0]["seed"]) + take * 7919
            candidate = candidate_dir / f"{group}.take-{take + 1}.wav"
            if not candidate.exists():
                source = _generate(dit, llm, output_dir, prompt, duration, seed, items[0], job)
                shutil.copy2(source, candidate)
            score, metrics = _technical_score(candidate)
            candidates.append(
                {
                    "take": take + 1,
                    "seed": seed,
                    "path": str(candidate.resolve()),
                    "selection_score": score,
                    **metrics,
                }
            )
        selected = max(candidates, key=lambda value: value["selection_score"])
        suite, sample_rate = sf.read(selected["path"], dtype="float32", always_2d=True)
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
                "candidates": candidates,
            }
        )
        print(f"Selected BGM suite {group} take {selected['take']}", flush=True)
    return outputs, selections


def main(job_path: Path) -> None:
    job = json.loads(job_path.read_text(encoding="utf-8"))
    root = Path(job["project_root"]).resolve()
    checkpoints = root / "checkpoints"
    dit = AceStepHandler()
    llm = LLMHandler()
    dit.initialize_service(
        project_root=str(root),
        config_path=job["model"],
        device="cuda",
        offload_to_cpu=bool(job.get("offload_to_cpu", False)),
        offload_dit_to_cpu=bool(job.get("offload_dit_to_cpu", False)),
    )
    llm.initialize(
        checkpoint_dir=str(checkpoints),
        lm_model_path=job["lm_model"],
        backend=job.get("backend", "pt"),
        device="cuda",
    )
    output_dir = Path(job["output_dir"]).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    selections = []
    if job.get("group_render", False):
        outputs, selections = _render_groups(job, dit, llm, output_dir)
    else:
        outputs = []
        for item in job["items"]:
            source = _generate(
                dit,
                llm,
                output_dir,
                item["prompt"],
                item["duration_s"],
                item["seed"],
                item,
                job,
            )
            destination = output_dir / f"{item['id']}.wav"
            shutil.copy2(source, destination)
            outputs.append({"id": item["id"], "path": str(destination.resolve())})
    job_path.with_suffix(".result.json").write_text(
        json.dumps(
            {"sample_rate": 48000, "outputs": outputs, "selections": selections},
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
