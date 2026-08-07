from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from transformers import ClapModel, ClapProcessor


def acoustic_penalty(audio: np.ndarray) -> dict[str, float]:
    mono = np.mean(audio, axis=1) if audio.ndim == 2 else audio
    peak = float(np.max(np.abs(mono)))
    dc = float(abs(np.mean(mono)))
    frame = 2048
    usable = mono[: len(mono) // frame * frame]
    if len(usable):
        rms = np.sqrt(np.mean(usable.reshape(-1, frame) ** 2, axis=1))
        dropout = float(np.mean(rms < 1e-5))
    else:
        dropout = 1.0
    clipping = float(np.mean(np.abs(mono) > 0.995))
    penalty = clipping * 200 + dropout * 0.5 + dc * 8
    if peak < 0.02:
        penalty += 1
    return {
        "penalty": penalty,
        "peak": peak,
        "clipping_fraction": clipping,
        "dropout_fraction": dropout,
        "dc_offset": dc,
    }


def main(job_path: Path) -> None:
    job = json.loads(job_path.read_text(encoding="utf-8"))
    processor = ClapProcessor.from_pretrained(
        job["model"], local_files_only=job.get("local_files_only", True)
    )
    model = (
        ClapModel.from_pretrained(job["model"], local_files_only=job.get("local_files_only", True))
        .to("cuda")
        .eval()
    )
    prompts = [item["prompt"] for item in job["items"]]
    defect_labels = job.get("defect_labels", [])
    text_inputs = processor(text=prompts + defect_labels, return_tensors="pt", padding=True)
    text_inputs = {key: value.to("cuda") for key, value in text_inputs.items()}
    with torch.inference_mode():
        text_features = model.get_text_features(**text_inputs).pooler_output
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

    output_dir = Path(job["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    selected_outputs = []
    for index, item in enumerate(job["items"]):
        candidates = item.get("candidates")
        if not candidates and item.get("path"):
            candidates = [{"take": 1, "seed": item.get("seed", 0), "path": item["path"]}]
        if not candidates:
            raise ValueError(f"selector item {item.get('id', index)!r} has no candidates")
        scored = []
        for candidate in candidates:
            candidate_path = Path(candidate["path"])
            if not candidate_path.is_file():
                raise FileNotFoundError(f"candidate audio not found: {candidate_path}")
            audio, sample_rate = sf.read(candidate_path, dtype="float32", always_2d=True)
            mono = np.mean(audio, axis=1)
            if sample_rate != 48000:
                count = round(len(mono) * 48000 / sample_rate)
                mono = np.interp(
                    np.arange(count) * sample_rate / 48000,
                    np.arange(len(mono)),
                    mono,
                ).astype(np.float32)
                sample_rate = 48000
            audio_inputs = processor(
                audio=mono,
                sampling_rate=sample_rate,
                return_tensors="pt",
            )
            audio_inputs = {key: value.to("cuda") for key, value in audio_inputs.items()}
            with torch.inference_mode():
                audio_features = model.get_audio_features(**audio_inputs).pooler_output
                audio_features = audio_features / audio_features.norm(dim=-1, keepdim=True)
                semantic = float((audio_features @ text_features[index].unsqueeze(-1)).item())
                defect_similarity = (
                    max(
                        float((audio_features @ feature.unsqueeze(-1)).item())
                        for feature in text_features[len(prompts) :]
                    )
                    if defect_labels
                    else 0.0
                )
            quality = acoustic_penalty(audio)
            semantic_margin = semantic - defect_similarity
            score = semantic_margin - quality["penalty"]
            scored.append(
                {
                    **candidate,
                    "semantic_similarity": round(semantic, 5),
                    "max_defect_similarity": round(defect_similarity, 5),
                    "semantic_margin": round(semantic_margin, 5),
                    "selection_score": round(score, 5),
                    **{key: round(value, 7) for key, value in quality.items()},
                }
            )
        selected = max(scored, key=lambda value: value["selection_score"])
        accepted = selected["semantic_similarity"] >= job.get(
            "minimum_semantic_similarity", 0.15
        ) and selected["semantic_margin"] >= job.get("minimum_semantic_margin", -1.0)
        destination = output_dir / f"{item['id']}.wav"
        if accepted:
            shutil.copy2(selected["path"], destination)
        selected_outputs.append(
            {
                "id": item["id"],
                "path": str(destination.resolve()) if accepted else None,
                "accepted": accepted,
                "selected_take": selected["take"],
                "candidates": scored,
            }
        )
        print(
            f"{'Selected' if accepted else 'Rejected'} {item['id']} take {selected['take']} "
            f"(score {selected['selection_score']:.4f})",
            flush=True,
        )
    job_path.with_suffix(".result.json").write_text(
        json.dumps({"outputs": selected_outputs}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
