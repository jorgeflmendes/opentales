from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

import soundfile as sf
import torch
from moss_soundeffect_v2 import MossSoundEffectPipeline


def main(job_path: Path) -> None:
    job = json.loads(job_path.read_text(encoding="utf-8"))
    pipe = MossSoundEffectPipeline.from_pretrained(
        job["model"],
        torch_dtype=torch.bfloat16,
        device="cuda",
        local_files_only=job.get("local_files_only", False),
    )
    output_dir = Path(job["output_dir"])
    candidate_dir = output_dir / "_candidates"
    candidate_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    for item in job["items"]:
        candidates = []
        for take in range(int(item.get("takes", 1))):
            seed = int(item["seed"]) + take * 7919
            path = candidate_dir / f"{item['id']}.take-{take + 1}.wav"
            if path.exists():
                candidates.append({"take": take + 1, "seed": seed, "path": str(path.resolve())})
                print(f"Reused {path.name}", flush=True)
                continue
            audio = pipe(
                prompt=item["prompt"],
                negative_prompt=item.get("negative_prompt", ""),
                seconds=item["duration_s"],
                num_inference_steps=item.get("steps", 100),
                cfg_scale=item.get("cfg_scale", 4.0),
                sigma_shift=item.get("sigma_shift", 5.0),
                seed=seed,
            )
            waveform = audio[0].detach().float().cpu().numpy().T
            sf.write(path, waveform, pipe.sample_rate, subtype="PCM_24")
            candidates.append({"take": take + 1, "seed": seed, "path": str(path.resolve())})
        outputs.append(
            {
                "id": item["id"],
                "prompt": item["prompt"],
                "candidates": candidates,
            }
        )
        print(f"Generated {item['id']} ({len(candidates)} take(s))", flush=True)
    job_path.with_suffix(".result.json").write_text(
        json.dumps(
            {"sample_rate": pipe.sample_rate, "outputs": outputs},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
