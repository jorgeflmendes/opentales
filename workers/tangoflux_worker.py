from __future__ import annotations

import json
import sys
from pathlib import Path

import soundfile as sf
import torch
from tangoflux import TangoFluxInference


def main(job_path: Path) -> None:
    job = json.loads(job_path.read_text(encoding="utf-8"))
    model = TangoFluxInference(name=job["model"])
    output_dir = Path(job["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    for item in job["items"]:
        torch.manual_seed(item["seed"])
        audio = model.generate(
            item["prompt"],
            steps=item.get("steps", 50),
            duration=max(1, min(30, item["duration_s"])),
            guidance_scale=item.get("cfg_scale", 4.5),
        )
        path = output_dir / f"{item['id']}.wav"
        sf.write(path, audio.cpu().transpose(0, 1).numpy(), 44100, subtype="PCM_24")
        outputs.append({"id": item["id"], "path": str(path.resolve())})
    job_path.with_suffix(".result.json").write_text(
        json.dumps({"sample_rate": 44100, "outputs": outputs}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
