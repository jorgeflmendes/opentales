from __future__ import annotations

import json
import sys
from pathlib import Path

import soundfile as sf
import torch
from stable_audio_3 import StableAudioModel
from stable_audio_3.loading_utils import load_diffusion_cond


def load_model(value: str, *, local_files_only: bool = True) -> StableAudioModel:
    path = Path(value)
    if not path.is_dir():
        if local_files_only:
            raise FileNotFoundError(
                f"Stable Audio model must be a local directory when local_files_only=true: {value}"
            )
        return StableAudioModel.from_pretrained(value, device="cuda", model_half=True)
    config = json.loads((path / "model_config.json").read_text(encoding="utf-8"))
    for conditioner in config["model"]["conditioning"]["configs"]:
        if conditioner["type"] != "t5gemma":
            continue
        settings = conditioner["config"]
        settings.pop("repo_id", None)
        settings.pop("subfolder", None)
        settings["model_path"] = str((path / "t5gemma-b-b-ul2").resolve())
    raw_model = load_diffusion_cond(
        config,
        str(path / "model.safetensors"),
        device="cuda",
        model_half=True,
    )
    raw_model.use_lora = False
    raw_model.lora_names = []
    return StableAudioModel(raw_model, config, "cuda", True)


def main(job_path: Path) -> None:
    job = json.loads(job_path.read_text(encoding="utf-8"))
    model = load_model(job["model"], local_files_only=job.get("local_files_only", True))
    sample_rate = int(model.model.sample_rate)
    output_dir = Path(job["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    for item in job["items"]:
        candidates = []
        takes = int(item.get("takes", 1))
        inpaint_audio = None
        if item.get("inpaint_audio"):
            source, source_rate = sf.read(item["inpaint_audio"], dtype="float32", always_2d=True)
            target_samples = round(float(item["duration_s"]) * source_rate)
            if len(source) < target_samples:
                source = torch.nn.functional.pad(
                    torch.from_numpy(source.T),
                    (0, target_samples - len(source)),
                )
            else:
                source = torch.from_numpy(source[:target_samples].T)
            inpaint_audio = (source_rate, source)
        for take in range(takes):
            seed = int(item["seed"]) + take * 7919
            audio = model.generate(
                prompt=item["prompt"],
                negative_prompt=item.get("negative_prompt") or None,
                duration=item["duration_s"],
                steps=item.get("steps", 8),
                cfg_scale=item.get("cfg_scale", 1.0),
                seed=seed,
                inpaint_audio=inpaint_audio,
                inpaint_mask_start_seconds=item.get("inpaint_start_s"),
                inpaint_mask_end_seconds=item.get("inpaint_end_s"),
                chunked_decode=True,
            )[0]
            path = (
                output_dir / f"{item['id']}.wav"
                if takes == 1
                else output_dir / "_candidates" / f"{item['id']}.take-{take + 1}.wav"
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(
                path,
                audio.detach().float().cpu().transpose(0, 1).numpy(),
                sample_rate,
            )
            candidates.append({"take": take + 1, "seed": seed, "path": str(path.resolve())})
        output = {
            "id": item["id"],
            "prompt": item["prompt"],
            "candidates": candidates,
        }
        if takes == 1:
            output["path"] = candidates[0]["path"]
        outputs.append(output)
    job_path.with_suffix(".result.json").write_text(
        json.dumps({"sample_rate": sample_rate, "outputs": outputs}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
