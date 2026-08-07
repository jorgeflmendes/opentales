from __future__ import annotations

import json
import os
import sys
from pathlib import Path

_DLL_DIRECTORY_HANDLES: list[object] = []


def _configure_windows_cuda_dlls() -> None:
    """Expose CUDA DLLs installed by Python wheels to native extensions."""
    if os.name != "nt":
        return

    nvidia_packages = Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"
    dll_dirs = sorted(path.resolve() for path in nvidia_packages.glob("*/bin") if path.is_dir())
    if not dll_dirs:
        return

    os.environ["PATH"] = os.pathsep.join(
        [*(str(path) for path in dll_dirs), os.environ.get("PATH", "")]
    )
    add_dll_directory = getattr(os, "add_dll_directory", None)
    if add_dll_directory is not None:
        _DLL_DIRECTORY_HANDLES.extend(add_dll_directory(str(path)) for path in dll_dirs)


_configure_windows_cuda_dlls()

from faster_whisper import WhisperModel  # noqa: E402


def main(job_path: Path) -> None:
    job = json.loads(job_path.read_text(encoding="utf-8"))
    model = WhisperModel(job["model"], device="cuda", compute_type="float16")
    outputs = []
    for item in job["items"]:
        segments, _ = model.transcribe(
            item["path"],
            language=job.get("language", "en"),
            beam_size=5,
            word_timestamps=True,
            vad_filter=True,
            condition_on_previous_text=False,
            hallucination_silence_threshold=1.0,
        )
        words = []
        for segment in segments:
            for word in segment.words or []:
                # Whisper can repeat the preceding sentence into trailing silence with
                # collapsed timestamps. Such zero-duration tokens are not alignment
                # evidence and would create false WER failures.
                if word.end - word.start < 0.02:
                    continue
                words.append({"word": word.word.strip(), "start_s": word.start, "end_s": word.end})
        outputs.append({"scene_id": item["scene_id"], "words": words})
    job_path.with_suffix(".result.json").write_text(
        json.dumps({"outputs": outputs}, indent=2, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
