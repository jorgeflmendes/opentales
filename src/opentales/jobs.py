from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class WorkerError(RuntimeError):
    """Raised when an external background worker process fails, times out, or produces invalid output."""


def _output_id(item: dict[str, Any]) -> str | None:
    """Return the worker item's ``id`` or ``scene_id``."""
    value = item.get("id", item.get("scene_id"))
    return str(value) if value is not None else None


def _expected_outputs(job: dict[str, Any]) -> tuple[set[str], bool, bool]:
    """Return expected output ids and whether they must carry audio files.

    Workers fall into three current shapes:
    - TTS jobs use ``scenes`` and return ``scene_id`` plus a rendered path.
    - Generation/selection jobs use ``items`` with ``id`` and return either a path,
      candidates, or an explicit rejected selector item.
    - Alignment jobs use ``items`` with ``scene_id`` and return word timings only.
    """
    scenes = job.get("scenes")
    if isinstance(scenes, list):
        return (
            {
                str(scene["id"])
                for scene in scenes
                if isinstance(scene, dict) and scene.get("id") is not None
            },
            True,
            False,
        )

    items = job.get("items")
    if not isinstance(items, list):
        return set(), False, False
    if all(isinstance(item, dict) and "id" in item for item in items):
        return {str(item["id"]) for item in items}, False, True
    if all(isinstance(item, dict) and "scene_id" in item for item in items):
        return {str(item["scene_id"]) for item in items}, False, False
    return set(), False, False


def _path_exists(value: object) -> bool:
    """Return whether a worker-supplied path refers to a file."""
    return value is not None and Path(str(value)).is_file()


def _referenced_paths(value: object, location: str = "result") -> list[tuple[str, object]]:
    """Collect ``path`` fields from an untrusted worker result."""
    if isinstance(value, dict):
        paths: list[tuple[str, object]] = []
        for key, nested in value.items():
            nested_location = f"{location}.{key}"
            if key == "path" and nested is not None:
                paths.append((nested_location, nested))
            else:
                paths.extend(_referenced_paths(nested, nested_location))
        return paths
    if isinstance(value, list):
        paths = []
        for index, nested in enumerate(value):
            paths.extend(_referenced_paths(nested, f"{location}[{index}]"))
        return paths
    return []


def _validate_worker_result(job: dict[str, Any], result: dict[str, Any]) -> list[str]:
    """Validate worker output shape, identifiers, and referenced files."""
    errors: list[str] = []
    if not isinstance(result, dict):
        return ["worker result must be a JSON object"]

    outputs = result.get("outputs")
    expected_ids, scenes_require_path, items_require_path_or_candidates = _expected_outputs(job)
    if ("scenes" in job or "items" in job) and not isinstance(outputs, list):
        return ["worker result must contain an outputs list"]
    if not isinstance(outputs, list):
        return errors

    for location, path in _referenced_paths(result):
        if not _path_exists(path):
            errors.append(f"{location} does not exist: {path}")

    seen: list[str] = []
    for index, output in enumerate(outputs):
        if not isinstance(output, dict):
            errors.append(f"outputs[{index}] must be an object")
            continue
        identifier = _output_id(output)
        if identifier is None:
            errors.append(f"outputs[{index}] is missing id or scene_id")
        else:
            seen.append(identifier)

        accepted = output.get("accepted")
        path = output.get("path")
        candidates = output.get("candidates")

        if accepted is True:
            if not _path_exists(path):
                errors.append(
                    f"output {identifier or index!r} is accepted but has no existing path"
                )
        elif accepted is False:
            if path is not None and not _path_exists(path):
                errors.append(f"output {identifier or index!r} is rejected but has a missing path")
        elif path is not None and not _path_exists(path):
            errors.append(f"output {identifier or index!r} path does not exist: {path}")

        if candidates is not None:
            if not isinstance(candidates, list) or not candidates:
                errors.append(f"output {identifier or index!r} candidates must be a non-empty list")
            else:
                for candidate_index, candidate in enumerate(candidates):
                    if not isinstance(candidate, dict):
                        errors.append(
                            f"output {identifier or index!r} candidate {candidate_index} "
                            "must be an object"
                        )
                        continue
                    candidate_path = candidate.get("path")
                    if not _path_exists(candidate_path):
                        errors.append(
                            f"output {identifier or index!r} candidate {candidate_index} "
                            f"path does not exist: {candidate_path}"
                        )

        if scenes_require_path and not _path_exists(path):
            errors.append(f"scene output {identifier or index!r} must have an existing path")
        if (
            items_require_path_or_candidates
            and accepted is not False
            and path is None
            and candidates is None
        ):
            errors.append(
                f"item output {identifier or index!r} must have a path, candidates, "
                "or accepted=false"
            )

    duplicate_ids = {identifier for identifier in seen if seen.count(identifier) > 1}
    if duplicate_ids:
        errors.append(f"worker result contains duplicate output ids: {sorted(duplicate_ids)}")
    if expected_ids:
        actual_ids = set(seen)
        missing = sorted(expected_ids - actual_ids)
        unexpected = sorted(actual_ids - expected_ids)
        if missing:
            errors.append(f"worker result missing outputs: {missing}")
        if unexpected:
            errors.append(f"worker result has unexpected outputs: {unexpected}")
    return errors


def run_worker(
    python: Path | str,
    worker: Path,
    job: dict[str, Any],
    job_file: Path,
    *,
    cwd: Path | None = None,
    offline: bool = True,
    timeout_s: int | float | None = None,
    max_retries: int = 3,
) -> dict[str, Any]:
    """Run an isolated worker and return its validated JSON result."""
    job_file.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(job, indent=2, ensure_ascii=False)
    result_file = job_file.with_suffix(".result.json")
    if job_file.exists() and result_file.exists():
        try:
            previous_job = json.loads(job_file.read_text(encoding="utf-8"))
            previous_result = json.loads(result_file.read_text(encoding="utf-8"))
            if previous_job == job and not _validate_worker_result(job, previous_result):
                return previous_result
        except (OSError, ValueError, TypeError, KeyError) as error:
            logger.warning(
                "Failed to read cache for %s (%s). Proceeding with fresh generation.",
                worker.name,
                error,
            )
    job_file.write_text(serialized, encoding="utf-8")
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    if offline:
        env.update(
            {
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "HF_DATASETS_OFFLINE": "1",
                "HF_HUB_DISABLE_TELEMETRY": "1",
            }
        )

    last_error = None

    for attempt in range(max_retries):
        try:
            process = subprocess.run(
                [str(python), str(worker.resolve()), str(job_file.resolve())],
                cwd=cwd,
                env=env,
                text=True,
                encoding="utf-8",
                errors="replace",
                capture_output=True,
                check=False,
                timeout=timeout_s,
            )
            if process.returncode == 0:
                break
            last_error = (
                f"Worker {worker.name} failed ({process.returncode}).\n"
                f"stdout:\n{process.stdout[-4000:]}\nstderr:\n{process.stderr[-4000:]}"
            )
        except subprocess.TimeoutExpired as error:
            last_error = (
                f"Worker {worker.name} exceeded timeout of {timeout_s}s.\n"
                f"stdout:\n{(error.stdout or '')[-4000:]}\n"
                f"stderr:\n{(error.stderr or '')[-4000:]}"
            )

        if attempt < max_retries - 1:
            time.sleep(2**attempt)
    else:
        raise WorkerError(last_error or f"Worker {worker.name} failed.")

    if not result_file.exists():
        raise WorkerError(f"Worker {worker.name} did not produce {result_file}")
    result = json.loads(result_file.read_text(encoding="utf-8"))
    errors = _validate_worker_result(job, result)
    if errors:
        message = "; ".join(errors)
        raise WorkerError(f"Worker {worker.name} produced an invalid result: {message}")
    return result


def current_python() -> Path:
    """Return the active Python executable."""
    return Path(sys.executable)
