from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from opentales.jobs import WorkerError, run_worker


def _worker_script(path: Path, body: str) -> Path:
    path.write_text(body, encoding="utf-8")
    return path


def test_invalid_cached_candidate_result_is_ignored_and_rerun(tmp_path: Path):
    job = {"items": [{"id": "sfx-01"}]}
    job_file = tmp_path / "job.json"
    result_file = job_file.with_suffix(".result.json")
    job_file.write_text(json.dumps(job), encoding="utf-8")
    result_file.write_text(
        json.dumps(
            {
                "outputs": [
                    {
                        "id": "sfx-01",
                        "prompt": "door",
                        "candidates": [
                            {"take": 1, "seed": 1, "path": str(tmp_path / "missing.wav")}
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    worker = _worker_script(
        tmp_path / "worker.py",
        """
import json
import sys
from pathlib import Path
job_path = Path(sys.argv[1])
out = job_path.parent / 'rendered.wav'
out.write_bytes(b'audio')
job_path.with_suffix('.result.json').write_text(
    json.dumps({'outputs': [{'id': 'sfx-01', 'path': str(out)}]}),
    encoding='utf-8',
)
""".strip(),
    )

    result = run_worker(sys.executable, worker, job, job_file, timeout_s=5)

    assert result["outputs"][0]["path"].endswith("rendered.wav")


def test_fresh_malformed_item_result_fails(tmp_path: Path):
    job = {"items": [{"id": "sfx-01"}]}
    job_file = tmp_path / "job.json"
    worker = _worker_script(
        tmp_path / "worker.py",
        """
import json
import sys
from pathlib import Path
job_path = Path(sys.argv[1])
job_path.with_suffix('.result.json').write_text(
    json.dumps({'outputs': [{'id': 'sfx-01'}]}),
    encoding='utf-8',
)
""".strip(),
    )

    with pytest.raises(WorkerError, match="path, candidates, or accepted=false"):
        run_worker(sys.executable, worker, job, job_file, timeout_s=5)


def test_rejected_selector_output_without_path_is_valid(tmp_path: Path):
    job = {"items": [{"id": "sfx-01"}]}
    job_file = tmp_path / "job.json"
    worker = _worker_script(
        tmp_path / "worker.py",
        """
import json
import sys
from pathlib import Path
job_path = Path(sys.argv[1])
job_path.with_suffix('.result.json').write_text(
    json.dumps({'outputs': [{'id': 'sfx-01', 'accepted': False, 'path': None}]}),
    encoding='utf-8',
)
""".strip(),
    )

    result = run_worker(sys.executable, worker, job, job_file, timeout_s=5)

    assert result["outputs"][0]["accepted"] is False


def test_worker_timeout_becomes_worker_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    job_file = tmp_path / "job.json"

    def raise_timeout(*args, **kwargs):
        timeout = kwargs.get("timeout")
        assert isinstance(timeout, (int, float))
        raise subprocess.TimeoutExpired(cmd=args[0], timeout=timeout, output="out", stderr="err")

    monkeypatch.setattr(subprocess, "run", raise_timeout)

    with pytest.raises(WorkerError, match="exceeded timeout"):
        run_worker(
            sys.executable,
            tmp_path / "worker.py",
            {"items": [{"id": "x"}]},
            job_file,
            timeout_s=1,
        )
