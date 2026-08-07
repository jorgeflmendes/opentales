from __future__ import annotations

import hashlib
from pathlib import Path

from opentales.audit import audit_script, format_audit_report


def _source(asset: Path, *, digest: str | None = None) -> str:
    digest = digest or hashlib.sha256(asset.read_bytes()).hexdigest()
    return f'''
podcast {{
  title "Audit production"
  language "en-US"
  synopsis "Audit test"
  narrator narrator {{
    persona "A restrained factual documentary narrator."
  }}
  music theme file "{asset.as_posix()}" {{
    sha256 "{digest}"
    prompt "Sparse investigative piano bed."
    negative "vocals, speech, distortion"
    intensity 0.2
    bpm 68
    key "D minor"
    brightness 0.3
    width 1.2
  }}
  sfx page file "{asset.as_posix()}" {{
    sha256 "{digest}"
    prompt "One paper page turns on a desk."
    negative "speech, music"
    duration 2s
  }}
  audio public-call file "{asset.as_posix()}" {{
    sha256 "{digest}"
    speaker "Public caller"
    kind emergency_call
    source_url "https://example.com/call"
    title "Public emergency call"
    license "Public record used for documentary reporting."
    verification "Matched against the authority transcript."
    transcript "This is a verified public call."
  }}
}}
timeline {{
  scene opening "Opening" {{
    music play theme {{
      gain -26dB
      fade_in 700ms
      duck -8dB
      duck_attack 180ms
      duck_release 650ms
    }}
    wait 1s
    music stop theme {{
      fade_out 1200ms
    }}
    say narrator {{
      emotion neutral
      intensity 0.1
      pace 108
      style documentary
      direction "Read calmly and precisely."
      gain 0dB
      breath false
      emphasis ""
    }} """
    The file was still open.
    """
    sfx play page as page-turn {{
      gain -20dB
      pan 0
      role hero
      width 1
      perspective close
      mode overlay
      placement after
      anchor "file was still open."
      occurrence 1
      offset 0ms
    }}
    audio play public-call {{
      gain -23dB
      pre 250ms
      post 500ms
      mode blocking
      anchor "file was still open."
      occurrence 1
      offset 0ms
    }}
    wait 1s
  }}
  scene sources "Sources" {{
    say narrator {{
      emotion neutral
      intensity 0.1
      pace 108
      style documentary
      direction "Read the source note plainly."
      gain 0dB
      breath false
      emphasis ""
    }} """
    Sources and credits are listed in the production notes.
    """
  }}
}}
'''


def test_audit_passes_source_backed_fixture(tmp_path: Path):
    asset = tmp_path / "asset.wav"
    asset.write_bytes(b"verified fixture")
    script = tmp_path / "show.ot"
    script.write_text(_source(asset), encoding="utf-8")
    (tmp_path / "sources.md").write_text(
        "# Sources\n\n- https://example.com/call\n",
        encoding="utf-8",
    )

    report = audit_script(script)

    assert report["ok"] is True
    assert report["error_count"] == 0
    assert not report["issues"]


def test_audit_reports_missing_sources_and_placeholder_fields(tmp_path: Path):
    asset = tmp_path / "asset.wav"
    asset.write_bytes(b"verified fixture")
    script = tmp_path / "show.ot"
    script.write_text(
        _source(asset)
        .replace("Public record used for documentary reporting.", "TODO license basis")
        .replace("Matched against the authority transcript.", "TODO verify source"),
        encoding="utf-8",
    )

    report = audit_script(script)

    assert report["ok"] is True
    codes = {issue["code"] for issue in report["issues"]}
    assert "missing_sources_md" in codes
    assert "weak_provenance_text" in codes
    assert "short_archival_transcript" not in codes
    assert "Audit: OK" in format_audit_report(report)


def test_audit_reports_script_compile_error_for_invalid_hash(tmp_path: Path):
    asset = tmp_path / "asset.wav"
    asset.write_bytes(b"verified fixture")
    script = tmp_path / "show.ot"
    script.write_text(_source(asset, digest="0" * 64), encoding="utf-8")

    report = audit_script(script)

    assert report["ok"] is False
    assert report["error_count"] == 1
    assert report["issues"][0]["code"] == "script_compile_error"


def test_audit_warns_when_source_url_missing_from_sources_md(tmp_path: Path):
    asset = tmp_path / "asset.wav"
    asset.write_bytes(b"verified fixture")
    script = tmp_path / "show.ot"
    script.write_text(_source(asset), encoding="utf-8")
    (tmp_path / "sources.md").write_text(
        "# Sources\n\n- https://example.com/other\n", encoding="utf-8"
    )

    report = audit_script(script)

    assert report["ok"] is True
    assert any(issue["code"] == "source_url_not_in_sources_md" for issue in report["issues"])
