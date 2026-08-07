from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

from .dsl import ScriptCompileError, compile_script_file
from .models import ArchivalClip, AudioRegion, BgmCue, ProductionPlan, SfxCue


class AuditReport(TypedDict):
    script: str
    ok: bool
    error_count: int
    warning_count: int
    issues: list[dict[str, str]]


@dataclass(frozen=True)
class AuditIssue:
    severity: str
    code: str
    message: str
    target: str | None = None

    def as_dict(self) -> dict[str, str]:
        result = {
            "severity": self.severity,
            "code": self.code,
            "message": self.message,
        }
        if self.target:
            result["target"] = self.target
        return result


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _weak_text(value: str) -> bool:
    normalized = value.casefold().strip()
    return any(token in normalized for token in ("todo", "tbd", "placeholder", "unknown"))


def _source_text(path: Path) -> str | None:
    sources = path.with_name("sources.md")
    if not sources.exists():
        return None
    return sources.read_text(encoding="utf-8")


def _asset_path(path: Path) -> str:
    try:
        return path.as_posix()
    except TypeError:
        return str(path)


def _check_fixed_asset(
    issues: list[AuditIssue],
    path: Path | None,
    expected_sha: str | None,
    *,
    label: str,
    target: str,
) -> None:
    if path is None:
        issues.append(
            AuditIssue("error", "missing_asset_path", f"{label} has no file path.", target)
        )
        return
    if not path.exists():
        issues.append(
            AuditIssue("error", "missing_asset", f"{label} file is missing: {path}", target)
        )
        return
    if not path.is_file():
        issues.append(
            AuditIssue("error", "asset_not_file", f"{label} is not a file: {path}", target)
        )
        return
    if expected_sha and _hash_file(path) != expected_sha:
        issues.append(
            AuditIssue("error", "sha_mismatch", f"{label} SHA-256 mismatch: {path}", target)
        )
    if "runs/" in _asset_path(path).replace("\\", "/"):
        issues.append(
            AuditIssue(
                "warning",
                "asset_from_runs",
                f"{label} references a run artifact instead of a stable approved/reference asset.",
                target,
            )
        )


def _audit_archival_clip(
    issues: list[AuditIssue],
    clip: ArchivalClip,
    *,
    scene_id: str,
    sources_text: str | None,
) -> None:
    target = f"{scene_id}.{clip.id}"
    _check_fixed_asset(
        issues,
        clip.local_file,
        clip.sha256,
        label=f"Archival clip {clip.id}",
        target=target,
    )
    for field, value in {
        "source_url": clip.source_url,
        "license": clip.license_or_public_basis,
        "verification": clip.verification_notes,
        "transcript": clip.transcript,
    }.items():
        if _weak_text(value):
            issues.append(
                AuditIssue(
                    "warning",
                    "weak_provenance_text",
                    f"Archival clip {clip.id} has placeholder-like {field} text.",
                    target,
                )
            )
    if len(clip.transcript.split()) < 4:
        issues.append(
            AuditIssue(
                "warning",
                "short_archival_transcript",
                f"Archival clip {clip.id} transcript is very short.",
                target,
            )
        )
    if sources_text is None:
        issues.append(
            AuditIssue(
                "warning",
                "missing_sources_md",
                "Script uses archival audio but no sibling sources.md was found.",
                target,
            )
        )
    elif clip.source_url not in sources_text:
        issues.append(
            AuditIssue(
                "warning",
                "source_url_not_in_sources_md",
                f"sources.md does not mention archival URL {clip.source_url}.",
                target,
            )
        )


def _audit_bgm(issues: list[AuditIssue], scene_id: str, bgm: BgmCue) -> None:
    if bgm.source_file is not None:
        _check_fixed_asset(
            issues,
            bgm.source_file,
            bgm.source_sha256,
            label=f"BGM for scene {scene_id}",
            target=f"{scene_id}.bgm",
        )
    if len(bgm.prompt.split()) < 4:
        issues.append(
            AuditIssue(
                "warning",
                "generic_music_prompt",
                f"Scene {scene_id} music prompt is very short.",
                f"{scene_id}.bgm",
            )
        )


def _audit_sfx(issues: list[AuditIssue], scene_id: str, cue: SfxCue) -> None:
    target = f"{scene_id}.{cue.id}"
    if cue.source_file is not None:
        _check_fixed_asset(
            issues,
            cue.source_file,
            cue.source_sha256,
            label=f"SFX cue {cue.id}",
            target=target,
        )
    if len(cue.prompt.split()) < 4:
        issues.append(
            AuditIssue(
                "warning",
                "generic_sfx_prompt",
                f"SFX cue {cue.id} prompt is very short.",
                target,
            )
        )


def _audit_region(issues: list[AuditIssue], scene_id: str, region: AudioRegion) -> None:
    target = f"{scene_id}.{region.id}"
    if region.source.mode == "file":
        _check_fixed_asset(
            issues,
            region.source.source_file,
            region.source.source_sha256,
            label=f"Region {region.id}",
            target=target,
        )
    if region.source.mode == "generate" and len(region.source.prompt.split()) < 4:
        issues.append(
            AuditIssue(
                "warning",
                "generic_region_prompt",
                f"Region {region.id} generation prompt is very short.",
                target,
            )
        )


def _has_sources_or_credits(plan: ProductionPlan) -> bool:
    text = "\n".join(scene.narration.casefold() for scene in plan.scenes[-2:])
    return any(token in text for token in ("source", "sources", "credits"))


def audit_plan(plan: ProductionPlan, script_path: Path) -> AuditReport:
    issues: list[AuditIssue] = []
    sources_text = _source_text(script_path)
    has_archival = any(scene.archival_clips for scene in plan.scenes)
    if has_archival and sources_text is None:
        issues.append(
            AuditIssue(
                "warning",
                "missing_sources_md",
                "Production contains archival clips but no sibling sources.md was found.",
                str(script_path),
            )
        )

    for scene in plan.scenes:
        if len(scene.narration.split()) > 180 and not scene.markers:
            issues.append(
                AuditIssue(
                    "warning",
                    "long_scene_without_markers",
                    f"Scene {scene.id} is long and has no markers/checkpoints.",
                    scene.id,
                )
            )
        if scene.bgm:
            _audit_bgm(issues, scene.id, scene.bgm)
        for cue in scene.sfx:
            _audit_sfx(issues, scene.id, cue)
        for region in scene.regions:
            _audit_region(issues, scene.id, region)
        for clip in scene.archival_clips:
            _audit_archival_clip(
                issues,
                clip,
                scene_id=scene.id,
                sources_text=sources_text,
            )

    if has_archival and not _has_sources_or_credits(plan):
        issues.append(
            AuditIssue(
                "warning",
                "missing_end_sources_note",
                "Archival production has no apparent end sources/credits note in the final scenes.",
                str(script_path),
            )
        )

    return {
        "script": str(script_path),
        "ok": not any(issue.severity == "error" for issue in issues),
        "error_count": sum(issue.severity == "error" for issue in issues),
        "warning_count": sum(issue.severity == "warning" for issue in issues),
        "issues": [issue.as_dict() for issue in issues],
    }


def audit_script(script_path: Path) -> AuditReport:
    try:
        result = compile_script_file(script_path)
    except ScriptCompileError as error:
        return {
            "script": str(script_path),
            "ok": False,
            "error_count": 1,
            "warning_count": 0,
            "issues": [
                AuditIssue(
                    "error",
                    "script_compile_error",
                    str(error),
                    str(script_path),
                ).as_dict()
            ],
        }
    return audit_plan(result.plan, script_path)


def format_audit_report(report: AuditReport) -> str:
    status = "OK" if report.get("ok") else "FAIL"
    lines = [
        f"Audit: {status}",
        f"Script: {report['script']}",
        f"Errors: {report['error_count']}  Warnings: {report['warning_count']}",
        "",
        "Issues:",
    ]
    issues = report["issues"]
    if not issues:
        lines.append("- None.")
    else:
        for issue in issues:
            target = f" ({issue['target']})" if issue.get("target") else ""
            lines.append(
                f"- {issue['severity'].upper()} {issue['code']}{target}: {issue['message']}"
            )
    return "\n".join(lines)


def audit_report_json(report: AuditReport) -> str:
    return json.dumps(report, indent=2, ensure_ascii=False)
