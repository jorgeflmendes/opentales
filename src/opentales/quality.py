from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from .audio import db_to_amp

STEM_PATHS = {
    "master": "master.wav",
    "premaster": "premaster.wav",
    "voice": "stems/voice.wav",
    "archival": "stems/archival.wav",
    "bgm_preduck": "stems/bgm_preduck.wav",
    "bgm_ducked": "stems/bgm_ducked.wav",
    "sfx": "stems/sfx.wav",
}


def _dbfs(value: float) -> float | None:
    if value <= 1e-12:
        return None
    return 20 * math.log10(value)


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def audio_metrics(path: Path) -> dict[str, Any]:
    """Compute signal metrics without loading the complete file into memory."""
    try:
        info = sf.info(path)
        sample_rate = info.samplerate
        channels = info.channels
        samples = info.frames
    except (OSError, RuntimeError):
        return _missing_metrics(path)

    if samples == 0 or sample_rate == 0:
        return _missing_metrics(path)

    duration_s = samples / float(sample_rate)

    max_peak = 0.0
    sum_sq = np.zeros(channels, dtype=np.float64)
    sum_val = np.zeros(channels, dtype=np.float64)
    clipping_samples = 0
    silence_duration_s = 0.0

    current_silence = 0
    silence_threshold = db_to_amp(-60)

    sum_prod = 0.0
    sum_mid_sq = 0.0
    sum_side_sq = 0.0

    block_size = sample_rate  # 1 second chunks
    for block in sf.blocks(path, blocksize=block_size, dtype="float32", always_2d=True):
        b = np.asarray(block, dtype=np.float64)

        block_peak = float(np.max(np.abs(b)))
        if block_peak > max_peak:
            max_peak = block_peak

        sum_sq += np.sum(b * b, axis=0)
        sum_val += np.sum(b, axis=0)

        clipping_samples += int(np.sum(np.abs(b) >= 0.9999))

        block_rms = np.sqrt(np.mean(b * b, axis=0))
        if float(np.max(block_rms)) < silence_threshold:
            current_silence += len(b)
        else:
            if current_silence > 0:
                silence_duration_s += current_silence / float(sample_rate)
                current_silence = 0

        if channels >= 2:
            left, right = b[:, 0], b[:, 1]
            sum_prod += float(np.sum(left * right))
            mid = (left + right) / 2.0
            side = (left - right) / 2.0
            sum_mid_sq += float(np.sum(mid * mid))
            sum_side_sq += float(np.sum(side * side))

    if current_silence > 0:
        silence_duration_s += current_silence / float(sample_rate)

    rms_per_channel = np.sqrt(sum_sq / float(samples))
    dc_offset_per_channel = sum_val / float(samples)

    max_rms = float(np.max(rms_per_channel))
    max_dc_offset = float(np.max(np.abs(dc_offset_per_channel)))

    peak_dbfs = _dbfs(max_peak)
    full_rms_dbfs = _dbfs(max_rms)

    clipping_fraction = float(clipping_samples) / float(samples * channels)
    silence_fraction = float(silence_duration_s) / duration_s
    crest_factor_db = (peak_dbfs - full_rms_dbfs) if peak_dbfs and full_rms_dbfs else 0.0

    stereo_correlation = None
    mid_side_ratio_db = None
    if channels >= 2:
        norm_left = np.sqrt(sum_sq[0])
        norm_right = np.sqrt(sum_sq[1])
        if norm_left > 0 and norm_right > 0:
            stereo_correlation = float(sum_prod / (norm_left * norm_right))

        mid_rms = np.sqrt(sum_mid_sq / float(samples))
        side_rms = np.sqrt(sum_side_sq / float(samples))
        if side_rms > 1e-9:
            mid_side_ratio_db = float(20 * math.log10(max(1e-9, mid_rms) / side_rms))
        else:
            mid_side_ratio_db = 999.0

    return {
        "path": str(path),
        "exists": True,
        "duration_s": duration_s,
        "sample_rate": sample_rate,
        "channels": channels,
        "samples": samples,
        "peak_dbfs": peak_dbfs,
        "active_rms_dbfs": full_rms_dbfs,  # Simplified block logic doesn't differentiate active/full perfectly
        "full_rms_dbfs": full_rms_dbfs,
        "clipping_fraction": clipping_fraction,
        "dc_offset": max_dc_offset,
        "silence_fraction": silence_fraction,
        "crest_factor_db": crest_factor_db,
        "stereo_correlation": stereo_correlation,
        "mid_side_ratio_db": mid_side_ratio_db,
    }


def _missing_metrics(path: Path) -> dict[str, Any]:
    return {"path": str(path), "exists": False}


def _timeline_checkpoints(timeline: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not timeline:
        return []
    checkpoints: list[dict[str, Any]] = []
    for clip in timeline.get("archival_clips", []):
        checkpoints.append(
            {
                "time_s": clip.get("start_s", 0.0),
                "kind": "archival",
                "label": f"Archival clip {clip.get('clip_id', 'unknown')}",
                "detail": clip.get("source_url", ""),
            }
        )
    for cue in timeline.get("sfx", []):
        if cue.get("role") == "hero":
            checkpoints.append(
                {
                    "time_s": cue.get("start_s", 0.0),
                    "kind": "hero_sfx",
                    "label": f"Hero SFX {cue.get('cue_id', 'unknown')}",
                    "detail": cue.get("scene_id", ""),
                }
            )
    for scene in timeline.get("scenes", []):
        start = float(scene.get("start_s", 0.0))
        end = float(scene.get("end_s", start))
        if end - start >= 45:
            checkpoints.append(
                {
                    "time_s": max(start, end - 5),
                    "kind": "scene_ending",
                    "label": f"Long scene ending {scene.get('scene_id', 'unknown')}",
                    "detail": "Check music tail, pacing and transition.",
                }
            )
    return sorted(checkpoints, key=lambda item: float(item.get("time_s", 0.0)))


def _warnings(
    stems: dict[str, dict[str, Any]], timeline: dict[str, Any] | None
) -> list[dict[str, Any]]:
    warnings: list[dict[str, Any]] = []
    for name, metrics in stems.items():
        if not metrics.get("exists"):
            continue
        peak = metrics.get("peak_dbfs")
        if peak is not None and peak > -0.2:
            warnings.append(
                {
                    "severity": "warning",
                    "code": "hot_peak",
                    "target": name,
                    "message": f"{name} peaks at {peak:.2f} dBFS.",
                }
            )
        clipping = float(metrics.get("clipping_fraction") or 0.0)
        if clipping > 0:
            warnings.append(
                {
                    "severity": "warning",
                    "code": "clipping",
                    "target": name,
                    "message": f"{name} has {clipping:.4%} samples at or above clipping threshold.",
                }
            )
        silence = float(metrics.get("silence_fraction") or 0.0)
        if name == "master" and silence > 0.35:
            warnings.append(
                {
                    "severity": "warning",
                    "code": "excessive_silence",
                    "target": name,
                    "message": f"Master is {silence:.1%} below -60 dBFS.",
                }
            )
        dc_val = metrics.get("dc_offset")
        dc = float(dc_val) if dc_val is not None else 0.0
        if dc > 0.01:
            warnings.append(
                {
                    "severity": "warning",
                    "code": "dc_offset",
                    "target": name,
                    "message": f"{name} has DC offset up to {dc:.4f}.",
                }
            )
        correlation = metrics.get("stereo_correlation")
        if name == "master" and correlation is not None and correlation < -0.2:
            warnings.append(
                {
                    "severity": "warning",
                    "code": "phase_risk",
                    "target": name,
                    "message": f"Master stereo correlation is {correlation:.2f}; mono compatibility may be poor.",
                }
            )

    preduck = stems.get("bgm_preduck", {})
    ducked = stems.get("bgm_ducked", {})
    if preduck.get("exists") and ducked.get("exists"):
        pre = preduck.get("active_rms_dbfs")
        post = ducked.get("active_rms_dbfs")
        if pre is not None and post is not None and post > pre - 1.0:
            warnings.append(
                {
                    "severity": "info",
                    "code": "light_bgm_ducking",
                    "target": "bgm_ducked",
                    "message": "Ducked BGM active RMS is close to pre-duck level; listen under narration.",
                }
            )

    if timeline:
        for scene in timeline.get("scenes", []):
            duration = float(scene.get("end_s", 0.0)) - float(scene.get("start_s", 0.0))
            if duration > 75:
                warnings.append(
                    {
                        "severity": "info",
                        "code": "long_scene",
                        "target": scene.get("scene_id", "unknown"),
                        "message": f"Scene runs {duration:.1f}s; include in listening pass.",
                    }
                )
    return warnings


def build_quality_report(run_dir: Path) -> dict[str, Any]:
    run_dir = run_dir.resolve()
    timeline = _read_json(run_dir / "timeline.json")
    manifest = _read_json(run_dir / "manifest.json")
    stems = {
        name: (
            audio_metrics(run_dir / relative)
            if (run_dir / relative).exists()
            else _missing_metrics(run_dir / relative)
        )
        for name, relative in STEM_PATHS.items()
    }
    report = {
        "run_dir": str(run_dir),
        "master": str(run_dir / "master.wav"),
        "duration_s": stems["master"].get("duration_s") or (timeline or {}).get("duration_s"),
        "loudness": (manifest or {}).get("quality_control", {}),
        "stems": stems,
        "warnings": _warnings(stems, timeline),
        "listening_checkpoints": _timeline_checkpoints(timeline),
    }
    return report


def _format_time(seconds: float | int | None) -> str:
    seconds = float(seconds or 0.0)
    minutes = int(seconds // 60)
    remainder = seconds - minutes * 60
    return f"{minutes:02d}:{remainder:05.2f}"


def format_quality_markdown(report: dict[str, Any]) -> str:
    lines = ["# Quality Report", ""]
    duration = report.get("duration_s")
    if duration is not None:
        lines.append(f"- Duration: {_format_time(duration)}")
    loudness = report.get("loudness") or {}
    if loudness.get("integrated_lufs") is not None:
        lines.append(f"- Integrated loudness: {loudness['integrated_lufs']:.2f} LUFS")
    if loudness.get("true_peak_dbtp") is not None:
        lines.append(f"- True peak: {loudness['true_peak_dbtp']:.2f} dBTP")
    if loudness.get("narration_wer") is not None:
        lines.append(f"- Narration WER: {loudness['narration_wer']:.1%}")
    lines.extend(["", "## Warnings", ""])
    if report.get("warnings"):
        for warning in report["warnings"]:
            lines.append(f"- **{warning['code']}** ({warning['target']}): {warning['message']}")
    else:
        lines.append("- None.")
    lines.extend(
        [
            "",
            "## Stems",
            "",
            "| Stem | Duration | Peak | Active RMS | Silence | Stereo corr |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for name, metrics in (report.get("stems") or {}).items():
        if not metrics.get("exists"):
            lines.append(f"| {name} | missing |  |  |  |  |")
            continue
        peak = metrics.get("peak_dbfs")
        rms = metrics.get("active_rms_dbfs")
        silence = metrics.get("silence_fraction")
        corr = metrics.get("stereo_correlation")
        lines.append(
            "| {name} | {duration} | {peak} | {rms} | {silence} | {corr} |".format(
                name=name,
                duration=_format_time(metrics.get("duration_s")),
                peak="-inf" if peak is None else f"{peak:.2f}",
                rms="-inf" if rms is None else f"{rms:.2f}",
                silence="" if silence is None else f"{silence:.1%}",
                corr="" if corr is None else f"{corr:.2f}",
            )
        )
    lines.extend(["", "## Listening checkpoints", ""])
    if report.get("listening_checkpoints"):
        for checkpoint in report["listening_checkpoints"]:
            lines.append(
                f"- {_format_time(checkpoint.get('time_s'))} — {checkpoint.get('label', '')}: {checkpoint.get('detail', '')}"
            )
    else:
        lines.append("- None generated.")
    lines.append("")
    return "\n".join(lines)


def write_quality_report(run_dir: Path) -> dict[str, Any]:
    report = build_quality_report(run_dir)
    run_dir = run_dir.resolve()
    (run_dir / "quality-report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (run_dir / "quality-report.md").write_text(format_quality_markdown(report), encoding="utf-8")
    return report


def inspect_run(run_dir: Path) -> dict[str, Any]:
    run_dir = run_dir.resolve()
    manifest = _read_json(run_dir / "manifest.json") or {}
    timeline = _read_json(run_dir / "timeline.json") or {}
    quality = _read_json(run_dir / "quality-report.json")
    if quality is None:
        quality = build_quality_report(run_dir)
    return {
        "run_dir": str(run_dir),
        "master": manifest.get("master") or str(run_dir / "master.wav"),
        "duration_s": quality.get("duration_s") or timeline.get("duration_s"),
        "quality_control": manifest.get("quality_control", {}),
        "warnings": quality.get("warnings", []),
        "listening_checkpoints": quality.get("listening_checkpoints", []),
        "scenes": timeline.get("scenes", []),
        "archival_clips": timeline.get("archival_clips", []),
        "quality_report_present": (run_dir / "quality-report.json").exists(),
    }


def format_inspection(summary: dict[str, Any], *, warnings_only: bool = False) -> str:
    lines: list[str] = []
    if not warnings_only:
        lines.extend(
            [
                f"Run: {summary['run_dir']}",
                f"Master: {summary['master']}",
            ]
        )
        if summary.get("duration_s") is not None:
            lines.append(f"Duration: {_format_time(summary['duration_s'])}")
        qc = summary.get("quality_control") or {}
        if qc:
            if qc.get("integrated_lufs") is not None:
                lines.append(f"LUFS: {qc['integrated_lufs']:.2f}")
            if qc.get("true_peak_dbtp") is not None:
                lines.append(f"True peak: {qc['true_peak_dbtp']:.2f} dBTP")
            if qc.get("loudness_range_lu") is not None:
                lines.append(f"LRA: {qc['loudness_range_lu']:.2f} LU")
            if qc.get("narration_wer") is not None:
                lines.append(f"Narration WER: {qc['narration_wer']:.1%}")
        lines.extend(["", "Scenes:"])
        for scene in summary.get("scenes", []):
            lines.append(
                f"- {scene.get('scene_id', 'unknown')}: "
                f"{_format_time(scene.get('start_s'))}–{_format_time(scene.get('end_s'))}"
            )
        lines.extend(["", "Archival clips:"])
        for clip in summary.get("archival_clips", []):
            lines.append(
                f"- {_format_time(clip.get('start_s'))} {clip.get('clip_id', 'unknown')} — {clip.get('source_url', '')}"
            )
    lines.extend(["", "Warnings:"] if lines else ["Warnings:"])
    if summary.get("warnings"):
        for warning in summary["warnings"]:
            lines.append(
                f"- {warning['severity']} {warning['code']} "
                f"({warning['target']}): {warning['message']}"
            )
    else:
        lines.append("- None.")
    if not warnings_only:
        lines.extend(["", "Listening checkpoints:"])
        if summary.get("listening_checkpoints"):
            for checkpoint in summary["listening_checkpoints"]:
                lines.append(
                    f"- {_format_time(checkpoint.get('time_s'))} {checkpoint.get('kind', '')}: {checkpoint.get('label', '')}"
                )
        else:
            lines.append("- None generated.")
        if not summary.get("quality_report_present"):
            lines.extend(
                ["", "Note: quality-report.json is missing; metrics were computed on demand."]
            )
    return "\n".join(lines)
