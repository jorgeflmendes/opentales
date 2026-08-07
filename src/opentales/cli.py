from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import NoReturn

import typer
from rich.console import Console
from rich.panel import Panel

from .audit import audit_report_json, audit_script, format_audit_report
from .config import load_config
from .dsl import ScriptCompileError, compile_script_file, write_compile_result
from .judge import judge_plan
from .models import ProductionPlan
from .pipeline import render_production
from .planner import plan_script, save_plan
from .quality import format_inspection, inspect_run

app = typer.Typer(no_args_is_help=True, help="Local production of narrative audio.")
ROOT = Path(__file__).resolve().parents[2]


def _report_compile_error(
    error: ScriptCompileError, script: Path, json_output: bool = False
) -> NoReturn:
    if json_output:
        typer.echo(
            json.dumps(
                {"ok": False, "error": str(error), "line": error.line, "column": error.column}
            )
        )
    else:
        console = Console(stderr=True)
        console.print(f"[bold red]Compilation error:[/bold red] {error}")

        cause = getattr(error, "__cause__", error)
        line = getattr(cause, "line", getattr(error, "line", None))
        column = getattr(cause, "column", getattr(error, "column", None))

        if line and column:
            lines = script.read_text(encoding="utf-8").splitlines()
            if 0 < line <= len(lines):
                error_line = lines[line - 1]
                console.print(f"  [cyan]{line} |[/cyan] {error_line}")
                caret_pad = " " * (column - 1)
                console.print(f"      [bold yellow]{caret_pad}^[/bold yellow]")
    raise typer.Exit(1) from error


@app.command("compile")
def compile_script_command(
    script: Path = typer.Argument(..., exists=True, readable=True),
    output: Path = typer.Option(Path("build/plan.json"), "--output", "-o"),
    ir: Path = typer.Option(Path("build/compile.ir.json"), "--ir"),
) -> None:
    """Compile OpenTales Script (.ot) to a validated plan and IR."""
    try:
        result = compile_script_file(script)
    except ScriptCompileError as error:
        _report_compile_error(error, script)
    write_compile_result(result, output, ir)
    marker_count = sum(len(scene.markers) for scene in result.plan.scenes)
    region_count = sum(len(scene.regions) for scene in result.plan.scenes)
    typer.echo(
        f"Compiled: {len(result.plan.scenes)} scenes, "
        f"{len(result.ir['cue_map'])} cues, {marker_count} markers, "
        f"{region_count} regions -> {output.resolve()}"
    )


@app.command()
def audit(
    script: Path = typer.Argument(..., exists=True, readable=True),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON."),
) -> None:
    """Audit production readiness, sources, and provenance."""
    report = audit_script(script)
    if json_output:
        typer.echo(audit_report_json(report))
    else:
        typer.echo(format_audit_report(report))
    if not report["ok"]:
        raise typer.Exit(1)


@app.command()
def check(
    script: Path = typer.Argument(..., exists=True, readable=True),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON."),
    xml_output: bool = typer.Option(False, "--xml", help="Dump AST as XML."),
    judge: bool = typer.Option(
        False, "--judge", help="Run LLM Dramaturg to critique pacing and audio balance."
    ),
    config: Path = typer.Option(Path("configs/production.yaml"), "--config", "-c"),
) -> None:
    """Validate an OpenTales Script without generating audio."""
    safe_critique = None
    try:
        from .script.parser import parse_program
        from .script.targets.xml_target import XMLWriter

        if xml_output:
            program = parse_program(script.read_text(encoding="utf-8"), script.resolve())
            writer = XMLWriter()
            program.accept(writer)
            typer.echo(writer.get_xml_string())
            return
        result = compile_script_file(script)
        if judge:
            settings = load_config(config)

            if json_output:
                critique = judge_plan(result.plan, settings)
                safe_critique = critique.encode("ascii", "ignore").decode("ascii")
            else:
                console = Console()
                with console.status("[bold magenta]LLM Judge evaluating dramaturgy..."):
                    critique = judge_plan(result.plan, settings)
                    safe_critique = critique.encode("ascii", "ignore").decode("ascii")

                console.print(
                    Panel(
                        safe_critique,
                        title="[bold yellow]Dramaturg Critique",
                        border_style="yellow",
                    )
                )
    except ScriptCompileError as error:
        _report_compile_error(error, script, json_output)
    marker_count = sum(len(scene.markers) for scene in result.plan.scenes)
    region_count = sum(len(scene.regions) for scene in result.plan.scenes)
    if json_output:
        out_dict = {
            "ok": True,
            "scenes": len(result.plan.scenes),
            "cues": len(result.ir["cue_map"]),
            "markers": marker_count,
            "regions": region_count,
            "sha256": result.ir["source_sha256"],
        }
        if judge:
            out_dict["judge_critique"] = safe_critique
        typer.echo(json.dumps(out_dict))
    else:
        typer.echo(
            f"OK: {len(result.plan.scenes)} scenes, "
            f"{len(result.ir['cue_map'])} cues, {marker_count} markers, "
            f"{region_count} regions, SHA-256 {result.ir['source_sha256']}"
        )


@app.command()
def build(
    script: Path = typer.Argument(..., exists=True, readable=True),
    output_dir: Path = typer.Option(Path("runs/production"), "--output-dir", "-o"),
    judge: bool = typer.Option(
        False, "--judge", help="Run LLM Dramaturg to critique pacing and audio balance."
    ),
    config: Path = typer.Option(Path("configs/production.yaml"), "--config", "-c"),
) -> None:
    """Compile the script and produce a local master with incremental caching."""
    try:
        result = compile_script_file(script)
    except ScriptCompileError as error:
        _report_compile_error(error, script)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_compile_result(
        result,
        output_dir / "compiled.plan.json",
        output_dir / "compile.ir.json",
    )
    settings = load_config(config)
    if judge:
        console = Console()
        with console.status("[bold magenta]LLM Judge evaluating dramaturgy..."):
            critique = judge_plan(result.plan, settings)
            safe_critique = critique.encode("ascii", "ignore").decode("ascii")
        console.print(
            Panel(safe_critique, title="[bold yellow]Dramaturg Critique", border_style="yellow")
        )
    master = render_production(result.plan, output_dir, settings, ROOT)
    typer.echo(f"Master completed: {master}")


@app.command()
def inspect(
    run_dir: Path = typer.Argument(..., exists=True, file_okay=False, readable=True),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON."),
    warnings_only: bool = typer.Option(
        False, "--warnings-only", help="Only print quality warnings."
    ),
) -> None:
    """Summarize a render directory and its QC warnings."""
    summary = inspect_run(run_dir)
    if json_output:
        typer.echo(json.dumps(summary, indent=2, ensure_ascii=False))
        return
    typer.echo(format_inspection(summary, warnings_only=warnings_only))


@app.command()
def plan(
    script: Path = typer.Argument(..., exists=True, readable=True),
    output: Path = typer.Option(Path("plan.json"), "--output", "-o"),
    config: Path = typer.Option(Path("configs/production.yaml"), "--config", "-c"),
) -> None:
    """Convert a script into a validated sound plan using the local LLM."""
    settings = load_config(config)
    production = plan_script(script.read_text(encoding="utf-8"), settings)
    save_plan(production, output)
    typer.echo(f"Plan validated: {output.resolve()}")


@app.command()
def render(
    plan_file: Path = typer.Argument(..., exists=True, readable=True),
    output_dir: Path = typer.Option(Path("runs/production"), "--output-dir", "-o"),
    config: Path = typer.Option(Path("configs/production.yaml"), "--config", "-c"),
) -> None:
    """Generate voice, SFX, music, timeline, stems, and master from a plan."""
    settings = load_config(config)
    production = ProductionPlan.model_validate_json(plan_file.read_text(encoding="utf-8"))
    master = render_production(production, output_dir, settings, ROOT)
    typer.echo(f"Master completed: {master}")


@app.command()
def schema(output: Path = typer.Option(Path("production-plan.schema.json"), "--output", "-o")):
    """Export the planner's JSON Schema."""
    output.write_text(
        json.dumps(ProductionPlan.model_json_schema(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    typer.echo(str(output.resolve()))


@app.command()
def doctor(
    config: Path = typer.Option(Path("configs/production.yaml"), "--config", "-c"),
) -> None:
    """Check executables, GPU availability, and isolated environments."""
    settings = load_config(config)
    checks = {
        "ffmpeg": shutil.which(settings.ffmpeg),
        "ffprobe": shutil.which(settings.ffprobe),
        "nvidia-smi": shutil.which("nvidia-smi"),
        "tts_python": str((ROOT / settings.models.tts_python).resolve()),
        "sfx_python": str((ROOT / settings.models.sfx_python).resolve()),
        "music_python": str((ROOT / settings.models.music_python).resolve()),
        "acestep_python": str((ROOT / settings.models.acestep_python).resolve()),
        "aligner_python": str((ROOT / settings.models.aligner_python).resolve()),
    }
    failed = False
    for name, value in checks.items():
        exists = bool(value) and (
            name in {"ffmpeg", "ffprobe", "nvidia-smi"} or Path(value).exists()
        )
        typer.echo(f"{'OK' if exists else 'MISSING'}  {name}: {value}")
        failed |= not exists
    if checks["nvidia-smi"]:
        try:
            subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.total,driver_version",
                    "--format=csv,noheader",
                ],
                check=False,
                timeout=30,
            )
        except subprocess.TimeoutExpired:
            typer.echo("MISSING  nvidia-smi: timeout exceeded", err=True)
    if failed:
        raise typer.Exit(1)


if __name__ == "__main__":
    app()
