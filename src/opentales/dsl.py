from __future__ import annotations

import json
from pathlib import Path

from .script.compiler import (
    CompileResult,
    ScriptCompileError,
    compile_script,
    compile_script_file,
)

__all__ = [
    "CompileResult",
    "ScriptCompileError",
    "compile_script",
    "compile_script_file",
    "write_compile_result",
]


def write_compile_result(result: CompileResult, plan_path: Path, ir_path: Path) -> None:
    plan_path.parent.mkdir(parents=True, exist_ok=True)
    ir_path.parent.mkdir(parents=True, exist_ok=True)
    plan_path.write_text(result.plan.model_dump_json(indent=2), encoding="utf-8")
    ir_path.write_text(
        json.dumps(result.ir, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
