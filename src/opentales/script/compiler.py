from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..models import ProductionPlan
from .lexer import LexError
from .parser import ParseError, parse_program
from .semantic import ScriptCompileError, SemanticChecker
from .targets.plan_target import PlanEmitter


@dataclass(frozen=True)
class CompileResult:
    plan: ProductionPlan
    ir: dict[str, Any]


def compile_script(source: str, *, source_path: Path = Path("script.ot")) -> CompileResult:
    """Parse, validate, and lower an OpenTales Script into a production plan."""
    from .ast import Span

    try:
        program = parse_program(source, source_path)
    except LexError as error:
        raise ScriptCompileError(error.message, Span(error.line, error.column)) from error
    except ParseError as error:
        raise ScriptCompileError(error.message, Span(error.line, error.column)) from error

    checker = SemanticChecker()
    program.accept(checker)

    emitter = PlanEmitter()
    emitter.set_source(source)
    program.accept(emitter)

    plan, ir = emitter.result
    return CompileResult(plan, ir)


def compile_script_file(path: Path) -> CompileResult:
    return compile_script(path.read_text(encoding="utf-8"), source_path=path.resolve())
