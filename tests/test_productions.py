from pathlib import Path

import pytest

from opentales.dsl import ScriptCompileError, compile_script_file

ROOT = Path(__file__).resolve().parents[1]
PRODUCTIONS_DIR = ROOT / "productions"

scripts = list(PRODUCTIONS_DIR.glob("**/*.ot"))


def test_production_scripts_exist():
    assert len(scripts) > 0, f"No .ot Scripts found in {PRODUCTIONS_DIR}"


@pytest.mark.parametrize("script_path", scripts, ids=[p.name for p in scripts])
def test_production_script_compiles_successfully(script_path: Path):
    try:
        result = compile_script_file(script_path)
        assert result.plan.schema_version is not None
        assert result.plan.generation_seed is not None
        assert len(result.plan.scenes) > 0
    except ScriptCompileError as error:
        pytest.fail(f"Production script {script_path.name} failed to compile: {error}")
