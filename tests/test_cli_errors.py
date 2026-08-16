from pathlib import Path

from typer.testing import CliRunner

from opentales.cli import app


def test_check_command_shows_caret(tmp_path: Path) -> None:
    bad_script = tmp_path / "bad.ot"
    bad_script.write_text("---\nlanguage: en-US\nunknown: value\n---\n", encoding="utf-8")
    result = CliRunner().invoke(app, ["check", str(bad_script)])

    assert result.exit_code == 1
    assert "^" in result.output


def test_check_with_judge_flag(tmp_path: Path) -> None:
    script_file = tmp_path / "valid.ot"
    script_file.write_text(
        """---
opentales: 2
title: Valid
language: en-US
synopsis: A valid script.
narrator: A clear narrator.
---
# Test
NARRATOR
Hello.
""",
        encoding="utf-8",
    )
    result = CliRunner().invoke(app, ["check", str(script_file), "--judge"])

    assert result.exit_code == 0
    assert "LLM Judge" in result.output
