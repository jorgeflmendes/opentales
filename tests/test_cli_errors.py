from pathlib import Path

from typer.testing import CliRunner

from opentales.cli import app


def test_check_command_shows_caret(tmp_path: Path):
    bad_script = tmp_path / "bad.ot"
    bad_script.write_text('podcast {\n  language "en-US"\n  unknowntoken\n}', encoding="utf-8")
    runner = CliRunner()
    result = runner.invoke(app, ["check", str(bad_script)])
    assert result.exit_code == 1
    assert "^" in result.output


def test_check_with_judge_flag(tmp_path: Path):
    script_file = tmp_path / "valid.ot"
    script_file.write_text(
        'podcast {\n  title "Valid"\n  language "en-US"\n  synopsis "test"\n  narrator n1 {\n    persona "test persona 123"\n  }\n  preset p1 {\n    emotion neutral\n    intensity 0.5\n    pace 100\n    style "test"\n    direction "test"\n    gain 0dB\n    breath false\n    emphasis ""\n  }\n}\ntimeline {\n  scene s1 "test" {\n    say n1 using p1 "hello"\n  }\n}',
        encoding="utf-8",
    )
    runner = CliRunner()
    result = runner.invoke(app, ["check", str(script_file), "--judge"])
    assert result.exit_code == 0
    assert "LLM Judge" in result.output
