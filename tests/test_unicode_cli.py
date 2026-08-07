from unittest.mock import patch

from typer.testing import CliRunner

from opentales.cli import app


def test_unicode_judge_safeguard():
    runner = CliRunner()

    with patch("opentales.cli.judge_plan", return_value="Here is a warning ⚠️ and a music note 🎵."):
        result = runner.invoke(
            app, ["check", "productions/gilgo-shannan/gilgo-shannan.ot", "--judge"]
        )

        assert result.exit_code == 0
        assert "Here is a warning" in result.output
