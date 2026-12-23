"""What the command line promises to scripts: exit codes, and results alone on stdout."""

import json
from pathlib import Path

from typer.testing import CliRunner

from eventproof.cli import app
from eventproof.config import Config, load

ROOT = Path(__file__).parent.parent


def test_the_example_is_valid() -> None:
    assert set(load(ROOT / "examples" / "street.yaml").lines) == {"west", "south-east"}


def test_the_schema_is_the_configuration_s() -> None:
    result = CliRunner().invoke(app, ["schema"])
    assert result.exit_code == 0
    assert json.loads(result.stdout) == Config.model_json_schema()


def test_expected_problems_are_one_line_on_stderr(tmp_path: Path) -> None:
    for args in (
        ["count", "none.mp4", "-c", str(tmp_path / "none.yaml")],
        ["count", "none.mp4", "-c", str(ROOT / "examples" / "street.yaml")],
        ["show", "last", "--runs", str(tmp_path)],
        ["show", "../x", "--runs", str(tmp_path)],
    ):
        result = CliRunner().invoke(app, args)
        assert result.exit_code == 1, args
        assert result.stdout == ""
        assert result.stderr.startswith("error: ")
        assert result.stderr.count("\n") == 1
