"""`reliability` must fail closed when nothing was measured.

`run` exits 1 when every sample fails to score, so a CI gate on the exit code
sees a real failure. `reliability` printed a table of "-" and exited 0, which
reads as success with zero measurements.
"""
from unittest.mock import MagicMock, patch

from click.testing import CliRunner

from rag_eval.cli import main


def _dataset(tmp_path):
    ds = tmp_path / "data.jsonl"
    ds.write_text('{"question":"Q","context":"C","answer":"A"}\n')
    return str(ds)


def _invoke(tmp_path, generate_value):
    backend = MagicMock()
    backend.model = "test-model"
    backend.generate.return_value = generate_value
    with patch.dict("rag_eval.cli.BACKEND_MAP", {"openai": MagicMock(return_value=backend)}):
        return CliRunner().invoke(
            main,
            [
                "reliability",
                "--dataset", _dataset(tmp_path),
                "--backend", "openai",
                "--runs", "2",
            ],
        )


def test_reliability_exits_1_when_nothing_was_measured(tmp_path):
    result = _invoke(tmp_path, "unparseable judge reply")
    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert "no sample scored in at least two runs" in result.output


def test_reliability_exits_0_when_a_sample_scores(tmp_path):
    result = _invoke(tmp_path, "0.85")
    assert result.exit_code == 0, result.output
