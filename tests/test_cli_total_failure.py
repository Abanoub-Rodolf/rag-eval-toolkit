"""CLI exit codes must fail closed: zero measured samples is a failure.

A run where every sample fails to score used to print an empty summary,
write report.json and exit 0, so a CI gate on the exit code saw success.
A non-dict YAML config crashed with a raw AttributeError instead of the
clean exit-1 path every other setup error uses.
"""
import json
from unittest.mock import MagicMock, patch

from click.testing import CliRunner

from rag_eval.cli import main


def _backend(generate_value):
    b = MagicMock()
    b.model = "test-model"
    b.generate.return_value = generate_value
    return b


def _dataset(tmp_path):
    ds = tmp_path / "data.jsonl"
    ds.write_text(
        '{"question":"Q","context":"C","answer":"A"}\n'
        '{"question":"Q2","context":"C2","answer":"A2"}\n'
    )
    return str(ds)


def test_run_exits_1_when_every_sample_fails(tmp_path):
    out = str(tmp_path / "results.json")
    backend = _backend("unparseable judge reply")
    with patch.dict(
        "rag_eval.cli.BACKEND_MAP", {"openai": MagicMock(return_value=backend)}
    ):
        result = CliRunner().invoke(
            main,
            ["run", "--dataset", _dataset(tmp_path), "--backend", "openai",
             "--output", out],
        )
    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    data = json.loads(open(out).read())
    assert data["averages"] == {}


def test_run_still_exits_0_when_some_samples_score(tmp_path):
    out = str(tmp_path / "results.json")
    backend = _backend("0.85")
    # 2 rows x 2 default metrics = 4 calls, so one value per call: a short
    # side_effect raises StopIteration inside a worker thread, and on Python
    # 3.11 and older asyncio cannot raise that into a Future (set_exception
    # raises TypeError, the future stays pending, gather never returns), so the
    # suite hung instead of failing.
    backend.generate.side_effect = ["unparseable judge reply", "0.85", "0.85", "0.85"]
    with patch.dict(
        "rag_eval.cli.BACKEND_MAP", {"openai": MagicMock(return_value=backend)}
    ):
        result = CliRunner().invoke(
            main,
            ["run", "--dataset", _dataset(tmp_path), "--backend", "openai",
             "--output", out],
        )
    assert result.exit_code == 0


def test_non_dict_yaml_config_exits_1_cleanly(tmp_path):
    cfg = tmp_path / "config.yaml"
    cfg.write_text("- just\n- a\n- list\n")
    result = CliRunner().invoke(main, ["run", "--config", str(cfg)])
    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert "config" in result.output.lower()
