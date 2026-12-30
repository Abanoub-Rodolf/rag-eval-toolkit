"""The README's --config example must describe the file `init` writes.

`rag-eval init` writes backend: openai and model: gpt-5.1, and the README runs
that file with --config. Saying the examples used llama3 sent a first-time
reader into an OpenAI backend-init failure instead of a local run.
"""
import os

import yaml
from click.testing import CliRunner

from rag_eval.cli import main

README = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "README.md"
)


def readme_text():
    with open(README, encoding="utf-8") as f:
        return f.read()


def init_template():
    runner = CliRunner()
    with runner.isolated_filesystem():
        assert runner.invoke(main, ["init"]).exit_code == 0
        with open("eval_config.yaml") as f:
            return yaml.safe_load(f)


def test_readme_names_the_backend_and_model_the_config_example_runs():
    cfg = init_template()
    text = readme_text()
    assert f"backend: {cfg['backend']}" in text
    assert f"model: {cfg['model']}" in text


def test_readme_does_not_claim_every_example_uses_the_ollama_default():
    assert "examples below use the default" not in readme_text()
