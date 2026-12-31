"""Claude burn 2026-12-31 regressions (0.7.32): audit local-train config,
trailing space/dot paths, empty output paths, `.json` in help text."""

from __future__ import annotations

import pytest
from typer.testing import CliRunner

from verascan.audit import audit
from verascan.cli import app
from verascan.loaders import is_local_source
from verascan.split import split

runner = CliRunner()
ROW = '{"text":"The capital of France is Paris."}\n'


@pytest.fixture
def files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "train.jsonl").write_text(ROW, encoding="utf-8")
    (tmp_path / "eval.jsonl").write_text(ROW, encoding="utf-8")
    return tmp_path


def test_h41_audit_cli_rejects_config_for_local_train(files):
    result = runner.invoke(
        app,
        ["audit", "--train", "train.jsonl", "--benchmarks", "gsm8k", "--synthetic",
         "--config", "foo", "--no-progress", "--output", "r.json"],
    )
    assert result.exit_code == 2
    assert "train config requires a Hugging Face dataset name" in result.output
    assert not (files / "r.json").exists()


@pytest.mark.parametrize("option", ["config", "train_config"])
def test_h41_audit_api_rejects_config_for_local_train(files, option):
    with pytest.raises(ValueError, match="train config requires a Hugging Face"):
        audit("train.jsonl", ["gsm8k"], synthetic=True, show_progress=False, **{option: "foo"})


def test_h41_audit_local_train_without_config_still_runs(files):
    report = audit("train.jsonl", ["gsm8k"], synthetic=True, show_progress=False)
    assert report.eval_size == 5


@pytest.mark.parametrize("source", ["train.jsonl ", "train.jsonl.", "train.jsonl. ", "x.CSV  "])
def test_h41_trailing_space_or_dot_path_is_local(source):
    assert is_local_source(source)


@pytest.mark.parametrize("source", ["openai/gsm8k", "squad", "cais/mmlu"])
def test_h41_dataset_names_stay_remote(source):
    assert not is_local_source(source)


@pytest.mark.parametrize("source", ["train.jsonl ", "train.jsonl."])
def test_h41_check_trailing_space_or_dot_fails_as_missing_file(files, source):
    result = runner.invoke(
        app, ["check", "--train", source, "--eval", "eval.jsonl", "--no-progress"]
    )
    assert result.exit_code == 2
    assert "Not a data file" in result.output
    assert "datasets library" not in result.output


@pytest.mark.parametrize("option", ["--output", "--output-cleaned"])
def test_h41_check_rejects_empty_output_path(files, option):
    result = runner.invoke(
        app, ["check", "--train", "train.jsonl", "--eval", "eval.jsonl", option, "",
              "--no-progress"]
    )
    assert result.exit_code == 2
    assert f"{option} path must not be empty" in result.output
    assert "Total matches" not in result.output


def test_h41_audit_rejects_empty_output_path(files):
    result = runner.invoke(
        app, ["audit", "--train", "train.jsonl", "--benchmarks", "gsm8k", "--synthetic",
              "--output", "", "--no-progress"]
    )
    assert result.exit_code == 2
    assert "--output path must not be empty" in result.output


@pytest.mark.parametrize("option", ["--output-train", "--output-eval"])
def test_h41_split_cli_rejects_empty_output_path(files, option):
    result = runner.invoke(
        app, ["split", "--input", "train.jsonl", "--eval-size", "1", option, "",
              "--no-progress"]
    )
    assert result.exit_code == 2
    assert f"{option} path must not be empty" in result.output


def test_h41_split_api_rejects_empty_output_path(files):
    with pytest.raises(ValueError, match="--output-train path must not be empty"):
        split("train.jsonl", eval_size=1, output_train="", show_progress=False)


@pytest.mark.parametrize("command", ["check", "split", "audit"])
def test_h41_help_lists_json_inputs(command):
    result = runner.invoke(app, [command, "--help"], terminal_width=200)
    assert result.exit_code == 0
    assert "CSV, JSONL, or JSON" in " ".join(result.output.split())
