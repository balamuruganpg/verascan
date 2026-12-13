"""Regression coverage for the VeraScan 0.6.7 CLI and file handling hunt."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import pytest
from typer.testing import CliRunner

from verascan.cli import app
from verascan.report import ContaminationReport, MatchRecord

runner = CliRunner()


@pytest.fixture
def datasets(tmp_path: Path) -> tuple[Path, Path]:
    train, evaluation = tmp_path / "train.jsonl", tmp_path / "eval.jsonl"
    train.write_text('{"text":"same"}\n', encoding="utf-8")
    evaluation.write_text('{"text":"same"}\n{"text":"unseen"}\n', encoding="utf-8")
    return train, evaluation


def _run(command: str, *args):
    return runner.invoke(app, [command, *(str(arg) for arg in args), "--no-progress"])


def _check(datasets: tuple[Path, Path], *args, methods="exact"):
    return _run("check", "--train", datasets[0], "--eval", datasets[1], "--methods", methods, *args)


def _user_error(result, *messages: str):
    assert result.exit_code == 2, result.output
    assert "Traceback" not in result.output
    assert "Error:" in result.stderr
    for message in messages:
        assert message in result.stderr


@pytest.mark.parametrize("command", ["check", "audit", "split"])
def test_hunt6_1_duplicate_csv_header_is_a_user_error(tmp_path, datasets, command):
    path = tmp_path / "duplicate.csv"
    path.write_text("text,text\nhello,world\n", encoding="utf-8")
    if command == "check":
        result = _check((path, datasets[1]), "--fail-above", "0")
    elif command == "audit":
        result = _run("audit", "--train", path, "--methods", "exact", "--synthetic")
    else:
        result = _run("split", "--input", path, "--methods", "exact")
    _user_error(result, "duplicate.csv", "Duplicate", "text")


def test_hunt6_2_csv_parser_error_is_a_user_error(tmp_path, datasets):
    path = tmp_path / "long.csv"
    path.write_text('text\n"' + "A" * (csv.field_size_limit() + 1) + '"\n', encoding="utf-8")
    _user_error(_check((path, datasets[1])), "long.csv", "line 2", "field larger")


@pytest.mark.parametrize(
    ("command", "output_flag", "kind", "input_index"),
    [
        ("check", "--output", "symlink", 0),
        ("check", "--output", "hardlink", 0),
        ("check", "--output-cleaned", "direct", 1),
        ("check", "--output-json", "hardlink", 1),
        ("audit", "--output-json", "hardlink", 0),
        ("gpu", "--output", "symlink", 0),
        ("split", "--output-eval", "direct", 0),
    ],
)
def test_hunt6_3_output_cannot_alias_input(tmp_path, command, output_flag, kind, input_index):
    train, evaluation = tmp_path / "train.json", tmp_path / "eval.json"
    for path in (train, evaluation):
        path.write_text('[{"text":"same"}]', encoding="utf-8")
    source = (train, evaluation)[input_index]
    original = source.read_bytes()
    target = tmp_path / "alias.json"
    if kind == "symlink":
        target.symlink_to(source)
    elif kind == "hardlink":
        os.link(source, target)
    else:
        target = source
    args = (output_flag, target)
    if command == "check":
        result = _check((train, evaluation), *args)
    elif command == "split":
        result = _run(command, "--input", train, "--methods", "exact", *args)
    elif command == "audit":
        result = _run(command, "--train", train, "--methods", "exact", "--synthetic", *args)
    else:
        result = _run(command, "--train", train, "--synthetic", *args)
    _user_error(result, output_flag, "input")
    assert source.read_bytes() == original
    assert target.read_bytes() == original


def test_hunt6_4_hardlinked_outputs_fail_before_write(tmp_path, datasets):
    report, cleaned = tmp_path / "report.json", tmp_path / "cleaned.json"
    report.write_text("sentinel", encoding="utf-8")
    os.link(report, cleaned)
    result = _check(datasets, "--output", report, "--output-cleaned", cleaned)
    _user_error(result, "--output and --output-cleaned must use different paths")
    assert report.read_text() == cleaned.read_text() == "sentinel"


def test_hunt6_5_documented_pdf_and_json_command(tmp_path, datasets):
    pdf, sidecar = tmp_path / "report.pdf", tmp_path / "report.json"
    result = _check(datasets, "--output", pdf, "--output-json", sidecar, methods="exact,fuzzy")
    assert result.exit_code == 0, result.output
    assert pdf.read_bytes().startswith(b"%PDF-")
    assert json.loads(sidecar.read_text())["total_matches"] == 1


@pytest.mark.parametrize(
    ("command", "methods", "threshold"),
    [
        ("check", "exact", "2"),
        ("check", "exact", "-0.1"),
        ("check", "exact", "nan"),
        ("check", "ngram", "2"),
        ("audit", "exact", "2"),
        ("split", "ngram", "2"),
    ],
)
def test_hunt6_6_threshold_domain(datasets, command, methods, threshold):
    args = ("--threshold", threshold)
    if command == "check":
        result = _check(datasets, *args, methods=methods)
    elif command == "audit":
        result = _run(command, "--train", datasets[0], "--methods", methods, "--synthetic", *args)
    elif command == "split":
        result = _run(command, "--input", datasets[0], "--methods", methods, *args)
    _user_error(result)
    assert "threshold" in result.stderr.lower()
    assert not result.stdout


@pytest.mark.parametrize(
    ("flag", "value"),
    [("--train-split", "train[:1]"), ("--eval-split", "test[:1]"), ("--config", "main")],
)
def test_hunt6_7_hf_options_for_local_inputs(datasets, flag, value):
    _user_error(_check(datasets, flag, value), "Hugging Face dataset name")


def test_hunt6_8_relative_directory_is_a_local_error(tmp_path, datasets, monkeypatch):
    (tmp_path / "adir").mkdir()
    monkeypatch.chdir(tmp_path)
    result = _check(("adir", datasets[1]))
    _user_error(result, "adir", "directory")
    assert "verascan[hf]" not in result.stderr


def test_hunt6_9_short_csv_row_is_not_an_empty_document(tmp_path):
    train, evaluation = tmp_path / "empty.csv", tmp_path / "short.csv"
    train.write_text('text\n""\n', encoding="utf-8")
    evaluation.write_text("id,text\n7\n", encoding="utf-8")
    _user_error(
        _check((train, evaluation), "--fail-above", "0"), "short.csv", "line 2", "Missing text"
    )
    evaluation.write_text('id,text\n7,""\n', encoding="utf-8")
    assert _check((train, evaluation), "--fail-above", "0").exit_code == 1


@pytest.mark.parametrize("extension", ["csv", "json", "jsonl"])
def test_hunt6_10_cleaned_export_preserves_integer_by_null(tmp_path, datasets, extension):
    evaluation = tmp_path / "mixed.jsonl"
    evaluation.write_text('{"text":"a","n":1}\n{"text":"b","n":null}\n', encoding="utf-8")
    output = tmp_path / f"cleaned.{extension}"
    result = _check((datasets[0], evaluation), "--output-cleaned", output)
    assert result.exit_code == 0, result.output
    exported = output.read_text(encoding="utf-8")
    if extension == "csv":
        assert list(csv.reader(exported.splitlines())) == [["text", "n"], ["a", "1"], ["b", ""]]
    else:
        rows = (
            json.loads(exported)
            if extension == "json"
            else [json.loads(line) for line in exported.splitlines()]
        )
        assert type(rows[0]["n"]) is int
        assert rows[0]["n"] == 1 and rows[1]["n"] is None


@pytest.mark.parametrize(
    ("name", "data", "location"),
    [
        ("bad.jsonl", b'{"text":"ok"}\r\n{"text":"caf\xff"}\n', "line 2"),
        ("bad.csv", b'text\r"ok"\r"caf\xff"\r', "line 3"),
        ("escaped.jsonl", b'{"text":"ok"}\n{"text":"bad \\uD800 char"}\n', "line 2"),
        ("escaped.json", b'[{"text":"ok"},{"text":"bad \\uD800 char"}]', "row 2"),
    ],
)
def test_hunt6_11_unicode_errors_name_file_and_location(tmp_path, datasets, name, data, location):
    evaluation = tmp_path / name
    evaluation.write_bytes(data)
    _user_error(_check((datasets[0], evaluation)), name, location)


def test_hunt6_12_repeated_methods_are_listed_once(tmp_path, datasets):
    output = tmp_path / "report.json"
    result = _check(datasets, "--output", output, methods="exact,exact,fuzzy")
    assert result.exit_code == 0, result.output
    assert json.loads(output.read_text())["methods_used"] == ["exact", "fuzzy"]
    assert "exact, exact" not in result.stdout


def test_hunt6_13_extra_csv_fields_are_rejected(tmp_path, datasets):
    evaluation = tmp_path / "extra.csv"
    evaluation.write_text("text,note\nhello,world,EXTRA\n", encoding="utf-8")
    _user_error(_check((datasets[0], evaluation)), "extra.csv", "line 2", "EXTRA")


def test_hunt6_14_html_labels_nul_in_text_and_search(tmp_path):
    text = 'hello\0world <script>alert(1)</script> & "quotes" café α'
    report = ContaminationReport(
        train_size=1, eval_size=1, matches=[MatchRecord(0, 0, text, text, 1.0, "exact")]
    )
    output = tmp_path / "report.html"
    report.to_html(str(output))
    rendered = output.read_text(encoding="utf-8")
    assert "\0" not in rendered
    assert "data-text='hello[U+0000 omitted]world" in rendered
    assert "hello[U+0000 omitted]world &lt;script&gt;" in rendered


def test_hunt6_15_check_creates_output_parents(tmp_path, datasets):
    output = tmp_path / "nested" / "report.json"
    result = _check(datasets, "--output", output)
    assert result.exit_code == 0, result.output
    assert json.loads(output.read_text())["contamination_rate"] == 0.5
