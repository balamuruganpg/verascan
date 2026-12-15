"""Regression coverage for the VeraScan 0.7.1 verification hunt."""

from __future__ import annotations

import csv
import json

import pandas as pd
import pytest

import verascan
from tests.test_hunt6_regressions import _check, _user_error
from verascan.loaders import load_eval_payload


def _write_dataset(tmp_path, name, record):
    path = tmp_path / name
    if path.suffix == ".json":
        path.write_text(f"[{record}]", encoding="utf-8")
    else:
        path.write_text(f"{record}\n", encoding="utf-8")
    return path


def _reject_overflow(tmp_path, record, suffix):
    train = _write_dataset(tmp_path, "train.jsonl", '{"text":"other"}')
    evaluation = _write_dataset(tmp_path, f"eval.{suffix}", record)
    original = evaluation.read_bytes()
    report = tmp_path / "report.json"
    cleaned = tmp_path / "cleaned.json"
    report.write_bytes(b"sentinel")
    cleaned.write_bytes(b"sentinel-cleaned")
    result = _check(
        (train, evaluation),
        "--fail-above",
        "0",
        "--output",
        report,
        "--output-cleaned",
        cleaned,
    )
    return evaluation, original, report, cleaned, result


@pytest.mark.parametrize(
    ("number", "train_text", "suffix", "place"),
    [
        ("1e309", "inf", "jsonl", "on line 1"),
        ("1e309", "Inf", "jsonl", "on line 1"),
        ("-1e309", "-inf", "jsonl", "on line 1"),
        ("-1e309", "-Inf", "jsonl", "on line 1"),
        ("-1e309", "-INF", "jsonl", "on line 1"),
        ("1.7976931348623159e+308", "inf", "json", "at row 1"),
    ],
)
def test_hunt10_1_overflowing_json_number_does_not_take_the_gate(
    tmp_path, number, train_text, suffix, place
):
    train = _write_dataset(tmp_path, "train.jsonl", json.dumps({"text": train_text}))
    evaluation = _write_dataset(tmp_path, f"eval.{suffix}", f'{{"text":{number}}}')
    original = evaluation.read_bytes()
    report = tmp_path / "report.json"
    report.write_bytes(b"sentinel")
    result = _check((train, evaluation), "--fail-above", "0", "--output", report)
    _user_error(
        result,
        "Invalid JSON",
        place,
        evaluation.name,
        f"{number} is not a finite JSON number.",
    )
    assert "Contamination rate" not in result.output
    assert "Exact matches" not in result.output
    assert report.read_bytes() == b"sentinel"
    assert evaluation.read_bytes() == original


@pytest.mark.parametrize("suffix", ["json", "jsonl"])
@pytest.mark.parametrize(
    "record",
    [
        '{"text":1e309,"text":"safe"}',
        '{"text":"safe","text":1e309}',
        '{"text":"dup","v":1e309,"v":2}',
        '{"text":"hello","w":1e309}',
        '{"text":"keep","nums":[1e309,-1e309,1]}',
    ],
)
def test_hunt10_1_duplicate_member_cannot_hide_overflow(tmp_path, suffix, record):
    evaluation, original, report, cleaned, result = _reject_overflow(tmp_path, record, suffix)
    place = "at row 1" if suffix == "json" else "on line 1"
    _user_error(
        result, "Invalid JSON", place, evaluation.name, "1e309 is not a finite JSON number."
    )
    assert "Contamination rate" not in result.output
    assert report.read_bytes() == b"sentinel"
    assert cleaned.read_bytes() == b"sentinel-cleaned"
    assert evaluation.read_bytes() == original


@pytest.mark.parametrize("literal", ["Infinity", "-Infinity", "NaN"])
@pytest.mark.parametrize("suffix", ["json", "jsonl"])
def test_hunt10_1_nonstandard_tokens_still_exit_2(tmp_path, literal, suffix):
    record = f'{{"text":"same","weight":[{literal}]}}'
    evaluation, original, report, cleaned, result = _reject_overflow(tmp_path, record, suffix)
    _user_error(result, "Invalid JSON", evaluation.name, f"{literal} is not a JSON number.")
    assert "finite JSON number" not in result.stderr
    assert "Contamination rate" not in result.output
    assert report.read_bytes() == b"sentinel"
    assert cleaned.read_bytes() == b"sentinel-cleaned"
    assert evaluation.read_bytes() == original


@pytest.mark.parametrize("text", ["1e309", "Infinity"])
def test_hunt10_1_number_spellings_in_strings_do_not_match_inf(tmp_path, text):
    train = _write_dataset(tmp_path, "train.jsonl", '{"text":"inf"}')
    evaluation = _write_dataset(tmp_path, "eval.jsonl", json.dumps({"text": text}))
    result = _check((train, evaluation), "--fail-above", "0")
    assert result.exit_code == 0, result.output
    assert "Total matches   : 0" in result.output


def test_hunt10_1_finite_numbers_load_and_export_at_full_precision(tmp_path):
    train = _write_dataset(tmp_path, "train.jsonl", '{"text":"inf"}')
    evaluation = tmp_path / "eval.jsonl"
    evaluation.write_text(
        '{"text":1e308,"weight":1.7976931348623157e+308,"small":5e-324,"plain":1e308}\n',
        encoding="utf-8",
    )
    cleaned = tmp_path / "cleaned.json"
    result = _check((train, evaluation), "--fail-above", "0", "--output-cleaned", cleaned)
    assert result.exit_code == 0, result.output
    assert "Total matches   : 0" in result.output
    assert json.loads(cleaned.read_text(encoding="utf-8")) == [
        {
            "text": "1e+308",
            "weight": 1.7976931348623157e308,
            "small": 5e-324,
            "plain": 1e308,
        }
    ]


def _repeated_frame():
    return pd.DataFrame(
        [["hello", 1, 2], ["world", 3, 4]],
        columns=["text", "id", "id"],
        dtype=object,
    )


def _split_outputs(tmp_path, train_name, eval_name):
    train = tmp_path / train_name
    evaluation = tmp_path / eval_name
    train.write_bytes(b"KEEP\n")
    evaluation.write_bytes(b"KEEP-EVAL\n")
    return train, evaluation


@pytest.mark.parametrize("eval_suffix", ["json", "jsonl"])
def test_hunt10_2_split_does_not_commit_the_first_output(tmp_path, eval_suffix):
    train, evaluation = _split_outputs(tmp_path, "out_train.csv", f"out_eval.{eval_suffix}")
    with pytest.raises(
        ValueError, match="DataFrame columns must be unique for JSON record exports"
    ):
        verascan.split(
            _repeated_frame(),
            eval_size=1,
            methods=["exact"],
            seed=0,
            output_train=str(train),
            output_eval=str(evaluation),
            show_progress=False,
        )
    assert train.read_bytes() == b"KEEP\n"
    assert evaluation.read_bytes() == b"KEEP-EVAL\n"


@pytest.mark.parametrize("train_suffix", ["json", "jsonl"])
def test_hunt10_2_reversed_suffix_split_leaves_both_files(tmp_path, train_suffix):
    train, evaluation = _split_outputs(tmp_path, f"out_train.{train_suffix}", "out_eval.csv")
    with pytest.raises(
        ValueError, match="DataFrame columns must be unique for JSON record exports"
    ):
        verascan.split(
            _repeated_frame(),
            eval_size=1,
            methods=["exact"],
            seed=0,
            output_train=str(train),
            output_eval=str(evaluation),
            show_progress=False,
        )
    assert train.read_bytes() == b"KEEP\n"
    assert evaluation.read_bytes() == b"KEEP-EVAL\n"


def test_hunt10_2_csv_exports_keep_repeated_labels(tmp_path):
    train, evaluation = _split_outputs(tmp_path, "out_train.csv", "out_eval.csv")
    verascan.split(
        _repeated_frame(),
        eval_size=1,
        methods=["exact"],
        seed=0,
        output_train=str(train),
        output_eval=str(evaluation),
        show_progress=False,
    )

    def rows(path):
        with path.open(newline="", encoding="utf-8") as source:
            return list(csv.reader(source))

    train_rows, eval_rows = rows(train), rows(evaluation)
    assert train_rows[0] == ["text", "id", "id"]
    assert eval_rows[0] == ["text", "id", "id"]
    assert sorted(train_rows[1:] + eval_rows[1:]) == [["hello", "1", "2"], ["world", "3", "4"]]


def _deep_document(depth: int) -> str:
    return '{"text":' + ("[" * depth) + "1" + ("]" * depth) + "}"


@pytest.mark.parametrize(("suffix", "place"), [("json", "at row 1"), ("jsonl", "on line 1")])
def test_hunt10_3_deep_json_names_the_file(tmp_path, suffix, place):
    train = _write_dataset(tmp_path, "train.jsonl", '{"text":"alpha"}')
    evaluation = tmp_path / f"deep.{suffix}"
    text = _deep_document(2000)
    evaluation.write_text(text + ("\n" if suffix == "jsonl" else ""), encoding="utf-8")
    report = tmp_path / "report.json"
    report.write_bytes(b"sentinel")
    with pytest.raises(ValueError, match="nested too deeply") as caught:
        load_eval_payload(evaluation)
    assert evaluation.name in str(caught.value)
    assert place in str(caught.value)
    assert isinstance(caught.value.__cause__, RecursionError)
    result = _check((train, evaluation), "--fail-above", "0", "--output", report)
    _user_error(
        result, "Invalid JSON", place, evaluation.name, "JSON document is nested too deeply."
    )
    assert "maximum recursion depth exceeded" not in result.stderr
    assert "Contamination rate" not in result.output
    assert report.read_bytes() == b"sentinel"


def test_hunt10_3_parser_recursion_names_the_file(tmp_path):
    train = _write_dataset(tmp_path, "train.jsonl", '{"text":"alpha"}')
    evaluation = tmp_path / "deep.json"
    evaluation.write_text(_deep_document(20000), encoding="utf-8")
    report = tmp_path / "report.json"
    report.write_bytes(b"sentinel")
    with pytest.raises(ValueError, match="nested too deeply") as caught:
        load_eval_payload(evaluation)
    assert f"in '{evaluation}'" in str(caught.value)
    assert isinstance(caught.value.__cause__, RecursionError)
    result = _check((train, evaluation), "--fail-above", "0", "--output", report)
    _user_error(
        result,
        f"Invalid JSON in '{evaluation}': JSON document is nested too deeply.",
    )
    assert "maximum recursion depth exceeded" not in result.stderr
    assert report.read_bytes() == b"sentinel"


def test_hunt10_3_shallow_nesting_loads(tmp_path):
    depth = 12
    box = 1
    for _ in range(depth):
        box = [box]
    document = {"text": "alpha", "box": box}
    evaluation = tmp_path / "eval.json"
    evaluation.write_text(json.dumps(document), encoding="utf-8")
    payload = load_eval_payload(evaluation)
    assert payload.texts == ["alpha"]
    assert payload.records is not None
    assert payload.records[0]["box"] == box
    train = _write_dataset(tmp_path, "train.jsonl", '{"text":"other"}')
    result = _check((train, evaluation), "--fail-above", "0")
    assert result.exit_code == 0, result.output
    assert "Total matches   : 0" in result.output
    assert "nested too deeply" not in result.output
