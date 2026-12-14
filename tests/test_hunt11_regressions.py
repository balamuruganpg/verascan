"""Regression coverage for the VeraScan 0.7.2 verification hunt."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from decimal import Decimal

import pandas as pd
import pytest

import verascan
from tests.test_hunt6_regressions import _run, _user_error
from verascan.loaders import load_eval_payload, write_dataset


def _nested(depth: int):
    box: object = [0]
    for _ in range(depth):
        box = [box]
    return box


def _keep(path, payload: bytes = b"KEEP") -> None:
    path.write_bytes(payload)


def _scored_frame():
    return pd.DataFrame([["original text", "999"]], columns=["1", 1])


def _split_paths(tmp_path, train_name="train.json", eval_name="eval.json"):
    train = tmp_path / train_name
    evaluation = tmp_path / eval_name
    train.write_bytes(b"TRAIN-KEEP")
    evaluation.write_bytes(b"EVAL-KEEP")
    return train, evaluation


def _assert_unchanged(train, evaluation) -> None:
    assert train.read_bytes() == b"TRAIN-KEEP"
    assert evaluation.read_bytes() == b"EVAL-KEEP"


@pytest.mark.parametrize("suffix", ["json", "jsonl"])
def test_hunt11_1_stringified_labels_do_not_replace_the_scored_text(tmp_path, suffix):
    frame = _scored_frame()
    report = verascan.check(["999"], frame, column="1", methods=["exact"], show_progress=False)
    assert report.total_matches == 0
    assert report.eval_texts == ["original text"]
    cleaned = report.cleaned_eval()
    assert list(cleaned.columns) == ["1", 1]
    assert cleaned.to_numpy().tolist() == [["original text", "999"]]

    path = tmp_path / f"cleaned.{suffix}"
    _keep(path)
    with pytest.raises(ValueError, match="DataFrame columns must be unique for JSON record exports"):
        report.to_cleaned(str(path))
    assert path.read_bytes() == b"KEEP"


def test_hunt11_1_flagged_json_does_not_invent_the_other_column(tmp_path):
    frame = _scored_frame()
    report = verascan.check(
        ["original text"], frame, column="1", methods=["exact"], show_progress=False
    )
    assert report.eval_texts == ["original text"]
    assert [match.score for match in report.matches] == [1.0]
    path = tmp_path / "flagged.json"
    _keep(path)
    with pytest.raises(ValueError, match="DataFrame columns must be unique for JSON record exports"):
        report.to_contaminated(str(path))
    assert path.read_bytes() == b"KEEP"
    assert list(report.contaminated_eval().columns) == ["1", 1]


def test_hunt11_1_list_of_dicts_uses_the_same_column_rule(tmp_path):
    rows = [{"1": "original text", 1: "999"}]
    report = verascan.check(["999"], rows, column="1", methods=["exact"], show_progress=False)
    assert report.total_matches == 0
    assert report.eval_texts == ["original text"]
    path = tmp_path / "cleaned.json"
    _keep(path)
    with pytest.raises(ValueError, match="DataFrame columns must be unique for JSON record exports"):
        report.to_cleaned(str(path))
    assert path.read_bytes() == b"KEEP"


@pytest.mark.parametrize(
    ("columns", "values"),
    [
        (["text", 1, "1"], ["v0", "v1", "v2"]),
        (["text", 1.0, "1.0"], ["v0", "v1", "v2"]),
        (["text", True, "True"], ["hello", 10, 20]),
        (["text", float("nan"), "nan"], ["v0", "v1", "v2"]),
    ],
)
def test_hunt11_1_other_stringified_labels_raise_before_open(tmp_path, columns, values):
    frame = pd.DataFrame([values], columns=columns)
    report = verascan.check(["other"], frame, column="text", methods=["exact"], show_progress=False)
    path = tmp_path / "cleaned.json"
    _keep(path)
    with pytest.raises(ValueError, match="DataFrame columns must be unique for JSON record exports"):
        report.to_cleaned(str(path))
    assert path.read_bytes() == b"KEEP"


def test_hunt11_1_csv_reloads_the_scored_text(tmp_path):
    frame = _scored_frame()
    report = verascan.check(["999"], frame, column="1", methods=["exact"], show_progress=False)
    path = tmp_path / "cleaned.csv"
    _keep(path)
    report.to_cleaned(str(path))
    assert path.read_text(encoding="utf-8") == '"1","1 [int]"\n"original text","999"\n'
    assert load_eval_payload(path, column="1").texts == ["original text"]
    reloaded = verascan.check(["999"], path, column="1", methods=["exact"], show_progress=False)
    assert reloaded.total_matches == 0
    assert reloaded.eval_texts == ["original text"]
    scored = verascan.check(
        ["original text"], path, column="1", methods=["exact"], show_progress=False
    )
    assert scored.eval_texts == ["original text"]
    assert [match.score for match in scored.matches] == [1.0]


@pytest.mark.parametrize(
    ("columns", "values", "column", "text"),
    [
        (["text", 1, "1"], ["v0", "v1", "v2"], "1", "v2"),
        (["text", 1.0, "1.0"], ["v0", "v1", "v2"], "1.0", "v2"),
        (["text", True, "True"], ["hello", 10, 20], "True", "20"),
        (["text", float("nan"), "nan"], ["v0", "v1", "v2"], "nan", "v2"),
    ],
)
def test_hunt11_1_csv_keeps_every_value_under_a_reloadable_header(
    tmp_path, columns, values, column, text
):
    frame = pd.DataFrame([values], columns=columns)
    report = verascan.check(["other"], frame, column="text", methods=["exact"], show_progress=False)
    path = tmp_path / "cleaned.csv"
    report.to_cleaned(str(path))
    payload = load_eval_payload(path, column=column)
    assert payload.texts == [text]
    assert load_eval_payload(path, column="text").texts == [str(values[0])]
    with path.open(newline="", encoding="utf-8") as source:
        rows = list(csv.reader(source))
    assert rows[0].count(column) == 1
    assert sorted(rows[1]) == sorted(str(value) if value == value else "v1" for value in values)


def test_hunt11_1_nested_object_keys_do_not_collapse(tmp_path):
    frame = pd.DataFrame({"text": ["hello"], "meta": [{"1": "a", 1: "b"}]})
    path = tmp_path / "cleaned.json"
    _keep(path)
    with pytest.raises(ValueError, match="JSON object keys must be unique for record exports"):
        write_dataset(frame, str(path), column="text")
    assert path.read_bytes() == b"KEEP"


def test_hunt11_1_unique_columns_and_repeated_csv_labels_still_round_trip(tmp_path):
    frame = pd.DataFrame({"text": ["original text"], "note": ["keep"]})
    report = verascan.check(["other"], frame, methods=["exact"], show_progress=False)
    path = tmp_path / "cleaned.json"
    report.to_cleaned(str(path))
    assert json.loads(path.read_text(encoding="utf-8")) == [{"text": "original text", "note": "keep"}]
    assert load_eval_payload(path, column="text").texts == ["original text"]

    repeated = pd.DataFrame(
        [["hello", 1, 2]],
        columns=["text", "id", "id"],
        dtype=object,
    )
    csv_path = tmp_path / "repeated.csv"
    json_path = tmp_path / "repeated.json"
    _keep(json_path)
    report = verascan.check(["other"], repeated, methods=["exact"], show_progress=False)
    report.to_cleaned(str(csv_path))
    with csv_path.open(newline="", encoding="utf-8") as source:
        assert list(csv.reader(source)) == [["text", "id", "id"], ["hello", "1", "2"]]
    with pytest.raises(ValueError, match="DataFrame columns must be unique for JSON record exports"):
        report.to_cleaned(str(json_path))
    assert json_path.read_bytes() == b"KEEP"


@pytest.mark.parametrize(
    ("train_name", "eval_name"),
    [
        ("train.json", "eval.json"),
        ("train.jsonl", "eval.jsonl"),
        ("train.csv", "eval.json"),
        ("train.json", "eval.csv"),
    ],
)
def test_hunt11_1_split_leaves_both_files_when_json_keys_collide(tmp_path, train_name, eval_name):
    train, evaluation = _split_paths(tmp_path, train_name, eval_name)
    frame = pd.DataFrame(
        [["original text", "999"], ["other text", "888"]],
        columns=["1", 1],
    )
    with pytest.raises(ValueError, match="DataFrame columns must be unique for JSON record exports"):
        verascan.split(
            frame,
            eval_size=1,
            methods=["exact"],
            seed=0,
            column="1",
            output_train=str(train),
            output_eval=str(evaluation),
            show_progress=False,
        )
    _assert_unchanged(train, evaluation)


def test_hunt11_1_csv_split_reloads_each_string_column(tmp_path):
    train, evaluation = _split_paths(tmp_path, "train.csv", "eval.csv")
    frame = pd.DataFrame(
        [["original text", "999"], ["other text", "888"]],
        columns=["1", 1],
    )
    verascan.split(
        frame,
        eval_size=1,
        methods=["exact"],
        seed=0,
        column="1",
        output_train=str(train),
        output_eval=str(evaluation),
        show_progress=False,
    )
    reloaded = sorted(
        load_eval_payload(train, column="1").texts + load_eval_payload(evaluation, column="1").texts
    )
    assert reloaded == ["original text", "other text"]
    combined = train.read_text(encoding="utf-8") + evaluation.read_text(encoding="utf-8")
    assert "999" in combined
    assert "888" in combined


def test_hunt11_1_failed_split_does_not_create_a_parent(tmp_path):
    frame = _scored_frame()
    train = tmp_path / "missing" / "train.json"
    evaluation = tmp_path / "missing" / "eval.json"
    with pytest.raises(ValueError, match="DataFrame columns must be unique for JSON record exports"):
        verascan.split(
            frame,
            eval_size=1,
            methods=["exact"],
            seed=0,
            column="1",
            output_train=str(train),
            output_eval=str(evaluation),
            show_progress=False,
        )
    assert not train.parent.exists()


def test_hunt11_2_deep_cell_split_leaves_both_files(tmp_path):
    train, evaluation = _split_paths(tmp_path)
    frame = pd.DataFrame({"text": ["alpha", "beta"], "box": [_nested(1200), 1]})
    with pytest.raises(ValueError, match="Dataset value is nested too deeply") as caught:
        verascan.split(
            frame,
            eval_size=1,
            methods=["exact"],
            seed=0,
            output_train=str(train),
            output_eval=str(evaluation),
            show_progress=False,
        )
    assert isinstance(caught.value.__cause__, RecursionError)
    assert "maximum recursion depth exceeded" not in str(caught.value)
    _assert_unchanged(train, evaluation)


@pytest.mark.parametrize("suffix", ["json", "jsonl"])
def test_hunt11_2_deep_cell_export_does_not_truncate(tmp_path, suffix):
    frame = pd.DataFrame({"text": ["alpha"], "box": [_nested(1200)]})
    report = verascan.check(["other"], frame, methods=["exact"], show_progress=False)
    path = tmp_path / f"cleaned.{suffix}"
    _keep(path)
    with pytest.raises(ValueError, match="Dataset value is nested too deeply") as caught:
        report.to_cleaned(str(path))
    assert isinstance(caught.value.__cause__, RecursionError)
    assert path.read_bytes() == b"KEEP"


def test_hunt11_2_shallow_nested_cell_still_exports(tmp_path):
    # Pytest's own frames consume the recursion budget, so the 994-deep cell
    # is exported from a fresh interpreter, matching the 2016-byte boundary.
    path = tmp_path / "cleaned.json"
    program = tmp_path / "export_deep.py"
    program.write_text(
        "\n".join(
            [
                "import json",
                "import pandas as pd",
                "from verascan.loaders import write_dataset",
                "box = [0]",
                "for _ in range(994):",
                "    box = [box]",
                "frame = pd.DataFrame({'text': ['alpha'], 'box': [box]})",
                f"path = {str(path)!r}",
                "write_dataset(frame, path, column='text')",
                "payload = json.load(open(path, encoding='utf-8'))",
                "assert payload == [{'text': 'alpha', 'box': box}]",
                "assert len(open(path, 'rb').read()) == 2016",
            ]
        ),
        encoding="utf-8",
    )
    completed = subprocess.run([sys.executable, str(program)], check=False, capture_output=True)
    assert completed.returncode == 0, completed.stderr.decode()

    modest = _nested(20)
    frame = pd.DataFrame({"text": ["alpha"], "box": [modest]})
    report = verascan.check(["other"], frame, methods=["exact"], show_progress=False)
    cleaned = tmp_path / "modest.json"
    report.to_cleaned(str(cleaned))
    assert json.loads(cleaned.read_text(encoding="utf-8")) == [{"text": "alpha", "box": modest}]


@pytest.mark.parametrize(
    ("train_name", "eval_name"),
    [("train.csv", "eval.json"), ("train.json", "eval.jsonl")],
)
def test_hunt11_2_deep_cell_does_not_commit_the_other_split(tmp_path, train_name, eval_name):
    train, evaluation = _split_paths(tmp_path, train_name, eval_name)
    box = _nested(1200)
    frame = pd.DataFrame({"text": ["alpha", "beta"], "box": [box, box]})
    with pytest.raises(ValueError, match="nested too deeply"):
        verascan.split(
            frame,
            eval_size=1,
            methods=["exact"],
            seed=0,
            output_train=str(train),
            output_eval=str(evaluation),
            show_progress=False,
        )
    _assert_unchanged(train, evaluation)


def _decimal_frame(value):
    return pd.DataFrame({"text": ["row-a", "row-b"], "meta": [value, 1]})


@pytest.mark.parametrize(
    "value",
    [
        Decimal("NaN"),
        Decimal("Infinity"),
        Decimal("-Infinity"),
        Decimal("1E+10000"),
        Decimal("sNaN"),
    ],
)
def test_hunt11_3_nonfinite_decimal_split_leaves_both_files(tmp_path, value):
    train, evaluation = _split_paths(tmp_path)
    with pytest.raises(ValueError, match="is not a finite JSON number") as caught:
        verascan.split(
            _decimal_frame(value),
            eval_size=1,
            methods=["exact"],
            seed=0,
            output_train=str(train),
            output_eval=str(evaluation),
            show_progress=False,
        )
    assert not isinstance(caught.value, OverflowError)
    assert "OverflowError" not in str(caught.value)
    _assert_unchanged(train, evaluation)


@pytest.mark.parametrize(
    "value",
    [
        Decimal("NaN"),
        Decimal("Infinity"),
        Decimal("-Infinity"),
        Decimal("1E+10000"),
        Decimal("sNaN"),
    ],
)
def test_hunt11_3_nonfinite_decimal_export_does_not_truncate(tmp_path, value):
    frame = pd.DataFrame({"text": ["hello"], "meta": [value]})
    report = verascan.check(["other"], frame, methods=["exact"], show_progress=False)
    path = tmp_path / "out.json"
    _keep(path)
    with pytest.raises(ValueError, match="is not a finite JSON number"):
        report.to_cleaned(str(path))
    assert path.read_bytes() == b"KEEP"


def test_hunt11_3_nested_decimal_does_not_truncate(tmp_path):
    frame = pd.DataFrame({"text": ["hello"], "meta": [{"weight": Decimal("NaN")}]})
    path = tmp_path / "out.jsonl"
    _keep(path)
    with pytest.raises(ValueError, match="NaN is not a finite JSON number"):
        write_dataset(frame, str(path), column="text")
    assert path.read_bytes() == b"KEEP"


@pytest.mark.parametrize(
    ("train_name", "eval_name"),
    [("train.json", "eval.csv"), ("train.csv", "eval.json")],
)
def test_hunt11_3_decimal_does_not_commit_the_other_split(tmp_path, train_name, eval_name):
    train, evaluation = _split_paths(tmp_path, train_name, eval_name)
    frame = pd.DataFrame(
        {"text": ["row-a", "row-b"], "meta": [Decimal("NaN"), Decimal("Infinity")]}
    )
    with pytest.raises(ValueError, match="is not a finite JSON number"):
        verascan.split(
            frame,
            eval_size=1,
            methods=["exact"],
            seed=0,
            output_train=str(train),
            output_eval=str(evaluation),
            show_progress=False,
        )
    _assert_unchanged(train, evaluation)


def test_hunt11_3_finite_decimal_and_float_nan_still_export(tmp_path):
    finite = pd.DataFrame(
        {"text": ["hello"], "meta": [Decimal("1.5")], "nested": [{"weight": Decimal("2.5")}]}
    )
    report = verascan.check(["other"], finite, methods=["exact"], show_progress=False)
    path = tmp_path / "finite.json"
    report.to_cleaned(str(path))
    assert json.loads(path.read_text(encoding="utf-8")) == [
        {"text": "hello", "meta": 1.5, "nested": {"weight": 2.5}}
    ]

    missing = pd.DataFrame({"text": ["hello"], "meta": [float("nan")]})
    report = verascan.check(["other"], missing, methods=["exact"], show_progress=False)
    null_path = tmp_path / "null.json"
    report.to_cleaned(str(null_path))
    assert json.loads(null_path.read_text(encoding="utf-8")) == [{"text": "hello", "meta": None}]


def test_hunt11_3_successful_split_still_replaces_both_files(tmp_path):
    train, evaluation = _split_paths(tmp_path)
    verascan.split(
        pd.DataFrame({"text": ["alpha", "beta"]}),
        eval_size=1,
        methods=["exact"],
        seed=0,
        output_train=str(train),
        output_eval=str(evaluation),
        show_progress=False,
    )
    assert train.read_bytes() != b"TRAIN-KEEP"
    assert evaluation.read_bytes() != b"EVAL-KEEP"
    rows = [
        json.loads(train.read_text(encoding="utf-8"))[0]["text"],
        json.loads(evaluation.read_text(encoding="utf-8"))[0]["text"],
    ]
    assert sorted(rows) == ["alpha", "beta"]


def test_hunt11_2_cli_deep_cell_exits_2_and_keeps_files(tmp_path, monkeypatch):
    source = tmp_path / "input.jsonl"
    source.write_text('{"text":"alpha"}\n', encoding="utf-8")
    train, evaluation = _split_paths(tmp_path)
    frame = pd.DataFrame({"text": ["alpha", "beta"], "box": [_nested(1200), 1]})
    original = load_eval_payload

    def load_frame(source, **kwargs):
        return original(frame, column=kwargs.get("column", "text"))

    monkeypatch.setattr("verascan.loaders.load_eval_payload", load_frame)
    result = _run(
        "split",
        "--input",
        source,
        "--eval-size",
        "1",
        "--methods",
        "exact",
        "--seed",
        "0",
        "--output-train",
        train,
        "--output-eval",
        evaluation,
    )
    _user_error(result, "Dataset value is nested too deeply")
    assert "maximum recursion depth exceeded" not in result.stderr
    _assert_unchanged(train, evaluation)


def test_hunt11_3_cli_decimal_exits_2_and_keeps_files(tmp_path, monkeypatch):
    source = tmp_path / "input.jsonl"
    source.write_text('{"text":"row-a"}\n', encoding="utf-8")
    train, evaluation = _split_paths(tmp_path)
    frame = _decimal_frame(Decimal("NaN"))
    original = load_eval_payload

    def load_frame(source, **kwargs):
        return original(frame, column=kwargs.get("column", "text"))

    monkeypatch.setattr("verascan.loaders.load_eval_payload", load_frame)
    result = _run(
        "split",
        "--input",
        source,
        "--eval-size",
        "1",
        "--methods",
        "exact",
        "--seed",
        "0",
        "--output-train",
        train,
        "--output-eval",
        evaluation,
    )
    _user_error(result, "NaN is not a finite JSON number")
    assert "OverflowError" not in result.output
    assert "Invalid Nan" not in result.stderr
    _assert_unchanged(train, evaluation)
