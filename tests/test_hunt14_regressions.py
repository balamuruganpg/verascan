"""Regression coverage for lossless VeraScan 0.7.6 dataset exports and returns."""

import csv
import json
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

import verascan
from verascan.cli import app
from verascan.engines.semantic import find_semantic_matches
from verascan.loaders import load_eval_payload, load_texts, write_dataset

from .test_review5_regressions import _host, semantic_stub  # noqa: F401

_EXACT = {"methods": ["exact"], "show_progress": False}
_BIG = 2**53 + 1


def _check(frame, column="text", train="other"):
    return verascan.check([train], frame, column=column, **_EXACT)


def _split(data, **kwargs):
    return verascan.split(data, eval_size=1, seed=0, **_EXACT, **kwargs)


def _cell(value):
    return pd.DataFrame({"text": ["alpha"], "meta": [value]}, dtype=object)


def _read_json(path):
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in text.splitlines()]
    return json.loads(text)


def _read_csv(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.reader(source))


@pytest.mark.parametrize(
    ("columns", "column", "headers", "json_keys"),
    [
        (
            pd.Index([2**53, _BIG, 1.5], dtype=object),
            _BIG,
            [str(2**53), str(_BIG), "1.5"],
            [str(2**53), str(_BIG), "1.5"],
        ),
        (pd.Index([0, 1.5], dtype=object), 0, ["0", "1.5"], ["0", "1.5"]),
        (pd.Index([1.5, np.nan]), 1.5, ["1.5", ""], ["1.5", "nan"]),
    ],
)
def test_h14_01_preserve_numeric_columns(tmp_path, columns, column, headers, json_keys):
    cells = ["left", "middle", "right"][: len(columns)]
    values = [cells, [f"second {value}" for value in cells]]
    frame = pd.DataFrame(values, columns=columns)
    report = _check(frame, column=column)
    assert report.eval_texts == frame[column].tolist()
    pd.testing.assert_frame_equal(report.cleaned_eval(), frame)

    for suffix in ("csv", "json", "jsonl"):
        path = tmp_path / f"cleaned.{suffix}"
        report.to_cleaned(path)
        if suffix == "csv":
            assert _read_csv(path) == [headers, *values]
        else:
            assert _read_json(path) == [dict(zip(json_keys, row)) for row in values]
        assert load_texts(path, column=str(column)) == report.eval_texts

    train_path = tmp_path / "train.csv"
    eval_path = tmp_path / "eval.json"
    train, evaluation = _split(frame, column=column, output_train=train_path, output_eval=eval_path)
    pd.testing.assert_frame_equal(train, frame.iloc[[1]].reset_index(drop=True))
    pd.testing.assert_frame_equal(evaluation, frame.iloc[[0]])
    assert _read_csv(train_path) == [headers, values[1]]
    assert _read_json(eval_path) == [dict(zip(json_keys, cells))]


@pytest.mark.parametrize("suffix", ["json", "jsonl"])
@pytest.mark.parametrize("invalid", ["columns", "nested keys", "nested value"])
def test_h14_02_reject_unicode_that_cannot_be_reloaded(tmp_path, suffix, invalid):
    emoji = "😀"
    pair = "\ud83d\ude00"
    if invalid == "columns":
        frame = pd.DataFrame([["alpha", "metadata"]], columns=[emoji, pair])
        report = _check(frame, column=emoji)
    else:
        meta = {emoji: "first", pair: "second"} if invalid == "nested keys" else {"value": "\ud800"}
        report = _check(_cell(meta))
    assert report.eval_texts == ["alpha"]
    path = tmp_path / f"cleaned.{suffix}"
    path.write_bytes(b"KEEP")
    with pytest.raises(ValueError, match="Invalid Unicode"):
        report.to_cleaned(path)
    assert path.read_bytes() == b"KEEP"


def test_h14_02_mixed_split_keeps_both_files_and_valid_unicode_round_trips(tmp_path):
    train_path = tmp_path / "train.csv"
    eval_path = tmp_path / "eval.jsonl"
    train_path.write_bytes(b"TRAIN")
    eval_path.write_bytes(b"EVAL")
    frame = pd.DataFrame({"text": ["alpha", "beta"], "meta": [{"value": "\ud800"}, "ok"]})
    with pytest.raises(ValueError, match="Invalid Unicode"):
        _split(frame, output_train=train_path, output_eval=eval_path)
    assert train_path.read_bytes() == b"TRAIN"
    assert eval_path.read_bytes() == b"EVAL"

    frame.iat[0, 1] = {"😀": "café 😀"}
    _split(frame, output_train=train_path, output_eval=eval_path)
    assert load_texts(eval_path) == ["alpha"]
    assert _read_json(eval_path) == [{"text": "alpha", "meta": {"😀": "café 😀"}}]


@pytest.mark.parametrize("kind", ["precision", "range"])
def test_h14_03_wide_scalar_keeps_csv_and_rejects_inexact_json(tmp_path, kind):
    limits = np.finfo(np.longdouble)
    narrow = np.finfo(np.float64)
    if kind == "precision" and limits.nmant == narrow.nmant:
        pytest.skip("NumPy longdouble has no extra precision on this platform")
    if kind == "range" and limits.maxexp == narrow.maxexp:
        pytest.skip("NumPy longdouble has no extra range on this platform")
    value = np.longdouble("0.1") if kind == "precision" else limits.max
    frame = _cell(value)
    report = _check(frame)
    assert report.cleaned_eval().iat[0, 1] == value
    assert isinstance(report.cleaned_eval().iat[0, 1], np.longdouble)
    for suffix in ("json", "jsonl"):
        path = tmp_path / f"cleaned.{suffix}"
        path.write_bytes(b"KEEP")
        with pytest.raises(ValueError, match="is not an exact JSON number"):
            report.to_cleaned(path)
        assert path.read_bytes() == b"KEEP"

    train_path = tmp_path / "train.csv"
    eval_path = tmp_path / "eval.json"
    train_path.write_bytes(b"TRAIN")
    eval_path.write_bytes(b"EVAL")
    with pytest.raises(ValueError, match="is not an exact JSON number"):
        _split(
            pd.concat([frame, _cell(1).assign(text="beta")]),
            output_train=train_path,
            output_eval=eval_path,
        )
    assert train_path.read_bytes() == b"TRAIN"
    assert eval_path.read_bytes() == b"EVAL"
    report.to_cleaned(train_path)
    assert np.longdouble(_read_csv(train_path)[1][1]) == value


def test_h14_03_exact_wide_scalar_and_existing_float_nulls(tmp_path):
    frame = pd.DataFrame(
        {"text": ["alpha", "beta"], "meta": np.array([0.5, np.inf], dtype=np.longdouble)}
    )
    path = tmp_path / "cleaned.json"
    _check(frame).to_cleaned(path)
    assert _read_json(path) == [{"text": "alpha", "meta": 0.5}, {"text": "beta", "meta": None}]


@pytest.mark.parametrize("view", [memoryview(b"prefixok")[6:], memoryview(b"\xffo\xffk")[1::2]])
def test_h14_04_render_only_the_view_bytes(tmp_path, view):
    for suffix in ("csv", "json", "jsonl"):
        path = tmp_path / f"view.{suffix}"
        _check(_cell(view)).to_cleaned(path)
        if suffix == "csv":
            assert _read_csv(path) == [["text", "meta"], ["alpha", "b'ok'"]]
        else:
            assert _read_json(path) == [{"text": "alpha", "meta": "ok"}]
    write_dataset(_cell({"nested": [view]}), path, column="text")
    assert _read_json(path) == [{"text": "alpha", "meta": {"nested": ["ok"]}}]


@pytest.mark.parametrize("suffix", ["json", "jsonl"])
def test_h14_05_nested_numbers_use_the_same_precision(tmp_path, suffix):
    decimal = Decimal("1.0000000000000002")
    precise = 1.2345678901234567
    structured = np.array([(decimal, precise)], dtype=[("d", "O"), ("f", "f8")])
    values = {
        "index": pd.Index([decimal], dtype=object),
        "structured": structured,
        "scalar": structured[0],
        "series": pd.Series([decimal]),
        "objects": np.array([decimal], dtype=object),
    }
    path = tmp_path / f"cleaned.{suffix}"
    _check(_cell(values)).to_cleaned(path)
    assert _read_json(path)[0]["meta"] == {
        "index": [float(decimal)],
        "structured": [[float(decimal), precise]],
        "scalar": [float(decimal), precise],
        "series": [float(decimal)],
        "objects": [float(decimal)],
    }


@pytest.mark.parametrize("suffix", ["json", "jsonl"])
def test_h14_06_temporal_values_use_milliseconds_in_every_container(tmp_path, suffix):
    day = np.datetime64("2024-01-01", "D")
    duration = np.timedelta64(2000, "us")
    meta = {
        "date": [day, np.array([day]), np.array(day), pd.Series([day])],
        "duration": [duration, np.array([duration]), np.array(duration), pd.Series([duration])],
        "structured": np.array([(day, -duration)], dtype=[("d", "M8[D]"), ("t", "m8[us]")]),
        "missing": [np.datetime64("NaT"), np.array([np.timedelta64("NaT")]), pd.NaT],
        "native": [datetime(2023, 12, 31, 19, tzinfo=timezone(timedelta(hours=-5))),
                   timedelta(milliseconds=-2)],
    }
    path = tmp_path / f"cleaned.{suffix}"
    _check(_cell(meta)).to_cleaned(path)
    stamp = 1704067200000
    assert _read_json(path)[0]["meta"] == {
        "date": [stamp, [stamp], stamp, [stamp]],
        "duration": [2, [2], 2, [2]],
        "structured": [[stamp, -2]],
        "missing": [None, [None], None],
        "native": [stamp, -2],
    }


@pytest.mark.parametrize("value", [np.timedelta64(1, "us"), np.datetime64(2**62, "D")])
def test_h14_06_reject_temporal_conversion_that_would_lose_data(tmp_path, value):
    path = tmp_path / "cleaned.json"
    path.write_bytes(b"KEEP")
    with pytest.raises(ValueError, match="is not an exact millisecond value"):
        _check(_cell(value)).to_cleaned(path)
    assert path.read_bytes() == b"KEEP"


@pytest.mark.parametrize("suffix", ["json", "jsonl"])
@pytest.mark.parametrize("value", ["café", "café".encode()])
def test_h14_07_zero_dimensional_text_arrays_export_as_scalars(tmp_path, suffix, value):
    path = tmp_path / f"cleaned.{suffix}"
    _check(_cell([np.array(value), np.array([value]), value])).to_cleaned(path)
    assert _read_json(path)[0]["meta"] == ["café", ["café"], "café"]


@pytest.mark.parametrize(
    ("labels", "headers"),
    [
        (["text", pd.NA, ""], ["text", " [NAType]", ""]),
        (["text", None, np.nan], ["text", "", " [float]"]),
    ],
)
def test_h14_08_distinct_blank_headers_are_reloadable(tmp_path, labels, headers):
    frame = pd.DataFrame([["alpha", "left", "right"]], columns=pd.Index(labels, dtype=object))
    path = tmp_path / "cleaned.csv"
    _check(frame).to_cleaned(path)
    assert _read_csv(path) == [headers, ["alpha", "left", "right"]]
    assert load_texts(path) == ["alpha"]
    assert load_texts(path, column=headers[1]) == ["left"]
    assert load_texts(path, column=headers[2]) == ["right"]


def test_h14_09_unique_multiindex_text_with_repeated_metadata(tmp_path):
    label = ("data", "body")
    columns = pd.MultiIndex.from_tuples([label, ("meta", "tag"), ("meta", "tag")])
    frame = pd.DataFrame([["alpha", "left", "right"], [17, "up", "down"]], columns=columns)
    report = _check(frame, column=label)
    assert report.eval_texts == ["alpha", "17"]
    pd.testing.assert_frame_equal(report.cleaned_eval(), frame)
    path = tmp_path / "cleaned.csv"
    report.to_cleaned(path)
    assert _read_csv(path) == [
        ["data", "meta", "meta"],
        ["body", "tag", "tag"],
        ["alpha", "left", "right"],
        ["17", "up", "down"],
    ]
    train, evaluation = _split(frame, column=label)
    pd.testing.assert_frame_equal(train, frame.iloc[[1]].reset_index(drop=True))
    pd.testing.assert_frame_equal(evaluation, frame.iloc[[0]])
    for ambiguous in ("data", ("meta", "tag")):
        with pytest.raises(ValueError, match="must identify a single DataFrame column"):
            _check(frame, column=ambiguous)


def test_h14_09_partial_datetime_label_still_rejects_ambiguous_text():
    columns = pd.DatetimeIndex(["2024-01-01 00:00", "2024-01-01 06:00"])
    frame = pd.DataFrame([["alpha", "metadata"]], columns=columns)
    assert _check(frame, column=columns[0]).eval_texts == ["alpha"]
    with pytest.raises(ValueError, match="must identify a single DataFrame column"):
        _check(frame, column="2024")


@pytest.mark.parametrize("source", ["frame", "records", "jsonl"])
def test_h14_10_returned_partitions_preserve_mixed_numeric_values(tmp_path, source):
    rows = [
        {"text": "alpha", "meta": _BIG},
        {"text": "beta", "meta": 0.5},
        {"text": "gamma", "meta": None},
    ]
    if source == "frame":
        data = pd.DataFrame(rows, dtype=object)
    elif source == "records":
        data = rows
    else:
        data = tmp_path / "input.jsonl"
        data.write_text("".join(f"{json.dumps(row)}\n" for row in rows), encoding="utf-8")
    report = _check(data, train="alpha")
    path = tmp_path / "flagged.json"
    report.to_contaminated(path)
    assert _read_json(path) == [rows[0]]
    returned_train, returned_eval = _split(data)
    for frame in (report.contaminated_eval(), returned_eval):
        assert frame.iat[0, 1] == _BIG
        assert type(frame.iat[0, 1]) is int
    for frame in (report.cleaned_eval(), returned_train):
        values = dict(frame.itertuples(index=False, name=None))
        assert values == {"beta": 0.5, "gamma": None}


@pytest.mark.parametrize("outer_first", [True, False])
@pytest.mark.parametrize("alias", [True, False])
def test_h14_11_nested_file_paths_are_rejected_before_creation(tmp_path, outer_first, alias):
    outer = tmp_path / "outer.csv"
    parent = outer
    if alias:
        parent = tmp_path / "alias"
        parent.symlink_to(outer, target_is_directory=True)
    inner = parent / "subdir" / "inner.json"
    train, evaluation = (outer, inner) if outer_first else (inner, outer)
    before = set(tmp_path.iterdir())
    with pytest.raises(ValueError, match="cannot be nested output paths"):
        _split(["alpha", "beta"], output_train=train, output_eval=evaluation)
    assert set(tmp_path.iterdir()) == before
    assert not inner.exists()


def test_h14_11_cli_conflict_and_shared_directory_control(tmp_path):
    source = tmp_path / "input.jsonl"
    source.write_text('{"text":"alpha"}\n{"text":"beta"}\n', encoding="utf-8")
    outer = tmp_path / "outer.csv"
    result = CliRunner().invoke(
        app,
        [
            "split", "--input", str(source), "--methods", "exact",
            "--output-train", str(outer), "--output-eval", str(outer / "eval.json"),
        ],
    )
    assert result.exit_code == 2
    assert "cannot be nested output paths" in result.output
    assert not outer.exists()

    train = tmp_path / "shared" / "train.csv"
    evaluation = train.with_name("eval.json")
    _split(source, output_train=train, output_eval=evaluation)
    assert load_eval_payload(train).texts == ["beta"]
    assert load_eval_payload(evaluation).texts == ["alpha"]


@pytest.mark.parametrize("where", ["suffix", "interior"])
def test_sub_six_model_tokens_do_not_get_containment_cap(semantic_stub, where):
    five = "alpha beta gamma delta epsilon"
    six = f"{five} zeta"
    suffix = " trailing material" if where == "interior" else ""
    short_host, long_host = _host(five) + suffix, _host(six) + suffix
    five_token_matches = find_semantic_matches([short_host], [five], threshold=0, show_progress=False)
    assert all(match.score < 0.9999 for match in five_token_matches)
    assert find_semantic_matches([short_host], [five], show_progress=False) == []
    six_token_matches = find_semantic_matches([long_host], [six], show_progress=False)
    assert [match.score for match in six_token_matches] == [pytest.approx(0.9999)]
