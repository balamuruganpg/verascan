"""Regression coverage for VeraScan 0.7.7 dataset exports and split validation."""

import csv
import json
import subprocess
import sys
from textwrap import dedent

import pytest
from typer.testing import CliRunner

from verascan import check, split
from verascan.cli import app
from verascan.loaders import load_eval_payload, load_texts


def _cli_split(source, *options, eval_size="1"):
    return CliRunner().invoke(
        app,
        [
            "split",
            "--input", str(source),
            "--methods", "exact",
            "--no-progress",
            f"--eval-size={eval_size}",
            *map(str, options),
        ],
    )


@pytest.mark.parametrize("extra", [0, 1])
def test_csv_export_preserves_a_wide_header(tmp_path, extra):
    source = tmp_path / "source.csv"
    target = tmp_path / "train.csv"
    limit = csv.field_size_limit()
    label = "x" * (limit + extra)
    source.write_text(f"text,{label}\nalpha,a\nbeta,b\n", encoding="utf-8")

    assert load_texts(source) == ["alpha", "beta"]
    result = _cli_split(source, "--output-train", target)
    assert result.exit_code == 0, result.output
    payload = load_eval_payload(target)
    assert payload.columns == ["text", label]
    assert payload.records == [{"text": "alpha", label: "a"}]
    assert csv.field_size_limit() == limit


@pytest.mark.parametrize("suffix", ["json", "jsonl"])
def test_dataframes_and_cli_split_preserve_a_very_large_integer(tmp_path, suffix):
    source = tmp_path / f"source.{suffix}"
    target = tmp_path / "train.jsonl"
    large = 10**309
    rows = [{"text": "alpha", "n": large}, {"text": "beta", "n": 0}]
    content = json.dumps(rows) if suffix == "json" else "\n".join(map(json.dumps, rows))
    source.write_text(content, encoding="utf-8")

    report = check(["other"], source, methods=["exact"], show_progress=False)
    assert report.cleaned_eval()["n"].tolist() == [large, 0]
    assert report.contaminated_eval().empty
    assert list(report.contaminated_eval().columns) == ["text", "n"]
    flagged = check(["alpha"], source, methods=["exact"], show_progress=False)
    assert flagged.contaminated_eval()["n"].tolist() == [large]

    train, evaluation = split(source, eval_size=1, seed=0, methods=["exact"])
    assert evaluation["n"].tolist() == [large]
    assert train["n"].tolist() == [0]
    assert type(evaluation["n"].iat[0]) is int

    result = _cli_split(source, "--output-train", target)
    assert result.exit_code == 0, result.output
    assert json.loads(target.read_text(encoding="utf-8")) == rows[0]


def test_deep_json_split_outputs_reload(tmp_path):
    # Use a fresh interpreter to exercise the nesting boundary without pytest's frames.
    program = dedent("""\
        import sys
        from pathlib import Path

        import pandas as pd

        from verascan import split
        from verascan.loaders import load_eval_payload

        box = 0
        for _ in range(994):
            box = [box]
        frame = pd.DataFrame({"text": ["alpha", "beta"], "box": [box, 0]})

        for suffix in ("json", "jsonl"):
            target = Path(sys.argv[1]) / f"evaluation.{suffix}"
            split(frame, eval_size=1, seed=0, methods=["exact"], output_eval=target)
            payload = load_eval_payload(target)
            assert payload.texts == ["alpha"]
            nested = payload.records[0]["box"]
            for _ in range(994):
                assert isinstance(nested, list) and len(nested) == 1
                nested = nested[0]
            assert nested == 0
        """)
    result = subprocess.run(
        [sys.executable, "-c", program, str(tmp_path)], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(("suffix", "location"), [("json", "at row 1"), ("jsonl", "on line 1")])
@pytest.mark.parametrize("literal", ["1e-400", "-1E-400"])
def test_json_rejects_nonzero_numbers_that_underflow(tmp_path, suffix, location, literal):
    source = tmp_path / f"source.{suffix}"
    target = tmp_path / "evaluation.jsonl"
    record = '{"text":"alpha","n":' + literal + "}"
    source.write_text(f"[{record}]" if suffix == "json" else f"{record}\n", encoding="utf-8")
    target.write_text("KEEP", encoding="utf-8")

    result = _cli_split(source, "--output-eval", target)
    assert result.exit_code == 2, result.output
    assert f"{location} of '{source}'" in result.output
    assert f"{literal} underflows" in result.output
    assert target.read_text(encoding="utf-8") == "KEEP"


def test_json_preserves_literal_zero_and_the_smallest_nonzero_float(tmp_path):
    source = tmp_path / "source.jsonl"
    target = tmp_path / "evaluation.jsonl"
    source.write_text('{"text":"alpha","zero":-0.000E-400,"tiny":5e-324}\n', encoding="utf-8")

    result = _cli_split(source, "--output-eval", target)
    assert result.exit_code == 0, result.output
    payload = json.loads(target.read_text(encoding="utf-8"))
    assert repr(payload["zero"]) == "-0.0"
    assert payload["tiny"] == float.fromhex("0x0.0000000000001p-1022")


@pytest.mark.parametrize(("suffix", "location"), [("json", "at row 2"), ("jsonl", "on line 2")])
def test_json_integer_conversion_limit_identifies_the_record(tmp_path, suffix, location):
    limit = getattr(sys, "get_int_max_str_digits", lambda: 0)()
    if not limit:
        pytest.skip("Python integer conversion limit is disabled")
    source = tmp_path / f"source.{suffix}"
    records = ['{"text":"alpha"}', '{"text":"beta","n":' + "9" * (limit + 1) + ',"n":0}']
    content = "[" + ",\n".join(records) + "]" if suffix == "json" else "\n".join(records)
    source.write_text(content, encoding="utf-8")

    result = _cli_split(source)
    assert result.exit_code == 2, result.output
    assert f"{location} of '{source}'" in result.output
    assert "integer conversion limit" in result.output


@pytest.mark.parametrize("suffix", ["json", "jsonl"])
@pytest.mark.parametrize("invalid_space", [b"\x0b", b"\xc2\xa0"])
def test_json_lines_rejects_invalid_whitespace_on_its_own_line(tmp_path, suffix, invalid_space):
    source = tmp_path / f"source.{suffix}"
    rows = b'\xef\xbb\xbf{"text":"alpha"}\r\n \t' + invalid_space + b'\r\n{"text":"beta"}\r\n'
    source.write_bytes(rows)

    result = _cli_split(source)
    assert result.exit_code == 2, result.output
    assert f"Invalid JSON on line 2 of '{source}'" in result.output

    source.write_bytes(rows.replace(invalid_space, b""))
    assert load_texts(source) == ["alpha", "beta"]


@pytest.mark.parametrize("size", ["1.0000000000000001", "2.0000000000000001", "-1e-1000"])
def test_invalid_eval_size_cannot_round_to_a_valid_size(tmp_path, size):
    source = tmp_path / "source.jsonl"
    source.write_text('{"text":"alpha"}\n{"text":"beta"}\n', encoding="utf-8")
    target = tmp_path / "evaluation.jsonl"
    target.write_text("KEEP", encoding="utf-8")

    result = _cli_split(source, "--output-eval", target, eval_size=size)
    assert result.exit_code == 2, result.output
    assert "--eval-size requires a ratio between 0 and 1 or a nonnegative integer" in result.output
    assert target.read_text(encoding="utf-8") == "KEEP"


@pytest.mark.parametrize(("size", "count"), [("1", 1), ("1.0", 2), ("2e0", 2), ("1e-1000", 0)])
def test_valid_eval_size_literals_keep_ratio_and_count_semantics(tmp_path, size, count):
    source = tmp_path / "source.jsonl"
    source.write_text('{"text":"alpha"}\n{"text":"beta"}\n', encoding="utf-8")
    target = tmp_path / "evaluation.jsonl"

    result = _cli_split(source, "--output-eval", target, eval_size=size)
    assert result.exit_code == 0, result.output
    assert len(load_texts(target)) == count


@pytest.mark.parametrize("count", [0, 1, 2])
@pytest.mark.parametrize(
    ("method", "options", "message"),
    [
        ("fuzzy", {"threshold": float("nan")}, "Fuzzy threshold must be between 0 and 1"),
        ("fuzzy", {"num_perm": 1}, "at least two MinHash permutations"),
        ("ngram", {"ngram_n": 0}, "n must be >= 1"),
        ("ngram", {"ngram_max_count": 0}, "max_count must be >= 1"),
        ("semantic", {"threshold": float("nan")}, "Semantic threshold must be between 0 and 1"),
    ],
)
def test_split_validates_engine_options_for_any_partition_size(
    tmp_path, count, method, options, message
):
    target = tmp_path / "evaluation.jsonl"
    target.write_text("KEEP", encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        split(
            ["alpha", "beta"],
            eval_size=count,
            methods=[method],
            output_eval=target,
            **options,
        )
    assert target.read_text(encoding="utf-8") == "KEEP"
