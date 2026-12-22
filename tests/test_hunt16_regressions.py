"""Regression coverage for VeraScan 0.7.8 audit, JSON, dashboard and split fixes."""

import csv
import json
import subprocess
import sys
from decimal import Decimal, localcontext
from textwrap import dedent
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from verascan import audit, check, split
from verascan.benchmarks import load_benchmark
from verascan.cli import app
from verascan.dashboard import load_report
from verascan.loaders import load_texts

_EXACT = {"methods": ["exact"], "show_progress": False}


def test_audit_keeps_synthetic_mmlu_answers_as_integers():
    mmlu = load_benchmark("mmlu", synthetic=True)[0]
    for benchmarks in (["mmlu"], ["mmlu", "humaneval"]):
        report = audit([mmlu["text"]], benchmarks, synthetic=True, **_EXACT)
        answer = report.contaminated_eval()["answer"].tolist()[0]
        assert answer == mmlu["answer"]
        assert type(answer) is int


@pytest.mark.parametrize("answer", [2**53 + 1, 10**309], ids=["above-float-precision", "huge"])
def test_audit_preserves_large_answers_in_frames_and_exports(tmp_path, answer):
    mmlu = {"text": "alpha", "benchmark": "mmlu", "answer": answer}
    humaneval = {"text": "beta", "benchmark": "humaneval"}
    with patch("verascan.audit.load_benchmark", side_effect=[[mmlu], [humaneval]]):
        report = audit(["alpha"], ["mmlu", "humaneval"], **_EXACT)

    stored = report.contaminated_eval()["answer"].iat[0]
    assert type(stored) is int
    assert stored == answer
    assert report.cleaned_eval()["text"].tolist() == ["beta"]

    csv_path = tmp_path / "flagged.csv"
    jsonl_path = tmp_path / "flagged.jsonl"
    report.to_contaminated(csv_path)
    report.to_contaminated(jsonl_path)
    with csv_path.open(newline="", encoding="utf-8") as rows:
        assert list(csv.DictReader(rows)) == [{**mmlu, "answer": str(answer)}]
    exported = json.loads(jsonl_path.read_text(encoding="utf-8"))
    assert exported == mmlu
    assert type(exported["answer"]) is int


def test_deep_records_round_trip_through_report_and_split_apis(tmp_path):
    # Exercise the JSON decoder near its default recursion limit in a fresh process.
    program = dedent("""\
        import sys
        from pathlib import Path

        from verascan import check, split
        from verascan.loaders import load_texts

        directory = Path(sys.argv[1])
        depth = 997 if sys.version_info >= (3, 12) else 975
        row = '{"text":"alpha","nested":' + '[' * depth + '0' + ']' * depth + '}'
        opts = {"methods": ["exact"], "show_progress": False}
        for suffix in ("json", "jsonl"):
            source = directory / f"source.{suffix}"
            output = directory / f"output.{suffix}"
            content = f"[{row}]" if suffix == "json" else row + "\\n"
            source.write_text(content, encoding="utf-8")
            assert load_texts(source) == ["alpha"]
            check(["other"], source, **opts).to_cleaned(output)
            assert output.read_text(encoding="utf-8") == content
            check(["alpha"], source, **opts).to_contaminated(output)
            assert output.read_text(encoding="utf-8") == content
            split(source, eval_size=1, output_eval=output, **opts)
            assert output.read_text(encoding="utf-8") == content
            assert load_texts(output) == ["alpha"]
        """)
    result = subprocess.run(
        [sys.executable, "-c", program, str(tmp_path)], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("command", ["check", "split"])
@pytest.mark.parametrize("suffix", ["json", "jsonl"])
def test_deep_records_round_trip_through_cli(tmp_path, command, suffix):
    source = tmp_path / f"source.{suffix}"
    target = tmp_path / f"output.{suffix}"
    # Older CPython versions share the parser's recursion budget with the CLI stack.
    depth = 990 if sys.version_info >= (3, 12) else 950
    row = '{"text":"alpha","nested":' + "[" * depth + "0" + "]" * depth + "}"
    content = f"[{row}]" if suffix == "json" else row + "\n"
    source.write_text(content, encoding="utf-8")
    if command == "check":
        train = tmp_path / "train.jsonl"
        train.write_text('{"text":"other"}\n', encoding="utf-8")
        options = ["--train", str(train), "--eval", str(source), "--output-cleaned", str(target)]
    else:
        options = ["--input", str(source), "--eval-size=1", "--output-eval", str(target)]
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "verascan",
            command,
            "--methods",
            "exact",
            "--no-progress",
            *options,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert target.read_text(encoding="utf-8") == content


@pytest.mark.parametrize("suffix", ["json", "jsonl"])
@pytest.mark.parametrize("value", ["1e-400", "-1e-400"])
def test_decimal_underflow_never_replaces_report_or_split_exports(tmp_path, suffix, value):
    train = tmp_path / "train.jsonl"
    target = tmp_path / f"output.{suffix}"
    train.write_text("KEEP TRAIN", encoding="utf-8")
    target.write_text("KEEP EVAL", encoding="utf-8")
    rows = [{"text": "alpha", "meta": {"weights": [Decimal(value)]}}]

    clean = check(["other"], rows, **_EXACT)
    flagged = check(["alpha"], rows, **_EXACT)
    for export in (clean.to_cleaned, flagged.to_contaminated):
        with pytest.raises(ValueError, match="underflows the supported JSON float range"):
            export(target)
        assert target.read_text(encoding="utf-8") == "KEEP EVAL"

    with pytest.raises(ValueError, match="underflows the supported JSON float range"):
        split(rows, eval_size=1, output_train=train, output_eval=target, **_EXACT)
    assert train.read_text(encoding="utf-8") == "KEEP TRAIN"
    assert target.read_text(encoding="utf-8") == "KEEP EVAL"


def test_decimal_exports_signed_zero_and_nonzero_subnormal(tmp_path):
    target = tmp_path / "output.jsonl"
    rows = [{"text": "alpha", "zero": Decimal("-0e-400"), "tiny": Decimal("5e-324")}]
    check(["other"], rows, **_EXACT).to_cleaned(target)
    row = json.loads(target.read_text(encoding="utf-8"))
    assert repr(row["zero"]) == "-0.0"
    assert row["tiny"] == float.fromhex("0x0.0000000000001p-1022")


def _dashboard_json(fields):
    return (
        '{"train_size":1,"eval_size":1,"matches":[{"eval_index":0,"train_index":0,'
        '"eval_text":"alpha","train_text":"beta","method":"fuzzy",' + fields + "}]}"
    )


@pytest.mark.parametrize(
    ("fields", "field", "message"),
    [
        ('"score":1e-400', "score", "underflows"),
        ('"score":0.9,"raw_score":-1e-400', "raw_score", "underflows"),
        ('"score":' + "9" * 310, "score", "between -1 and 1"),
    ],
)
def test_dashboard_rejects_invalid_scores_with_report_and_field(tmp_path, fields, field, message):
    path = tmp_path / "invalid.json"
    path.write_text(_dashboard_json(fields), encoding="utf-8")
    _assert_dashboard_error(path, field, message)


def _assert_dashboard_error(path, *details):
    with pytest.raises(ValueError) as caught:
        load_report(path)
    result = CliRunner().invoke(app, ["dashboard", str(path)])
    assert result.exit_code == 2, result.output
    assert "traceback" not in result.output.lower()
    for detail in (str(path), *details):
        assert detail in str(caught.value)
        assert detail in result.output


def test_dashboard_context_for_integer_conversion_limit(tmp_path):
    limit = getattr(sys, "get_int_max_str_digits", lambda: 0)()
    if not limit:
        pytest.skip("Python integer conversion limit is disabled")
    path = tmp_path / "huge.json"
    path.write_text(_dashboard_json('"score":' + "9" * (limit + 1)), encoding="utf-8")
    _assert_dashboard_error(path, "score", "integer conversion limit")


def test_dashboard_context_for_deep_report(tmp_path):
    path = tmp_path / "deep.json"
    extra = "[" * 10_000 + "0" + "]" * 10_000
    path.write_text(
        '{"train_size":1,"eval_size":1,"matches":[],"extra":' + extra + "}", encoding="utf-8"
    )
    _assert_dashboard_error(path, "nested too deeply")


def test_dashboard_large_integer_threshold_is_a_validation_error(tmp_path):
    path = tmp_path / "threshold.json"
    content = _dashboard_json('"score":1')[:-1] + ',"threshold":' + "9" * 310 + "}"
    path.write_text(content, encoding="utf-8")
    _assert_dashboard_error(path, "threshold", "finite number")


@pytest.mark.parametrize("suffix", ["json", "jsonl"])
def test_json_lines_treats_bare_cr_as_whitespace(tmp_path, suffix):
    source = tmp_path / f"source.{suffix}"
    source.write_bytes(b'\xef\xbb\xbf{"text":\r"alpha"}\r\n{"text":"beta"}\n')
    assert load_texts(source) == ["alpha", "beta"]


@pytest.mark.parametrize("suffix", ["json", "jsonl"])
def test_json_lines_requires_lf_between_objects(tmp_path, suffix):
    source = tmp_path / f"source.{suffix}"
    source.write_bytes(b'{"text":"alpha"}\n{"text":"beta"}\r{"text":"gamma"}\n')
    with pytest.raises(ValueError, match="Invalid JSON on line 2.*Extra data"):
        load_texts(source)


def _cli_eval_count(tmp_path, size, count):
    source = tmp_path / "source.jsonl"
    target = tmp_path / "output.jsonl"
    source.write_text("".join(f'{{"text":"row {i}"}}\n' for i in range(count)), encoding="utf-8")
    result = CliRunner().invoke(
        app,
        [
            "split",
            "--input",
            str(source),
            "--methods",
            "exact",
            "--no-progress",
            f"--eval-size={size}",
            "--output-eval",
            str(target),
        ],
    )
    assert result.exit_code == 0, result.output
    return len(load_texts(target))


@pytest.mark.parametrize(
    ("count", "ratio", "expected"),
    # "0.7" is the shortest spelling of a binary64 value, so 45 rows follow
    # round(45 * Fraction(0.7)) rather than the decimal half-tie at 32.
    [(45, "0.7", 31), (2, "0.25000000000000001", 1), (2, "0.25", 0), (10, "0.25", 2)],
)
def test_split_cli_rounds_exact_decimals_to_even(tmp_path, count, ratio, expected):
    with localcontext() as context:
        context.prec = 1
        assert _cli_eval_count(tmp_path, ratio, count) == expected


def test_split_cli_caps_scientific_and_plain_counts_consistently(tmp_path):
    for count in ("1e308", "1e309", "1" + "0" * 309, "1e100000000"):
        assert _cli_eval_count(tmp_path, count, 2) == 2


def test_split_cli_keeps_zero_padded_count_distinct_from_ratio(tmp_path):
    padding = getattr(sys, "get_int_max_str_digits", lambda: 0)() or 4300
    assert _cli_eval_count(tmp_path, "0" * padding + "1", 2) == 1
    assert _cli_eval_count(tmp_path, "1.0", 2) == 2


@pytest.mark.parametrize("count", [0, 1, 2])
@pytest.mark.parametrize(
    ("method", "options", "error", "message"),
    [
        ("fuzzy", {"num_perm": 2.5}, TypeError, "num_perm must be an integer"),
        ("ngram", {"ngram_n": 1.5}, TypeError, "n must be an integer"),
        ("ngram", {"ngram_max_count": 1.5}, TypeError, "max_count must be an integer"),
        ("ngram", {"threshold": float("nan")}, ValueError, "threshold must be between 0 and 1"),
        ("semantic", {"batch_size": 0}, ValueError, "batch_size must be >= 1"),
        ("semantic", {"batch_size": 1.5}, TypeError, "batch_size must be an integer"),
    ],
)
def test_split_rejects_invalid_engine_options_before_writing(
    tmp_path, method, options, error, message, count
):
    train = tmp_path / "train.jsonl"
    target = tmp_path / "eval.jsonl"
    train.write_text("KEEP TRAIN", encoding="utf-8")
    target.write_text("KEEP EVAL", encoding="utf-8")
    with pytest.raises(error, match=message):
        split(
            ["alpha beta", "gamma delta"],
            eval_size=count,
            methods=[method],
            output_train=train,
            output_eval=target,
            **options,
        )
    assert train.read_text(encoding="utf-8") == "KEEP TRAIN"
    assert target.read_text(encoding="utf-8") == "KEEP EVAL"
