"""Regression coverage for the VeraScan 0.7.9 export and validation fixes."""

import json
from decimal import Decimal
from unittest.mock import patch

import numpy as np
import pytest
from typer.testing import CliRunner

from verascan import audit, check, split
from verascan.cli import app
from verascan.dashboard import load_report, report_metrics
from verascan.engines.ngram import find_ngram_matches
from verascan.gpu import gpu_audit
from verascan.loaders import load_texts
from verascan.report import format_contamination_rate


@pytest.mark.parametrize("suffix", ["JSON", "JSONL"])
@pytest.mark.parametrize("container", [set, frozenset])
def test_flagged_audit_recursively_exports_nested_sets(tmp_path, suffix, container):
    mmlu = {
        "text": "alpha",
        "benchmark": "mmlu",
        "meta": {"ids": container([np.uint64(2**63 + 1)])},
    }
    humaneval = {"text": "beta", "benchmark": "humaneval"}
    benchmarks = {"mmlu": [mmlu], "humaneval": [humaneval]}

    def make_report():
        with patch(
            "verascan.audit.load_benchmark", side_effect=lambda name, **kwargs: benchmarks[name]
        ):
            return audit(["alpha"], list(benchmarks), methods=["exact"], show_progress=False)

    path = tmp_path / f"flagged.{suffix}"
    report = make_report()
    assert int(next(iter(report.contaminated_eval()["meta"].iat[0]["ids"]))) == 2**63 + 1
    report.to_contaminated(path)
    original = path.read_text(encoding="utf-8")
    payload = json.loads(original)
    row = payload[0] if suffix == "JSON" else payload
    assert row["meta"]["ids"] == [2**63 + 1]

    mmlu["meta"]["weights"] = container([Decimal("1e-400")])
    with pytest.raises(ValueError, match="underflows the supported JSON float range"):
        make_report().to_contaminated(path)
    assert path.read_text(encoding="utf-8") == original


def _dashboard_json(fields, *, threshold="0.5", eval_size=1):
    return (
        f'{{"train_size":1,"eval_size":{eval_size},"methods_used":["fuzzy"],'
        f'"threshold":{threshold},"metadata":{{"value":1.25}},"matches":[{{"eval_index":0,'
        '"train_index":0,"eval_text":"alpha","train_text":"beta","method":"fuzzy",' + fields + "}]}"
    )


@pytest.mark.parametrize(
    ("fields", "threshold", "invalid_field"),
    [
        ('"score":true', "0.5", "score"),
        ('"score":0.9,"raw_score":true', "0.5", "raw_score"),
        ('"score":0.9,"raw_score":1.0000000000000000001', "0.5", "raw_score"),
        ('"score":-1.0000000000000000001', "0.5", "score"),
        ('"score":1.0000000000000000001', "0.5", "score"),
        ('"score":0.9', "2", "threshold"),
        ('"score":0.9', "1.0000000000000000001", "threshold"),
    ],
)
def test_dashboard_rejects_invalid_similarities_before_rounding(
    tmp_path, fields, threshold, invalid_field
):
    path = tmp_path / "report.JSON"
    path.write_text(_dashboard_json(fields, threshold=threshold), encoding="utf-8")
    with pytest.raises(ValueError) as error:
        load_report(path)
    assert invalid_field in str(error.value)
    assert str(path) in str(error.value)


def test_dashboard_keeps_numeric_types_at_valid_bounds(tmp_path):
    path = tmp_path / "report.json"
    path.write_text(
        _dashboard_json('"score":-1,"raw_score":1.0', threshold="-0e1000000000000000000"),
        encoding="utf-8",
    )
    data = load_report(path)
    assert repr(data["threshold"]) == "-0.0"
    assert type(data["matches"][0]["score"]) is int
    assert type(data["matches"][0]["raw_score"]) is float
    assert type(data["metadata"]["value"]) is float


def test_dashboard_uses_match_methods_for_legacy_threshold_validation(tmp_path):
    path = tmp_path / "legacy.json"
    payload = _dashboard_json('"score":-1', threshold="-1").replace('"methods_used":["fuzzy"],', "")
    path.write_text(payload, encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid report threshold"):
        load_report(path)

    path.write_text(payload.replace('"method":"fuzzy"', '"method":"semantic"'), encoding="utf-8")
    assert load_report(path)["threshold"] == -1


def test_dashboard_formats_a_positive_rate_below_float_range(tmp_path):
    path = tmp_path / "report.json"
    path.write_text(_dashboard_json('"score":1', eval_size=10**324), encoding="utf-8")
    flagged, rate, status = report_metrics(load_report(path))
    assert (flagged, rate, status) == (1, Decimal("1e-324"), "Low")
    assert format_contamination_rate(rate) == "1e-322%"
    assert format_contamination_rate(report_metrics({"matches": [], "eval_size": 0})[1]) == "0.0%"


def _jsonl(path, texts):
    path.write_text("".join(json.dumps({"text": text}) + "\n" for text in texts), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("literal", "count"),
    [
        ("1e-1999999999999999997", 0),
        ("10e-1999999999999999998", 0),
        ("0.0e1000000000000000000", 0),
        ("0e1000000000000000000", 0),
        ("1e1000000000000000000", 2),
        ("1e+" + "0" * 5000 + "1", 2),
        ("-1e-1999999999999999998", None),
    ],
)
def test_split_clips_extreme_exponents_before_counting_rows(tmp_path, literal, count):
    source = _jsonl(tmp_path / "source.JSONL", ["alpha", "beta"])
    output = tmp_path / "eval.JSONL"
    output.write_text("KEEP", encoding="utf-8")
    result = CliRunner().invoke(
        app,
        [
            "split",
            "--input",
            str(source),
            "--methods",
            "exact",
            "--no-progress",
            f"--eval-size={literal}",
            "--output-eval",
            str(output),
        ],
    )
    if count is None:
        assert result.exit_code == 2, result.output
        assert "--eval-size" in result.output
        assert output.read_text(encoding="utf-8") == "KEEP"
    else:
        assert result.exit_code == 0, result.output
        assert len(load_texts(output)) == count


@pytest.mark.parametrize("literal", ["-1e-400", "1.000000000000000000000001"])
@pytest.mark.parametrize("command", ["check", "audit", "split", "gpu"])
def test_cli_rejects_thresholds_that_round_into_range(tmp_path, literal, command):
    source = str(tmp_path / "unneeded.jsonl")
    evaluation = str(tmp_path / "unneeded-eval.jsonl")
    output = tmp_path / "output.json"
    output.write_text("KEEP", encoding="utf-8")
    options = {
        "check": ["--train", source, "--eval", evaluation, "--methods", "fuzzy"],
        "audit": ["--train", source, "--methods", "fuzzy", "--synthetic"],
        "split": ["--input", source, "--methods", "fuzzy"],
        "gpu": ["--train", source, "--synthetic"],
    }
    result = CliRunner().invoke(
        app,
        [
            command,
            *options[command],
            f"--threshold={literal}",
            "--output-eval" if command == "split" else "--output",
            str(output),
        ],
    )
    assert result.exit_code == 2, result.output
    assert "threshold must be between 0 and 1" in result.output
    assert output.read_text(encoding="utf-8") == "KEEP"


@pytest.mark.parametrize(
    ("train_text", "eval_text", "cutoff", "similarity", "matches"),
    [
        ("alpha", "beta", "0", 0.0, 1),
        ("alpha", "beta", "1e-400", 0.0, 0),
        (
            "atgwkfhhuomwvsnbmwsnyvwbfociwfoqprtyabpkj",
            "atgwkfhhuomwvsnbmwsnyvwbfowiwfoqprtyabpkj",
            "0.76562500000000000000001",
            0.765625,
            0,
        ),
    ],
)
def test_cli_threshold_preserves_strict_cutoffs(
    tmp_path, train_text, eval_text, cutoff, similarity, matches
):
    train = _jsonl(tmp_path / "train.jsonl", [train_text])
    evaluation = _jsonl(tmp_path / "eval.jsonl", [eval_text])
    output = tmp_path / "out.json"
    assert (
        check([train_text], [eval_text], methods=["fuzzy"], threshold=similarity)
        .matches[0]
        .raw_score
        == similarity
    )
    result = CliRunner().invoke(
        app,
        [
            "check",
            "--train",
            str(train),
            "--eval",
            str(evaluation),
            "--methods",
            "fuzzy",
            "--no-progress",
            f"--threshold={cutoff}",
            "--output",
            str(output),
        ],
    )
    assert result.exit_code == 0, result.output
    data = load_report(output)
    assert data["total_matches"] == matches
    if matches:
        assert data["matches"][0]["raw_score"] == similarity
    else:
        assert data["threshold"] > similarity


@pytest.mark.parametrize("options", [[], ["--threshold=0.85"]])
def test_cli_default_and_explicit_threshold_agree(tmp_path, options):
    rows = _jsonl(tmp_path / "rows.jsonl", ["alpha"])
    output = tmp_path / "out.json"
    result = CliRunner().invoke(
        app,
        [
            "check",
            "--train",
            str(rows),
            "--eval",
            str(rows),
            "--methods",
            "fuzzy",
            "--no-progress",
            "--output",
            str(output),
            *options,
        ],
    )
    assert result.exit_code == 0, result.output
    assert load_report(output)["threshold"] == 0.85


@pytest.mark.parametrize(
    ("flagged", "size", "limit", "expected_limit"),
    [
        (False, 10, "-1e-400", "-1e-398%"),
        (False, 10, "1e-400", None),
        (True, 10, "0.0999999999999999999999", "9.99999999999999999999%"),
        (True, 10, "0.1", None),
        (True, 10, "0.1000000000000000000001", None),
        (True, 3, "0.33333333333333332", "33.333333333333332%"),
    ],
)
def test_check_gate_compares_the_exact_fraction_and_limit(
    tmp_path, flagged, size, limit, expected_limit
):
    train = _jsonl(tmp_path / "train.jsonl", ["alpha"])
    evaluation = _jsonl(
        tmp_path / "eval.jsonl", ["alpha" if flagged else "beta"] + ["other"] * (size - 1)
    )
    output = tmp_path / "out.json"
    result = CliRunner().invoke(
        app,
        [
            "check",
            "--train",
            str(train),
            "--eval",
            str(evaluation),
            "--methods",
            "exact",
            "--no-progress",
            f"--fail-above={limit}",
            "--output",
            str(output),
        ],
    )
    assert result.exit_code == int(expected_limit is not None), result.output
    assert load_report(output)["total_matches"] == flagged
    if expected_limit is not None:
        failure = next(line for line in result.stderr.splitlines() if "Contamination rate " in line)
        rate, printed_limit = failure.split("Contamination rate ", 1)[1].split(
            " exceeds threshold "
        )
        assert printed_limit == expected_limit
        assert Decimal(rate[:-1]) > Decimal(printed_limit[:-1])


def test_audit_gate_rejects_clean_rate_above_negative_underflowing_limit(tmp_path):
    train = _jsonl(tmp_path / "train.jsonl", ["not a benchmark prompt"])
    result = CliRunner().invoke(
        app,
        [
            "audit",
            "--train",
            str(train),
            "--methods",
            "exact",
            "--benchmarks",
            "mmlu",
            "--synthetic",
            "--no-progress",
            "--fail-above=-1e-400",
        ],
    )
    assert result.exit_code == 1, result.output
    assert "Contamination rate 0.0% exceeds threshold -1e-398%" in result.output


@pytest.mark.parametrize("count", [0, 1, 2])
def test_split_enforces_minhash_limit_before_either_export(tmp_path, count):
    train, evaluation = [tmp_path / name for name in ("train.jsonl", "eval.jsonl")]
    for path in (train, evaluation):
        path.write_text("KEEP", encoding="utf-8")
    with pytest.raises(ValueError, match="4294967296"):
        split(
            ["alpha", "beta"],
            eval_size=count,
            methods=["fuzzy"],
            num_perm=2**32 + 1,
            output_train=train,
            output_eval=evaluation,
        )
    assert all(path.read_text(encoding="utf-8") == "KEEP" for path in (train, evaluation))


@pytest.mark.parametrize("count", [0, 1, 2])
@pytest.mark.parametrize("window", [1, 2])
def test_unsigned_ngram_window_works_in_split(tmp_path, count, window):
    rows = ["alpha beta", "alpha gamma"]
    options = {"eval_size": count, "methods": ["ngram"]}
    expected = split(rows, ngram_n=window, **options)
    output = tmp_path / "eval.jsonl"
    result = split(rows, ngram_n=np.uint64(window), output_eval=output, **options)
    assert result == expected
    assert load_texts(output) == expected[1]


@pytest.mark.parametrize("count", [float("nan"), float("inf"), 1.5, True])
def test_ngram_collision_count_requires_an_integer(count):
    options = {"n": 1, "show_progress": False}
    assert (
        len(find_ngram_matches(["alpha beta"], ["alpha gamma"], min_collisions=1, **options)) == 1
    )
    with pytest.raises(TypeError, match="min_collisions must be an integer"):
        find_ngram_matches(["alpha beta"], ["alpha gamma"], min_collisions=count, **options)


@pytest.mark.parametrize("threshold", [np.float32(0.5), np.uint64(1)])
def test_fuzzy_numpy_threshold_exports_dashboard_compatible_json(tmp_path, threshold):
    path = tmp_path / "out.json"
    report = check(
        ["alpha"], ["alpha"], methods=["fuzzy"], threshold=threshold, show_progress=False
    )
    report.to_json(path)
    exported = load_report(path)
    assert exported["threshold"] == float(threshold)
    assert exported["matches"][0]["raw_score"] == 1.0


@pytest.mark.parametrize("threshold", [True, False, np.bool_(True)])
def test_gpu_audit_rejects_boolean_threshold_before_probing_devices(monkeypatch, threshold):
    def unexpected_probe(device):
        pytest.fail(f"Unexpected CUDA probe for {device}")

    monkeypatch.setattr("verascan.gpu.cuda_info", unexpected_probe)
    with pytest.raises(ValueError, match="threshold must be between 0 and 1"):
        gpu_audit([], ["mmlu", "humaneval"], synthetic=True, threshold=threshold)


def test_gpu_audit_accepts_a_numeric_threshold_with_empty_training(tmp_path, monkeypatch):
    monkeypatch.setattr("verascan.gpu.cuda_info", lambda device: {"index": 0})
    path = tmp_path / "gpu.json"
    gpu_audit([], ["mmlu", "humaneval"], synthetic=True, threshold=1).to_json(path)
    data = load_report(path)
    assert data["threshold"] == 1
    assert data["matches"] == []
