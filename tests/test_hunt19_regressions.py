"""Regression coverage for the ten VeraScan 0.7.10 hunt19 findings."""

from __future__ import annotations

import json
import sys
from decimal import Decimal
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest
from pypdf import PdfReader
from typer.testing import CliRunner

from tests.test_hunt18_regressions import _check_cli_options, _run_dashboard
from tests.test_review4_regressions import _IndexFlatIP
from verascan import ContaminationReport, MatchRecord, audit, check, split
from verascan.cli import app
from verascan.dashboard import load_report, report_metrics
from verascan.dashboard_style import match_table_html
from verascan.engines.ngram import find_ngram_matches
from verascan.report import format_contamination_rate


@pytest.mark.parametrize("suffix", ["json", "jsonl"])
@pytest.mark.parametrize("temporal", [np.datetime64, np.timedelta64])
@pytest.mark.parametrize("days", [-106751991167, 106751991167])
def test_h19_01_exact_numpy_milliseconds_at_signed_boundary(tmp_path, suffix, temporal, days):
    path = tmp_path / f"cleaned.{suffix}"

    def export(value):
        report = check([], [{"text": "alpha", "value": value}], methods=["exact"], show_progress=False)
        report.to_cleaned(path)

    export(temporal(days, "D"))
    payload = json.loads(path.read_text(encoding="utf-8"))
    row = payload[0] if suffix == "json" else payload
    assert row["value"] == days * 86_400_000

    original = path.read_bytes()
    for invalid in (temporal(days + (1 if days > 0 else -1), "D"), temporal(1, "us")):
        with pytest.raises(ValueError, match="not an exact millisecond"):
            export(invalid)
        assert path.read_bytes() == original


def test_h19_02_wide_fuzzy_cutoff_roundtrip_preserves_membership(tmp_path):
    cutoff = np.longdouble("0.3")
    if not cutoff > float(cutoff):
        pytest.skip("NumPy longdouble has no extra precision on this platform")
    train = ["abcdefghij" + "Z" * 16]
    evaluation = ["abcdefghijklmnopqrstuvwxyz"]
    options = dict(methods=["fuzzy"], num_perm=10, show_progress=False)
    boundary = check(train, evaluation, threshold=float(cutoff), **options)
    assert boundary.matches[0].raw_score == 0.3
    original = check(train, evaluation, threshold=cutoff, **options)
    assert original.total_matches == 0
    path = tmp_path / "report.json"
    original.to_json(path)
    saved = load_report(path)["threshold"]
    assert saved == original.to_dict()["threshold"]
    assert saved > boundary.matches[0].raw_score
    assert check(train, evaluation, threshold=saved, **options).total_matches == 0

    audited = audit(train, benchmarks="gsm8k", synthetic=True, threshold=cutoff,
                    methods=["fuzzy"], show_progress=False)
    audited.to_json(path)
    assert load_report(path)["threshold"] == audited.to_dict()["threshold"] == saved


def test_h19_03_positive_gate_beyond_decimal_context_display(tmp_path):
    assert format_contamination_rate(Decimal("1e-1000029")) == "1e-1000027%"
    options = _check_cli_options(tmp_path, ["alpha"])
    result = CliRunner().invoke(app, [*options, "--fail-above=1e-1000029"])
    assert result.exit_code == 1, result.output
    assert "Contamination rate 100.0% exceeds threshold 1e-1000027%" in result.stderr


def test_h19_04_scientific_options_beyond_decimal_exponent_range(tmp_path):
    runner = CliRunner()
    options = _check_cli_options(tmp_path, ["beta"], methods="fuzzy")
    tiny = "1e-2000000000000000000"
    path = tmp_path / "report.json"
    for value in ("1e-400", tiny):
        result = runner.invoke(app, [*options, f"--threshold={value}", "--output-json", str(path)])
        assert result.exit_code == 0, result.output
        assert load_report(path)["total_matches"] == 0
        result = runner.invoke(app, [*options, f"--fail-above={value}"])
        assert result.exit_code == 0, result.output
    result = runner.invoke(app, [*options, f"--threshold=-{tiny}"])
    assert result.exit_code == 2, result.output
    result = runner.invoke(app, [*options, f"--fail-above=-{tiny}"])
    assert result.exit_code == 1, result.output
    assert "exceeds threshold -1e-1999999999999999998%" in result.stderr

    options = _check_cli_options(tmp_path, ["alpha"], methods="fuzzy")
    result = runner.invoke(app, [*options, f"--fail-above={tiny}"])
    assert result.exit_code == 1, result.output
    assert "exceeds threshold 1e-1999999999999999998%" in result.stderr


@pytest.mark.parametrize("fields", [
    '"score":0.9999999999999999999',
    '"score":0.9999,"raw_score":0.9999999999999999999',
])
def test_h19_05_decimal_scores_below_one_stay_below_one(tmp_path, monkeypatch, fields):
    path = tmp_path / "report.json"
    path.write_text(
        '{"train_size":1,"eval_size":1,"matches":[{"eval_index":0,'
        '"train_index":0,"eval_text":"alpha","train_text":"beta",'
        '"method":"semantic",' + fields + '}]}', encoding="utf-8"
    )
    row = load_report(path)["matches"][0]
    score = row.get("raw_score", row["score"])
    assert score == Decimal("0.9999999999999999999") < 1
    table = match_table_html([dict(row, benchmark="custom")])
    assert str(score) in table and "1.0000" not in table
    assert "width:99%" in table and "width:100%" not in table
    dashboard = _run_dashboard(path, monkeypatch, cutoff=1.0)
    assert dashboard.caption.call_args_list[0].args[0].startswith("0 of 1 matching pairs")
    dashboard = _run_dashboard(path, monkeypatch, cutoff=0.99)
    assert dashboard.caption.call_args_list[0].args[0].startswith("1 of 1 matching pairs")
    assert any(str(score) in call.args[0] and "width:99%" in call.args[0]
               for call in dashboard.html.call_args_list)


def _virtual_report(eval_size):
    return ContaminationReport(
        train_size=1, eval_size=eval_size, methods_used=["exact"],
        matches=[MatchRecord(0, 0, "alpha", "alpha", 1.0, "exact")],
    )


def test_h19_06_subnormal_rate_preserves_fraction_precision(tmp_path):
    report = _virtual_report(3 * 10**323)
    expected = Decimal(1) / report.eval_size
    assert report.contamination_rate == expected
    label = "3.33333e-322%"
    assert report.formatted_contamination_rate == label
    assert label in report.summary()
    path = tmp_path / "report.json"
    report.to_json(path)
    payload = load_report(path)
    assert payload["contamination_rate"] == expected == report_metrics(payload)[1]
    assert format_contamination_rate(report_metrics(payload)[1]) == label
    html_path = tmp_path / "report.html"
    report.to_html(html_path)
    assert label in html_path.read_text(encoding="utf-8")


def test_h19_07_pdf_paginates_large_virtual_report_counts(tmp_path):
    report = _virtual_report(10**324)
    path = tmp_path / "report.pdf"
    report.to_pdf(path)
    text = "\n".join(page.extract_text() for page in PdfReader(path).pages)
    assert "1e-322%" in text
    assert "Evaluation examples" in text and "Match index" in text
    assert f"{report.eval_size:,}" in "".join(text.split())


@pytest.mark.parametrize("option", ["n", "max_count", "min_collisions"])
def test_h19_08_ngram_rejects_duration_counts(option):
    options = {"n": 1, option: np.timedelta64(2, "ns")}
    with pytest.raises(TypeError, match=f"{option} must be an integer"):
        find_ngram_matches(["alpha beta"], ["alpha delta"], show_progress=False, **options)


@pytest.mark.parametrize("count", [0, 1, 2])
@pytest.mark.parametrize(("method", "option", "value"), [
    ("fuzzy", "num_perm", np.timedelta64(2, "ns")),
    ("semantic", "batch_size", np.timedelta64(1, "ns")),
    ("semantic", "batch_size", True),
    ("semantic", "batch_size", np.bool_(True)),
    ("ngram", "n", np.timedelta64(1, "ns")),
    ("ngram", "max_count", np.timedelta64(2, "ns")),
])
def test_h19_08_split_rejects_non_count_options_for_all_partitions(count, method, option, value):
    key = f"ngram_{option}" if method == "ngram" else option
    with pytest.raises(TypeError, match=f"{option} must be an integer"):
        split(["alpha", "beta"], eval_size=count, methods=[method], **{key: value})


@pytest.mark.parametrize("threshold", [np.float32(0.5), np.longdouble("0.5"), np.uint64(1)])
def test_h19_09_semantic_accepts_numpy_scalar_cutoffs(tmp_path, monkeypatch, threshold):
    split(["alpha", "beta"], eval_size=0, methods=["semantic"], threshold=threshold)

    class Model:
        def __init__(self, *args, **kwargs):
            pass

        def encode(self, texts, **kwargs):
            return [[1.0, 0.0] for _ in texts]

    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=Model))
    monkeypatch.setitem(sys.modules, "faiss", SimpleNamespace(IndexFlatIP=_IndexFlatIP))
    monkeypatch.setattr("verascan.engines.semantic._PROBED", False)
    monkeypatch.setattr("verascan.engines.semantic._SEMANTIC_ERROR", None)
    report = check(["alpha"], ["alpha"], methods=["semantic"], threshold=threshold, show_progress=False)
    assert report.total_matches == 1 and report.matches[0].raw_score == 1.0
    path = tmp_path / "semantic.json"
    report.to_json(path)
    assert load_report(path)["threshold"] == float(threshold)


@pytest.mark.parametrize("threshold", [Fraction(1, 2), Fraction(3, 10), Fraction(1, 3)])
def test_h19_10_fractional_cutoff_exports_numeric_json_with_same_membership(tmp_path, threshold):
    train = ["abcdefghij" + "Z" * 16, "abcdefghijklmnopqrstuvwxyz"]
    evaluation = ["abcdefghijklmnopqrstuvwxyz"]
    options = dict(methods=["fuzzy"], num_perm=10, show_progress=False)
    report = check(train, evaluation, threshold=threshold, **options)
    assert report.total_matches == 1
    path = tmp_path / "report.json"
    report.to_json(path)
    saved = load_report(path)["threshold"]
    assert isinstance(saved, float) and saved == report.to_dict()["threshold"]
    if threshold == Fraction(1, 2):
        assert saved == 0.5
    assert check(train, evaluation, threshold=saved, **options).matches == report.matches
