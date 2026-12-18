"""Regression coverage for the ten VeraScan 0.7.11 hunt20 findings."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from decimal import MAX_EMAX, ROUND_UP, Decimal, FloatOperation, Inexact, localcontext
from math import sqrt
from types import SimpleNamespace

import numpy as np
import pytest
from pypdf import PdfReader
from typer.testing import CliRunner

from tests.test_hunt18_regressions import _check_cli_options, _run_dashboard
from tests.test_review4_regressions import _IndexFlatIP
from verascan import ContaminationReport, MatchRecord, check, gpu_audit
from verascan.cli import app
from verascan.dashboard import load_report, report_metrics
from verascan.report import format_contamination_rate


@pytest.mark.parametrize(("cutoff", "count"), [(Decimal("0.3"), 0), (0.3, 1)])
def test_h20_01_decimal_cutoff_roundtrip_preserves_membership(tmp_path, cutoff, count):
    train = ["abcdefghij" + "Z" * 16]
    evaluation = ["abcdefghijklmnopqrstuvwxyz"]
    options = dict(methods=["fuzzy"], num_perm=10, show_progress=False)
    report = check(train, evaluation, threshold=cutoff, **options)
    assert report.total_matches == count
    path = tmp_path / "report.json"
    report.to_json(path)
    saved = load_report(path)["threshold"]
    assert type(saved) is type(cutoff)
    assert saved == cutoff
    assert json.loads(path.read_text(encoding="utf-8"), parse_float=Decimal)["threshold"] == Decimal("0.3")
    assert check(train, evaluation, threshold=saved, **options).matches == report.matches


@pytest.mark.parametrize("train", [[], ["alpha"]])
@pytest.mark.parametrize("method", ["fuzzy", "gpu"])
@pytest.mark.parametrize("threshold", [np.timedelta64(1, "ns"), np.array([0.5]),
                                       np.array(0.5), Decimal("NaN"), Decimal("sNaN"), "0.5"])
def test_h20_02_engines_require_numeric_scalar_thresholds(train, method, threshold, monkeypatch):
    def unexpected_probe(device):
        pytest.fail(f"Unexpected CUDA probe for {device}")

    monkeypatch.setattr("verascan.gpu.cuda_info", unexpected_probe)
    if method == "fuzzy":
        with pytest.raises(ValueError, match="Fuzzy threshold must be between 0 and 1"):
            check(train, ["alpha"], methods=["fuzzy"], threshold=threshold, show_progress=False)
    else:
        with pytest.raises(ValueError, match="threshold must be between 0 and 1"):
            gpu_audit(train, benchmarks="gsm8k", synthetic=True, threshold=threshold, show_progress=False)


@pytest.mark.parametrize("train", [[], ["alpha"]])
def test_h20_03_gpu_requires_batch_size_before_probing(train, monkeypatch):
    def unexpected_probe(device):
        pytest.fail(f"Unexpected CUDA probe for {device}")

    monkeypatch.setattr("verascan.gpu.cuda_info", unexpected_probe)
    with pytest.raises(ValueError, match="batch_size must be a positive integer"):
        gpu_audit(train, benchmarks="gsm8k", synthetic=True, batch_size=None, show_progress=False)


@pytest.mark.parametrize("stamp", [
    datetime(1, 1, 1, tzinfo=timezone(timedelta(hours=1))),
    datetime(9999, 12, 31, 23, 59, 59, tzinfo=timezone(timedelta(hours=-1))),
])
@pytest.mark.parametrize("suffix", ["json", "jsonl"])
def test_h20_04_timezone_adjusted_year_boundary_exports_exactly(tmp_path, stamp, suffix):
    expected = (stamp - datetime(1970, 1, 1, tzinfo=timezone.utc)) // timedelta(milliseconds=1)
    path = tmp_path / f"cleaned.{suffix}"
    report = check([], [{"text": "alpha", "stamp": stamp}], methods=["exact"], show_progress=False)
    report.to_cleaned(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    row = payload[0] if suffix == "json" else payload
    assert type(row["stamp"]) is int and row["stamp"] == expected

    original = path.read_bytes()
    report = check([], [{"text": "alpha", "stamp": stamp.replace(microsecond=1)}],
                   methods=["exact"], show_progress=False)
    with pytest.raises(ValueError, match="not an exact millisecond"):
        report.to_cleaned(path)
    assert path.read_bytes() == original


@pytest.mark.parametrize(("eval_size", "label"), [(10**324, "1e-322%"), (3 * 10**323, "3.33333e-322%")],
                         ids=["exact", "recurring"])
def test_h20_05_subnormal_rates_independent_of_decimal_context(tmp_path, monkeypatch, eval_size, label):
    report = ContaminationReport(
        train_size=1, eval_size=eval_size, methods_used=["exact"],
        matches=[MatchRecord(0, 0, "alpha", "alpha", 1.0, "exact")],
    )
    expected = Decimal(1) / eval_size
    assert report.contamination_rate == expected > 0
    assert report.formatted_contamination_rate == label
    with localcontext() as context:
        context.Emin = -100
        context.prec = 5
        context.rounding = ROUND_UP
        context.traps[Inexact] = True
        context.traps[FloatOperation] = True
        path = tmp_path / "report.json"
        report.to_json(path)
        data = load_report(path)
        assert report.contamination_rate == expected
        assert report.formatted_contamination_rate == label
        assert data["contamination_rate"] == expected
        assert report_metrics(data) == (1, expected, "Low")
        assert format_contamination_rate(report_metrics(data)[1]) == label
        dashboard = _run_dashboard(path, monkeypatch)
        assert any(label in call.args[0] for call in dashboard.html.call_args_list)
        html = tmp_path / "report.html"
        report.to_html(html)
        assert label in html.read_text(encoding="utf-8")


@pytest.mark.parametrize("field", ["score", "raw_score"])
def test_h20_06_dashboard_filters_exact_displayed_cutoffs(tmp_path, monkeypatch, field):
    path = tmp_path / "report.json"
    rows = []
    for index, score in enumerate(("0.1", "0.100000000000000000001", "0.099999999999999999999")):
        common = dict(eval_index=index, train_index=0, eval_text="alpha", train_text="beta",
                      method="semantic")
        fields = f'"score":{score}' if field == "score" else f'"score":0.1,"raw_score":{score}'
        rows.append(json.dumps(common)[:-1] + "," + fields + "}")
    path.write_text('{"train_size":1,"eval_size":3,"matches":[' + ",".join(rows) + ']}',
                    encoding="utf-8")
    data = load_report(path)
    assert data["matches"][1][field] == Decimal("0.100000000000000000001")
    dashboard = _run_dashboard(path, monkeypatch, cutoff=0.1)
    assert dashboard.caption.call_args_list[0].args[0].startswith("2 of 3 matching pairs")
    assert dashboard.selectbox.call_args.args[1] == [0, 1]


def _large_index_report(index):
    return ContaminationReport(
        train_size=index + 1, eval_size=index + 1, methods_used=["exact"],
        matches=[MatchRecord(index, index, "alpha", "alpha", 1.0, "exact")],
    )


def test_h20_07_dashboard_preserves_large_row_indices(tmp_path, monkeypatch):
    index = 10**309
    path = tmp_path / "report.json"
    _large_index_report(index).to_json(path)
    assert load_report(path)["matches"][0]["eval_index"] == index
    dashboard = _run_dashboard(path, monkeypatch)
    assert dashboard.caption.call_args_list[0].args[0].startswith("1 of 1 matching pairs")
    assert any(f'data-eval="{index}" data-train="{index}"' in call.args[0]
               for call in dashboard.html.call_args_list)
    label = dashboard.selectbox.call_args.kwargs["format_func"](0)
    assert f"Eval {index} / Train {index}" in label


def test_h20_08_pdf_paginates_extended_threshold(tmp_path):
    cutoff = np.longdouble("1e-4000")
    if cutoff == 0 or float(cutoff) != 0:
        pytest.skip("NumPy longdouble has no wider exponent range on this platform")
    options = dict(methods=["fuzzy"], show_progress=False)
    original = check([], ["alpha"], threshold=cutoff, **options)
    original.to_pdf(tmp_path / "original.pdf")
    path = tmp_path / "report.json"
    original.to_json(path)
    saved = load_report(path)["threshold"]
    assert isinstance(saved, Decimal) and saved > 0
    pdf = tmp_path / "roundtrip.pdf"
    check([], ["alpha"], threshold=saved, **options).to_pdf(pdf)
    text = "\n".join(page.extract_text().split("\n", 2)[-1] for page in PdfReader(pdf).pages)
    assert "Audit configuration" in text and "Match index" in text
    assert "Threshold" in text
    assert str(saved) in "".join(text.split())


def test_h20_08_pdf_paginates_large_match_indices(tmp_path):
    index = 10**600
    path = tmp_path / "index.pdf"
    _large_index_report(index).to_pdf(path)
    text = "\n".join(page.extract_text() for page in PdfReader(path).pages)
    assert "Match index" in text and "Word-level differences" in text
    assert "Eval row" in text and "Train row" in text
    detail = "".join(text.split("Word-level differences", 1)[1].split())
    assert f"Eval{index}/Train{index}" in detail


def test_h20_09_cli_preserves_strict_semantic_cutoff(tmp_path, monkeypatch):
    class Model:
        def __init__(self, *args, **kwargs):
            pass

        def encode(self, texts, **kwargs):
            return [[1.0, 0.0] if text == "alpha" else [0.3, sqrt(1 - 0.3**2)] for text in texts]

    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=Model))
    monkeypatch.setitem(sys.modules, "faiss", SimpleNamespace(IndexFlatIP=_IndexFlatIP))
    monkeypatch.setattr("verascan.engines.semantic._PROBED", False)
    monkeypatch.setattr("verascan.engines.semantic._SEMANTIC_ERROR", None)
    literal = "0.300000011920928957"
    options = dict(methods=["semantic"], show_progress=False)
    score = check(["alpha"], ["beta"], threshold=0.0, **options).matches[0].raw_score
    assert Decimal.from_float(score) < Decimal(literal) < Decimal(str(score))
    assert check(["alpha"], ["beta"], threshold=Decimal(literal), **options).total_matches == 0
    path = tmp_path / "report.json"
    result = CliRunner().invoke(app, [*_check_cli_options(tmp_path, ["beta"], methods="semantic"),
                                     f"--threshold={literal}", "--output-json", str(path)])
    assert result.exit_code == 0, result.output
    saved = load_report(path)
    assert saved["threshold"] > score and saved["total_matches"] == 0


@pytest.mark.parametrize("command", ["check", "audit"])
@pytest.mark.parametrize("magnitude", [308, 309, MAX_EMAX])
def test_h20_10_finite_gate_values_beyond_binary64(tmp_path, command, magnitude):
    args = _check_cli_options(tmp_path, ["alpha"])
    if command == "audit":
        args = ["audit", "--train", str(tmp_path / "train.jsonl"), "--benchmarks", "gsm8k",
                "--synthetic", "--methods", "exact", "--no-progress"]
    runner = CliRunner()
    result = runner.invoke(app, [*args, f"--fail-above=1e{magnitude}"])
    assert result.exit_code == 0, result.output
    result = runner.invoke(app, [*args, f"--fail-above=-1e{magnitude}"])
    assert result.exit_code == 1, result.output
    assert f"exceeds threshold -1e+{magnitude + 2}%" in result.stderr


def test_h20_10_gate_percentage_rounds_beyond_decimal_exponent_range(tmp_path):
    args = _check_cli_options(tmp_path, ["alpha"])
    result = CliRunner().invoke(app, [*args, f"--fail-above=-9.999999999e{MAX_EMAX - 2}"])
    assert result.exit_code == 1, result.output
    assert f"exceeds threshold -1.00000e+{MAX_EMAX + 1}%" in result.stderr
