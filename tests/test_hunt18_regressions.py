"""Regression coverage for the ten VeraScan 0.7.10 findings."""

from __future__ import annotations

import json
import runpy
import sys
from contextlib import nullcontext
from datetime import timedelta
from decimal import Decimal
from math import sqrt
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from typer.testing import CliRunner

from tests.test_review4_regressions import _IndexFlatIP
from verascan import ContaminationReport, MatchRecord, check, gpu_audit
from verascan.cli import app
from verascan.dashboard import load_report, report_metrics
from verascan.engines.ngram import find_ngram_matches
from verascan.report import contamination_status, format_contamination_rate


@pytest.mark.parametrize("suffix", ["json", "jsonl"])
@pytest.mark.parametrize("days", [106751992, -106751992])
def test_large_python_durations_use_exact_milliseconds(tmp_path, suffix, days):
    path = tmp_path / f"cleaned.{suffix}"

    def export(duration):
        report = check(
            [], [{"text": "alpha", "duration": duration}], methods=["exact"], show_progress=False
        )
        report.to_cleaned(path)

    for duration in (np.timedelta64(days, "D"), timedelta(days=days)):
        export(duration)
        payload = json.loads(path.read_text(encoding="utf-8"))
        row = payload[0] if suffix == "json" else payload
        assert row["duration"] == days * 86_400_000

    original = path.read_bytes()
    with pytest.raises(ValueError, match="not an exact millisecond"):
        export(timedelta(days=days, microseconds=616))
    assert path.read_bytes() == original


def test_wide_numpy_fuzzy_cutoff_preserves_membership_and_json_precision(tmp_path):
    train = ["atgwkfhhuomwvsnbmwsnyvwbfociwfoqprtyabpkj"]
    evaluation = ["atgwkfhhuomwvsnbmwsnyvwbfowiwfoqprtyabpkj"]
    options = dict(methods=["fuzzy"], show_progress=False)
    score = np.longdouble("0.765625")
    cutoff = np.nextafter(score, np.longdouble(1))
    if float(cutoff) != float(score):
        pytest.skip("NumPy longdouble has no extra precision on this platform")

    boundary = check(train, evaluation, threshold=score, **options)
    assert boundary.matches[0].raw_score == float(score)
    assert boundary.flagged(min_score=cutoff) == []
    report = check(train, evaluation, threshold=cutoff, **options)
    assert report.matches == []
    path = tmp_path / "fuzzy.json"
    report.to_json(path)
    exported = json.loads(path.read_text(encoding="utf-8"), parse_float=Decimal)
    assert exported["threshold"] > Decimal("0.765625")
    assert np.longdouble(str(exported["threshold"])) == cutoff
    assert load_report(path)["threshold"] == report.to_dict()["threshold"] == exported["threshold"]


def _run_dashboard(path, monkeypatch, *, cutoff=None):
    streamlit = MagicMock()
    streamlit.cache_data.side_effect = lambda **options: lambda function: function
    streamlit.columns.side_effect = lambda spec, **options: [
        nullcontext() for _ in range(spec if isinstance(spec, int) else len(spec))
    ]
    streamlit.container.side_effect = lambda **options: nullcontext()
    streamlit.multiselect.side_effect = lambda label, items, *, default, **options: default
    streamlit.slider.side_effect = lambda label, low, high, value, step, **options: (
        value if cutoff is None else cutoff
    )
    streamlit.text_input.return_value = ""
    streamlit.selectbox.side_effect = lambda label, items, **options: items[0]
    streamlit.session_state = {}
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, "streamlit", streamlit)
        patch.setitem(sys.modules, "altair", MagicMock())
        patch.setattr(sys, "argv", ["dashboard_app.py", str(path)])
        runpy.run_module("verascan.dashboard_app", run_name="__main__")
    streamlit.error.assert_not_called()
    return streamlit


def test_gpu_audit_keeps_unrounded_scores_for_filtering(tmp_path, monkeypatch):
    scores = {"below": 0.89996, "above": 0.90004}

    class Model:
        def __init__(self, *args, **kwargs):
            pass

        def encode(self, texts, **kwargs):
            values = [scores.get(text, 1.0) for text in texts]
            return [[score, sqrt(1 - score**2)] for score in values]

    monkeypatch.setitem(
        sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=Model)
    )
    monkeypatch.setitem(sys.modules, "faiss", SimpleNamespace(IndexFlatIP=_IndexFlatIP))
    monkeypatch.setattr("verascan.gpu.cuda_info", lambda device: {"index": 0})
    options = dict(benchmarks="gsm8k", synthetic=True, max_eval=1, show_progress=False)
    report = gpu_audit(list(scores), **options)
    path = tmp_path / "gpu.json"
    report.to_json(path)
    saved = {row["train_text"]: row for row in load_report(path)["matches"]}
    assert [row["score"] for row in saved.values()] == [0.9, 0.9]
    for text, raw in scores.items():
        assert saved[text]["raw_score"] == pytest.approx(raw, abs=1e-7)

    for cutoff in (0.9, 0.90001):
        rescanned = gpu_audit(list(scores), threshold=cutoff, **options)
        assert [match.train_text for match in report.flagged(min_score=cutoff)] == ["above"]
        assert rescanned.matches[0].train_text == "above"
        assert rescanned.total_matches == 1

    streamlit = _run_dashboard(path, monkeypatch, cutoff=0.9)
    assert streamlit.caption.call_args_list[0].args[0].startswith("1 of 2 matching pairs")


@pytest.mark.parametrize("boolean", [True, False, np.bool_(True), np.bool_(False)])
def test_fuzzy_rejects_boolean_thresholds(boolean):
    with pytest.raises(ValueError, match="Fuzzy threshold must be between 0 and 1"):
        check(["alpha"], ["alpha"], methods=["fuzzy"], threshold=boolean, show_progress=False)


@pytest.mark.parametrize("option", ["n", "max_count", "min_collisions"])
@pytest.mark.parametrize("boolean", [True, np.bool_(True)])
def test_ngram_rejects_boolean_integer_options(option, boolean):
    options = {"n": 1, option: boolean}
    with pytest.raises(TypeError, match=f"{option} must be an integer"):
        find_ngram_matches(["alpha beta"], ["alpha gamma"], show_progress=False, **options)


def test_dashboard_default_filters_show_legacy_negative_scores(tmp_path, monkeypatch):
    path = tmp_path / "legacy.json"
    # Legacy untyped reports may contain thresholds outside the current range.
    path.write_text(
        '{"train_size":1,"eval_size":1,"methods_used":["semantic"],"threshold":-1,'
        '"matches":[{"eval_index":0,"train_index":0,"eval_text":"alpha",'
        '"train_text":"beta","score":-0.5,"method":"semantic"}]}',
        encoding="utf-8",
    )
    streamlit = _run_dashboard(path, monkeypatch)
    assert streamlit.slider.call_args.args == ("Minimum similarity", -1.0, 1.0, -1.0, 0.01)
    assert streamlit.caption.call_args_list[0].args[0].startswith("1 of 1 matching pairs")
    assert any("-0.5000" in call.args[0] for call in streamlit.html.call_args_list)


def test_report_exports_share_the_dashboard_rate_below_float_range(tmp_path):
    report = ContaminationReport(
        train_size=1,
        eval_size=10**324,
        methods_used=["exact"],
        matches=[MatchRecord(0, 0, "alpha", "alpha", 1.0, "exact")],
    )
    json_path, html_path = tmp_path / "report.json", tmp_path / "report.html"
    report.to_json(json_path)
    report.to_html(html_path)
    payload = json.loads(json_path.read_text(encoding="utf-8"), parse_float=Decimal)
    data = load_report(json_path)
    assert data["contamination_rate"] == payload["contamination_rate"] == Decimal("1e-324")
    assert report.contamination_rate == report_metrics(data)[1]
    expected = "1e-322%"
    assert report.formatted_contamination_rate == expected
    assert f"({expected})" in report.summary()
    assert f"Low Risk Contamination ({expected})" in html_path.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("rate", "status", "label"),
    [
        ("0.0499999999999999999", "Low", "<5.0%"),
        ("0.05", "High", "5.0%"),
        ("0.9999999999999999999", "High", "<100.0%"),
        ("1", "High", "100.0%"),
    ],
)
def test_decimal_rates_respect_exact_status_and_display_boundaries(rate, status, label):
    assert contamination_status(1, Decimal(rate)) == status
    assert format_contamination_rate(Decimal(rate)) == label


def _write_jsonl(path: Path, texts: list[str]) -> str:
    path.write_text("".join(json.dumps({"text": text}) + "\n" for text in texts), encoding="utf-8")
    return str(path)


def _check_cli_options(tmp_path, texts, *, methods="exact"):
    train = _write_jsonl(tmp_path / "train.jsonl", ["alpha"])
    evaluation = _write_jsonl(tmp_path / "eval.jsonl", texts)
    return ["check", "--train", train, "--eval", evaluation, "--methods", methods, "--no-progress"]


def _gate_percentages(stderr):
    failure = next(line for line in stderr.splitlines() if "Contamination rate " in line)
    rate, threshold = failure.split("Contamination rate ", 1)[1].split(" exceeds threshold ")
    return Decimal(rate.removesuffix("%")), Decimal(threshold.removesuffix("%"))


def test_cli_gate_prints_ordered_percentages_when_float_products_collapse(tmp_path):
    options = _check_cli_options(tmp_path, ["alpha"] * 159 + ["beta"] * 41)
    runner = CliRunner()
    result = runner.invoke(app, [*options, "--fail-above=0.7949999999999999"])
    assert result.exit_code == 1, result.output
    rate, limit = _gate_percentages(result.stderr)
    assert rate == Decimal("79.5") > limit == Decimal("79.49999999999999")
    assert runner.invoke(app, [*options, "--fail-above=0.795"]).exit_code == 0


@pytest.mark.parametrize("command", ["check", "audit"])
def test_cli_gate_formats_large_finite_limits_without_overflow(tmp_path, command):
    if command == "check":
        options = _check_cli_options(tmp_path, ["alpha"])
    else:
        train = _write_jsonl(tmp_path / "train.jsonl", ["alpha"])
        options = [
            "audit",
            "--train",
            train,
            "--methods",
            "exact",
            "--benchmarks",
            "gsm8k",
            "--synthetic",
            "--no-progress",
        ]
    result = CliRunner().invoke(app, [*options, "--fail-above=-1e307"])
    assert result.exit_code == 1, result.output
    rate, limit = _gate_percentages(result.stderr)
    assert rate > limit == Decimal("-1e309")


@pytest.mark.parametrize(("option", "exit_code"), [("threshold", 0), ("fail-above", 1)])
def test_cli_accepts_scientific_zero_with_oversized_exponent(tmp_path, option, exit_code):
    options = _check_cli_options(tmp_path, ["alpha", "beta"], methods="fuzzy")
    runner = CliRunner()
    plain = runner.invoke(app, [*options, f"--{option}=0"])
    scientific = runner.invoke(app, [*options, f"--{option}=0e1000000000000000000"])
    assert scientific.exit_code == plain.exit_code == exit_code, scientific.output
    assert scientific.output == plain.output
