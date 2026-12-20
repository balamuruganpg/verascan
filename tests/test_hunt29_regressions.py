"""Regression coverage for the four VeraScan 0.7.20 hunt29 findings."""

from __future__ import annotations

import math
import re
from decimal import Decimal, FloatOperation, Inexact, localcontext
from fractions import Fraction

import pytest

from tests.test_hunt18_regressions import _run_dashboard
from verascan import AuditReport, ContaminationReport, MatchRecord, check
from verascan.dashboard import load_report, report_metrics
from verascan.engines.fuzzy import _make_minhash, _shingle
from verascan.normalize import fold_parts
from verascan.report import format_contamination_rate


@pytest.mark.parametrize("method", ["exact", "ngram"])
@pytest.mark.parametrize("field", ["score", "raw_score"])
@pytest.mark.parametrize("digits", [29, 70])
def test_h29_01_recurring_cutoff_preserves_unscored_membership(tmp_path, method, field, digits):
    cutoff = Fraction(1, 3)
    scores = [
        Decimal("0." + "3" * (digits - 1) + "4"),
        float(cutoff),
        math.nextafter(float(cutoff), math.inf),
        Decimal("0." + "3" * 29),
    ]
    matches = []
    for index, value in enumerate(scores):
        row = dict(eval_index=index, train_index=0, eval_text="alpha", train_text="beta",
                   method=method, score=0.3)
        row[field] = value
        matches.append(MatchRecord(**row))
    report = ContaminationReport(train_size=1, eval_size=len(scores), methods_used=[method],
                                 threshold=cutoff, matches=matches)
    path = tmp_path / "report.json"
    with localcontext() as context:
        context.prec = 3
        context.traps[FloatOperation] = context.traps[Inexact] = True
        context.clear_flags()
        expected = [0, 2]
        assert [m.eval_index for m in report.flagged(min_score=cutoff)] == expected
        report.to_json(path)
        saved = load_report(path)
        replay = ContaminationReport(train_size=1, eval_size=len(scores), methods_used=[method],
                                     threshold=saved["threshold"],
                                     matches=[MatchRecord(**row) for row in saved["matches"]])
        assert [m.eval_index for m in replay.flagged(min_score=replay.threshold)] == expected
        assert not any(context.flags.values())


@pytest.mark.parametrize(("train", "expected_count", "expected_score"), [
    ("abcdefZZZZ", 23, 0.1438),
    ("abcdefghijkzzzzz", 89, 0.5562),
])
def test_h29_02_fuzzy_score_rounds_exact_permutation_ratio(
    tmp_path, train, expected_count, expected_score
):
    evaluation = "abcdefghijkl"
    num_perm = 160
    left, right = [_make_minhash(_shingle(fold_parts(text).deleted), num_perm).hashvalues
                   for text in (train, evaluation)]
    count = int((left == right).sum())
    assert count == expected_count
    options = dict(methods=["fuzzy"], num_perm=num_perm, show_progress=False)
    report = check([train], [evaluation], threshold=0, **options)
    match, = report.matches
    assert match.raw_score == count / num_perm
    assert match.score == float(round(Fraction(count, num_perm), 4)) == expected_score
    for cutoff in (match.raw_score, math.nextafter(match.raw_score, math.inf)):
        rescanned = check([train], [evaluation], threshold=cutoff, **options)
        assert [m.raw_score for m in report.flagged(min_score=cutoff)] == [
            m.raw_score for m in rescanned.matches
        ]
        assert all(m.score >= cutoff for m in rescanned.matches)
    path = tmp_path / "report.json"
    report.to_json(path)
    saved, = load_report(path)["matches"]
    assert saved["score"] == expected_score
    assert saved["raw_score"] == count / num_perm


@pytest.mark.parametrize(("flagged", "label"), [(23, "28.8%"), (57, "71.2%")])
def test_h29_03_metrics_rate_formats_exact_row_percentage(tmp_path, monkeypatch, flagged, label):
    report = check(["alpha"], ["alpha"] * flagged + ["beta"] * (80 - flagged),
                   methods=["exact"], show_progress=False)
    path = tmp_path / "report.json"
    with localcontext() as context:
        context.prec = 3
        context.traps[FloatOperation] = context.traps[Inexact] = True
        context.clear_flags()
        report.to_json(path)
        metrics = report_metrics(load_report(path))
        assert metrics == (flagged, flagged / 80, "High")
        assert report.formatted_contamination_rate == format_contamination_rate(metrics[1]) == label
        dashboard = _run_dashboard(path, monkeypatch)
        assert ("Contamination rate", label) in [call.args for call in dashboard.metric.call_args_list]
        assert not any(context.flags.values())


def test_h29_03_metrics_preserve_rate_near_scientific_rounding_boundary(tmp_path):
    # The exact ratio is just above a six-significant-digit half-tie, whose
    # nearest float has the same decimal spelling as the tie itself.
    size = 10**25 // 1234565
    report = ContaminationReport(train_size=1, eval_size=size, methods_used=["exact"],
                                 matches=[MatchRecord(0, 0, "alpha", "alpha", 1.0, "exact")])
    path = tmp_path / "report.json"
    with localcontext() as context:
        context.prec = 3
        context.traps[FloatOperation] = context.traps[Inexact] = True
        context.clear_flags()
        report.to_json(path)
        flagged, rate, status = report_metrics(load_report(path))
        assert (flagged, status) == (1, "Low")
        assert isinstance(rate, Decimal)
        assert format_contamination_rate(rate) == report.formatted_contamination_rate == "1.23457e-17%"
        assert not any(context.flags.values())


@pytest.mark.parametrize("declared", [[], ["gsm8k"]])
def test_h29_04_mixed_benchmark_metadata_labels_each_row(tmp_path, monkeypatch, declared):
    base = check(["alpha", "alpha", "beta"], [
        {"text": "alpha", "benchmark": "gsm8k", "synthetic": False},
        {"text": "beta", "benchmark": "gsm8k", "synthetic": True},
    ], methods=["exact"], show_progress=False)
    report = AuditReport(train_size=base.train_size, eval_size=base.eval_size,
                         methods_used=base.methods_used, eval_records=base.eval_records,
                         matches=base.matches, benchmarks=declared)
    expected = {"gsm8k": 1, "gsm8k (synthetic)": 1}
    pairs = {"gsm8k": 2, "gsm8k (synthetic)": 1}
    assert report.benchmark_counts == expected
    assert {key: len(value) for key, value in report.by_benchmark().items()} == pairs
    assert report.total_matches == 3
    assert report.contaminated_indices() == {0, 1}
    assert "Benchmarks      : gsm8k, gsm8k (synthetic)" in report.summary()
    path, html_path = tmp_path / "report.json", tmp_path / "report.html"
    report.to_json(path)
    report.to_html(html_path)
    saved = load_report(path)
    assert saved["synthetic"] is True
    assert saved["benchmarks"] == list(expected)
    assert saved["benchmark_counts"] == expected
    assert [m["benchmark"] for m in saved["matches"]] == ["gsm8k", "gsm8k", "gsm8k (synthetic)"]
    rendered = html_path.read_text(encoding="utf-8")
    for index, (label, count) in enumerate(expected.items()):
        assert f"{label}: {count}</span>" in rendered
        assert f"{label} <span class='count-chip'>{pairs[label]}</span>" in rendered
        assert len(re.findall(rf"class='match-card'[^>]*data-benchmark='{index}'", rendered)) == pairs[label]
    dashboard = _run_dashboard(path, monkeypatch)
    assert dashboard.multiselect.call_args_list[1].args == ("Benchmark", list(expected))


def test_h29_04_unflagged_benchmark_variants_keep_their_labels():
    report = AuditReport(train_size=1, eval_size=2, methods_used=["exact"],
                         benchmarks=["gsm8k", "mmlu"], eval_records=[
                             {"benchmark": "gsm8k"},
                             {"benchmark": "gsm8k", "synthetic": True},
                         ], matches=[MatchRecord(1, 0, "beta", "beta", 1.0, "exact")])
    expected = {"gsm8k": 0, "gsm8k (synthetic)": 1, "mmlu": 0}
    assert report.benchmark_counts == expected
    assert {label: len(matches) for label, matches in report.by_benchmark().items()} == expected
    assert report.to_dict()["benchmarks"] == list(expected)
    assert report.to_dict()["matches"][0]["benchmark"] == "gsm8k (synthetic)"
