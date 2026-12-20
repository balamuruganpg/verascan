"""Regression coverage for the five VeraScan 0.7.19 hunt28 findings."""

from __future__ import annotations

import math
from decimal import ROUND_DOWN, Decimal, FloatOperation, Inexact, localcontext
from fractions import Fraction

import pytest
from pypdf import PdfReader

from tests.test_hunt18_regressions import _run_dashboard
from verascan import AuditReport, ContaminationReport, MatchRecord, check
from verascan.dashboard import load_report
from verascan.loaders import load_eval_payload
from verascan.report import format_match_score
from verascan.split import _split_loaded


@pytest.mark.parametrize("field", ["score", "raw_score"])
@pytest.mark.parametrize(
    ("cutoff", "below", "admitted"),
    [
        (Fraction(3, 10), "0.29999999999999999999", "0.3"),
        (Fraction(1, 3), "0." + "3" * 70, "0." + "3" * 69 + "4"),
    ],
)
def test_h28_01_fraction_cutoff_preserves_mixed_score_membership(
    tmp_path, field, cutoff, below, admitted
):
    scores = [Decimal(admitted), float(cutoff), math.nextafter(float(cutoff), math.inf),
              Decimal(below)]
    matches = []
    for i, value in enumerate(scores):
        fields = dict(eval_index=i, train_index=0, eval_text="alpha", train_text="beta",
                      method="fuzzy", score=0.3)
        fields[field] = value
        matches.append(MatchRecord(**fields))
    report = ContaminationReport(train_size=1, eval_size=len(scores), methods_used=["fuzzy"],
                                 threshold=cutoff, matches=matches)
    path = tmp_path / "report.json"
    with localcontext() as context:
        context.prec = 3
        context.traps[FloatOperation] = context.traps[Inexact] = True
        context.clear_flags()
        assert [m.eval_index for m in report.flagged(min_score=cutoff)] == [0, 2]
        report.to_json(path)
        data = load_report(path)
        if cutoff == Fraction(3, 10):
            assert data["threshold"] == cutoff
        replay = ContaminationReport(train_size=1, eval_size=len(scores), methods_used=["fuzzy"],
                                     threshold=data["threshold"],
                                     matches=[MatchRecord(**m) for m in data["matches"]])
        assert [m.eval_index for m in replay.flagged(min_score=replay.threshold)] == [0, 2]
        assert not any(context.flags.values())


@pytest.mark.parametrize("field", ["score", "raw_score"])
@pytest.mark.parametrize("literal", ["-0", "-0e0", "-0.00", "0", "0e2"])
def test_h28_02_typed_decimal_score_zero_preserves_tuple(tmp_path, field, literal):
    path = tmp_path / "report.json"
    fields = '"score":0.3,' if field == "raw_score" else ""
    fields += f'"{field}":{literal},"{field}_type":"decimal"'
    path.write_text('{"train_size":1,"eval_size":1,"matches":['
                    '{"eval_index":0,"train_index":0,"eval_text":"alpha",'
                    '"train_text":"beta","method":"fuzzy",' + fields + '}]}', encoding="utf-8")
    row = load_report(path)["matches"][0]
    value = row[field]
    assert value.as_tuple() == Decimal(literal).as_tuple()
    assert format_match_score(value) == ("-0.0000" if literal.startswith("-") else "0.0000")
    assert f"{field}_type" not in row


@pytest.mark.parametrize(("overlap", "expected"), [(1, 0.0062), (3, 0.0188)])
def test_h28_03_ngram_overlap_rounds_exact_ratio(overlap, expected):
    report = check(["alpha"], [" ".join(["alpha"] * overlap + ["beta"] * (160 - overlap))],
                   methods=["ngram"], ngram_n=1, show_progress=False)
    assert report.total_matches == 1
    assert report.matches[0].score == float(round(Fraction(overlap, 160), 4)) == expected


def test_h28_04_row_percentages_round_exact_half_even(tmp_path, monkeypatch):
    rows = [f"word{i}" for i in range(80)]
    _, _, split_summary = _split_loaded(
        load_eval_payload(rows), eval_size=23, methods=["exact"], threshold=0.85,
        column="text", seed=0, move_to="train", output_train=None, output_eval=None,
    )
    report = check(["alpha"], ["alpha"] * 23 + ["beta"] * 57,
                   methods=["exact"], show_progress=False)
    with localcontext() as context:
        context.prec = 3
        context.rounding = ROUND_DOWN
        context.traps[FloatOperation] = context.traps[Inexact] = True
        assert "Train split     : 57 samples (71.2% of input)" in split_summary.summary()
        assert "Eval split      : 23 samples (28.8% of input)" in split_summary.summary()
        assert report.formatted_contamination_rate == "28.8%"
        assert "(28.8%)" in report.summary()
        html_path = tmp_path / "report.html"
        report.to_html(html_path)
        assert "(28.8%)" in html_path.read_text(encoding="utf-8")
    pdf_path = tmp_path / "report.pdf"
    report.to_pdf(pdf_path)
    assert "28.8%" in PdfReader(pdf_path).pages[0].extract_text()
    json_path = tmp_path / "report.json"
    report.to_json(json_path)
    dashboard = _run_dashboard(json_path, monkeypatch)
    assert ("Contamination rate", "28.8%") in [call.args for call in dashboard.metric.call_args_list]


@pytest.mark.parametrize("declared", [[], ["mmlu"]])
@pytest.mark.parametrize("synthetic", [False, True])
def test_h28_05_inferred_benchmark_exports_unique_counts_and_pair_counts(
    tmp_path, declared, synthetic
):
    report = AuditReport(
        train_size=2, eval_size=1, methods_used=["exact"], benchmarks=declared,
        eval_records=[{"benchmark": "gsm8k", "synthetic": synthetic}],
        matches=[MatchRecord(0, i, "alpha", "alpha", 1.0, "exact") for i in range(2)],
    )
    label = "gsm8k (synthetic)" if synthetic else "gsm8k"
    expected = dict.fromkeys(declared, 0)
    expected[label] = 1
    path, html_path = tmp_path / "report.json", tmp_path / "report.html"
    report.to_json(path)
    report.to_html(html_path)
    saved = load_report(path)
    assert report.benchmark_counts == saved["benchmark_counts"] == expected
    assert saved["benchmarks"] == list(expected)
    assert saved["synthetic"] is synthetic
    assert [m["benchmark"] for m in saved["matches"]] == [label, label]
    assert len(report.by_benchmark()[label]) == 2
    assert set(report.by_benchmark()) == set(expected)
    assert label in report.summary()
    rendered = html_path.read_text(encoding="utf-8")
    assert f"{label}: 1</span>" in rendered
    assert f"{label} <span class='count-chip'>2</span>" in rendered
