"""Regression coverage for the four VeraScan 0.7.14 hunt23 findings."""

from __future__ import annotations

from decimal import Decimal, FloatOperation, Inexact, localcontext
from fractions import Fraction

import numpy as np
import pytest

from verascan import check, split
from verascan.dashboard import load_report
from verascan.dashboard_style import match_table_html


@pytest.mark.parametrize("literal", ["-5e-324", "-1e-324", "1e-324"])
def test_h23_01_exact_report_preserves_signed_tiny_threshold(tmp_path, literal):
    cutoff = Decimal(literal)
    options = dict(methods=["exact"], show_progress=False)
    report = check(["alpha"], ["alpha"], threshold=cutoff, **options)
    assert report.total_matches == 1
    path = tmp_path / "report.json"
    report.to_json(path)
    saved = load_report(path)["threshold"]
    assert isinstance(saved, Decimal)
    assert saved.as_tuple() == cutoff.as_tuple()
    assert check(["alpha"], ["alpha"], threshold=saved, **options).matches == report.matches


@pytest.mark.parametrize(("methods", "method"), [('"methods_used":["fuzzy"],', "exact"), ("", "fuzzy")])
def test_h23_01_negative_tiny_threshold_still_fails_fuzzy_validation(tmp_path, methods, method):
    path = tmp_path / "report.json"
    path.write_text(
        '{"train_size":1,"eval_size":1,"threshold":-1e-324,' + methods
        + '"matches":[{"eval_index":0,"train_index":0,"eval_text":"alpha",'
        f'"train_text":"alpha","method":"{method}","score":1}}]}}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Invalid report threshold.*between 0 and 1"):
        load_report(path)


@pytest.mark.parametrize("count", [0, 1, 2])
@pytest.mark.parametrize(("options", "error", "message"), [
    ({"ngram_n": 1.5, "ngram_max_count": 1}, TypeError, "n must be an integer"),
    ({"ngram_n": 0}, ValueError, "n must be >= 1"),
    ({"ngram_max_count": 1.5}, TypeError, "max_count must be an integer"),
    ({"ngram_max_count": 0}, ValueError, "max_count must be >= 1"),
])
def test_h23_02_split_validates_residual_ngram_options(tmp_path, count, options, error, message):
    target = tmp_path / "eval.jsonl"
    target.write_text("KEEP", encoding="utf-8")
    with pytest.raises(error, match=message):
        split(
            ["alpha beta", "gamma delta"], eval_size=count, methods=["exact"],
            seed=1, output_eval=target, **options,
        )
    assert target.read_text(encoding="utf-8") == "KEEP"


@pytest.mark.parametrize("train", [[], ["alpha"]])
@pytest.mark.parametrize("cutoff", [
    np.array([0.5]), np.array([0.5, 0.6]), np.array(0.5),
    True, np.bool_(True), np.timedelta64(1, "ns"), "0.5", 0.5j,
])
def test_h23_03_flagged_requires_real_numeric_scalar(train, cutoff):
    report = check(train, ["alpha"], methods=["fuzzy"], threshold=0, show_progress=False)
    assert report.total_matches == len(train)
    with pytest.raises(ValueError, match="min_score must be a real numeric scalar"):
        report.flagged(min_score=cutoff)


def test_h23_03_flagged_accepts_scalar_cutoffs_outside_similarity_range():
    report = check(["alpha"], ["alpha"], methods=["fuzzy"], threshold=0, show_progress=False)
    for cutoff in (-2, np.float32(0.5), Decimal("1"), Fraction(1, 2)):
        assert report.flagged(min_score=cutoff) == report.matches
    for cutoff in (2, np.float64(1.5), Decimal("1.0000000000000000001"), Fraction(3, 2)):
        assert report.flagged(min_score=cutoff) == []


@pytest.mark.parametrize("field", ["score", "raw_score"])
@pytest.mark.parametrize("trap", [None, FloatOperation, Inexact])
def test_h23_04_precise_dashboard_score_bar_ignores_decimal_context(tmp_path, field, trap):
    path = tmp_path / "report.json"
    literal = "0.5749999999999999999"
    fields = f'"{field}":{literal}'
    if field == "raw_score":
        fields = '"score":0.575,' + fields
    path.write_text(
        '{"train_size":1,"eval_size":1,"matches":[{"eval_index":0,"train_index":0,'
        '"eval_text":"alpha","train_text":"beta","method":"fuzzy",' + fields + '}]}',
        encoding="utf-8",
    )
    row = dict(load_report(path)["matches"][0], benchmark="custom")
    assert isinstance(row[field], Decimal) and row[field] == Decimal(literal)
    expected = match_table_html([row])
    assert "width:57%" in expected and literal in expected
    with localcontext() as context:
        context.prec = 3
        if trap is not None:
            context.traps[trap] = True
        context.clear_flags()
        assert match_table_html([row]) == expected
        assert not any(context.flags.values())
