"""Regression coverage for the four VeraScan 0.7.15 hunt24 findings."""

from __future__ import annotations

import json
from decimal import Decimal, FloatOperation, Inexact, InvalidOperation, localcontext

import numpy as np
import pytest

from verascan import check
from verascan.dashboard import load_report
from verascan.dashboard_style import match_table_html


@pytest.mark.parametrize("literal", ["1e308", "1e309", "-1e309", "1" + "0" * 309])
def test_h24_01_exact_report_preserves_large_decimal_threshold(tmp_path, literal):
    cutoff = Decimal(literal)
    options = dict(methods=["exact"], show_progress=False)
    report = check(["alpha"], ["alpha"], threshold=cutoff, **options)
    assert report.total_matches == 1
    path = tmp_path / "report.json"
    report.to_json(path)
    wire = json.loads(path.read_text(encoding="utf-8"), parse_float=Decimal)
    assert wire["threshold"] == cutoff
    assert wire["threshold_type"] == "decimal"
    saved = load_report(path)["threshold"]
    assert isinstance(saved, Decimal)
    assert saved.as_tuple() == cutoff.as_tuple()
    assert check(["alpha"], ["alpha"], threshold=saved, **options).matches == report.matches


@pytest.mark.parametrize("literal", ["1e309", "-1e309"])
@pytest.mark.parametrize(
    ("methods", "method"), [('"methods_used":["fuzzy"],', "exact"), ("", "fuzzy")]
)
def test_h24_01_large_decimal_threshold_still_fails_fuzzy_validation(
    tmp_path, literal, methods, method
):
    path = tmp_path / "report.json"
    path.write_text(
        '{"train_size":1,"eval_size":1,"threshold_type":"decimal",'
        f'"threshold":{literal},'
        + methods
        + '"matches":[{"eval_index":0,"train_index":0,"eval_text":"alpha",'
        f'"train_text":"alpha","method":"{method}","score":1}}]}}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Invalid report threshold.*between 0 and 1"):
        load_report(path)


@pytest.mark.parametrize(
    ("fields", "field"),
    [
        ('"threshold":1e309', "threshold"),
        ('"threshold_type":"decimal","threshold":Infinity', "threshold"),
        (
            '"threshold_type":"decimal","threshold":1e309,"contamination_rate":1e309',
            "contamination_rate",
        ),
    ],
)
def test_h24_01_overflow_exception_is_limited_to_typed_finite_thresholds(tmp_path, fields, field):
    path = tmp_path / "report.json"
    path.write_text(
        '{"train_size":0,"eval_size":0,"matches":[],' + fields + "}", encoding="utf-8"
    )
    with pytest.raises(ValueError, match=f"Invalid report {field}"):
        load_report(path)


@pytest.mark.parametrize("field", ["score", "raw_score"])
def test_h24_02_dashboard_bar_rounds_mixed_numeric_scores_in_order(tmp_path, field):
    path = tmp_path / "report.json"
    for literal, numeric_type, width in (
        ("0.20499999999999999", Decimal, 20),
        ("0.205", float, 20),
        ("0.20500000000000001", Decimal, 21),
        ("0.20500000000000002", float, 21),
    ):
        fields = f'"{field}":{literal}'
        if field == "raw_score":
            fields = '"score":0.205,' + fields
        path.write_text(
            '{"train_size":1,"eval_size":1,"matches":[{"eval_index":0,"train_index":0,'
            '"eval_text":"alpha","train_text":"beta","method":"fuzzy",' + fields + "}]}",
            encoding="utf-8",
        )
        row = dict(load_report(path)["matches"][0], benchmark="custom")
        assert isinstance(row[field], numeric_type)
        with localcontext() as context:
            context.prec = 3
            context.traps[FloatOperation] = True
            context.traps[Inexact] = True
            context.clear_flags()
            assert f"width:{width}%" in match_table_html([row])
            assert not any(context.flags.values())


@pytest.mark.parametrize("promotion", ["legacy", "weak"])
def test_h24_03_numpy_scalar_cutoff_agrees_with_rescan(promotion):
    get_promotion = getattr(np, "_get_promotion_state", None)
    set_promotion = getattr(np, "_set_promotion_state", None)
    if set_promotion is None and promotion == "legacy":
        pytest.skip("NumPy does not expose legacy scalar promotion")
    previous = get_promotion() if get_promotion is not None else None
    try:
        if set_promotion is not None:
            set_promotion(promotion)
        train = ["abcdefghij" + "Z" * 16]
        evaluation = ["abcdefghijklmnopqrstuvwxyz"]
        options = dict(methods=["fuzzy"], num_perm=10, show_progress=False)
        report = check(train, evaluation, threshold=0, **options)
        assert report.matches[0].raw_score == 0.3
        for cutoff in (np.float16("0.3"), np.float32("0.3")):
            assert float(cutoff) > report.matches[0].raw_score
            assert check(train, evaluation, threshold=cutoff, **options).total_matches == 0
            assert report.flagged(min_score=float(cutoff)) == []
            assert report.flagged(min_score=cutoff) == []
        for cutoff in (np.float64("0.3"), np.longdouble("0.3")):
            assert report.flagged(min_score=cutoff) == check(
                train, evaluation, threshold=cutoff, **options
            ).matches
    finally:
        if previous is not None and set_promotion is not None:
            set_promotion(previous)


@pytest.mark.parametrize("train", [[], ["alpha"]])
@pytest.mark.parametrize("trap", [True, False])
@pytest.mark.parametrize(
    "cutoff",
    [
        float("nan"),
        np.float32("nan"),
        np.float64("nan"),
        np.longdouble("nan"),
        Decimal("NaN"),
        Decimal("sNaN"),
    ],
)
def test_h24_04_flagged_rejects_nan_without_decimal_context_side_effects(train, trap, cutoff):
    report = check(train, ["alpha"], methods=["fuzzy"], threshold=0, show_progress=False)
    with localcontext() as context:
        context.traps[InvalidOperation] = trap
        context.clear_flags()
        with pytest.raises(ValueError, match="min_score must be a real numeric scalar"):
            report.flagged(min_score=cutoff)
        assert not any(context.flags.values())


def test_h24_04_flagged_keeps_ordered_infinite_cutoffs():
    report = check(["alpha"], ["alpha"], methods=["fuzzy"], threshold=0, show_progress=False)
    for scalar in (float, np.float32, Decimal):
        assert report.flagged(min_score=scalar("-Infinity")) == report.matches
        assert report.flagged(min_score=scalar("Infinity")) == []
