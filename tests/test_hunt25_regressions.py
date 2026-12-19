"""Regression coverage for the eight VeraScan 0.7.16 hunt25 findings."""

from __future__ import annotations

import json
import sys
from decimal import Decimal, FloatOperation, Inexact, localcontext
from fractions import Fraction

import numpy as np
import pytest

from tests.test_hunt18_regressions import _run_dashboard
from verascan import ContaminationReport, check, split
from verascan.dashboard import load_report
from verascan.engines.fuzzy import find_fuzzy_matches
from verascan.engines.semantic import find_semantic_matches


@pytest.fixture
def legacy_promotion():
    get_promotion = getattr(np, "_get_promotion_state", None)
    set_promotion = getattr(np, "_set_promotion_state", None)
    if set_promotion is None:
        pytest.skip("NumPy does not expose legacy scalar promotion")
    previous = get_promotion()
    try:
        set_promotion("weak")
        yield set_promotion
    finally:
        set_promotion(previous)


def test_h25_01_unsigned_fraction_threshold_is_validated_exactly(legacy_promotion):
    cutoff = Fraction(np.uint64(2**63 + 1), np.uint64(2**63))
    boundary = Fraction(np.uint64(2**63), np.uint64(2**63))
    legacy_promotion("legacy")
    with np.errstate(over="raise", invalid="raise"):
        for threshold in (cutoff, Fraction(int(cutoff.numerator), int(cutoff.denominator))):
            with pytest.raises(ValueError, match="Fuzzy threshold must be between 0 and 1"):
                check(["alpha"], ["alpha"], methods=["fuzzy"], threshold=threshold,
                      show_progress=False)
            with pytest.raises(ValueError, match="Semantic threshold must be between 0 and 1"):
                find_semantic_matches([], [], threshold=threshold, show_progress=False)
        assert check(["alpha"], ["alpha"], methods=["fuzzy"], threshold=boundary,
                     show_progress=False).total_matches == 1


@pytest.mark.parametrize("field", ["score", "raw_score"])
@pytest.mark.parametrize("trap", [True, False])
def test_h25_02_dashboard_renders_mixed_scores_under_decimal_context(
    tmp_path, monkeypatch, field, trap
):
    path = tmp_path / "report.json"
    rows = []
    for index, literal in enumerate(("0.205", "0.20500000000000001")):
        fields = f'"{field}":{literal}'
        if field == "raw_score":
            fields = '"score":0.205,' + fields
        rows.append(
            f'{{"eval_index":{index},"train_index":0,"eval_text":"alpha",'
            '"train_text":"beta","method":"fuzzy",' + fields + "}"
        )
    path.write_text('{"train_size":1,"eval_size":2,"matches":[' + ",".join(rows) + "]}",
                    encoding="utf-8")
    with localcontext() as context:
        context.prec = 3
        context.traps[FloatOperation] = trap
        context.traps[Inexact] = True
        context.clear_flags()
        loaded = load_report(path)["matches"]
        assert [type(row[field]) for row in loaded] == [float, Decimal]
        dashboard = _run_dashboard(path, monkeypatch)
        assert dashboard.caption.call_args_list[0].args[0].startswith("2 of 2 matching pairs")
        assert any("width:20%" in call.args[0] and "width:21%" in call.args[0]
                   for call in dashboard.html.call_args_list)
        assert not any(context.flags.values())


@pytest.mark.parametrize("literal", ["1e309", "-1e309", "1.0000000000000000001", "-1e-324"])
@pytest.mark.parametrize("methods", [True, False])
def test_h25_03_typed_semantic_threshold_respects_range(tmp_path, literal, methods):
    path = tmp_path / "report.json"
    matches = [] if methods else [dict(eval_index=0, train_index=0, eval_text="alpha",
                                      train_text="beta", method="semantic", score=0.5)]
    fields = {"version": "0.7.16", "train_size": 1, "eval_size": 1,
              "threshold_type": "decimal", "matches": matches}
    if methods:
        fields.update(methods_used=["semantic"], threshold_methods=["semantic"])
    path.write_text(json.dumps(fields)[:-1] + f',"threshold":{literal}}}', encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid report threshold.*between 0 and 1"):
        load_report(path)


def test_h25_03_preserves_legacy_untyped_semantic_threshold(tmp_path):
    path = tmp_path / "report.json"
    path.write_text('{"train_size":1,"eval_size":1,"methods_used":["semantic"],'
                    '"threshold":-1,"matches":[]}', encoding="utf-8")
    assert load_report(path)["threshold"] == -1


@pytest.mark.parametrize("literal", ["0.000", "1.000", "1.00000000000000001"])
def test_h25_03_explicit_typed_threshold_methods_respect_bounds(tmp_path, literal):
    path = tmp_path / "report.json"
    path.write_text(
        '{"train_size":1,"eval_size":1,"threshold_methods":["semantic"],'
        f'"threshold_type":"decimal","threshold":{literal},"matches":[]}}',
        encoding="utf-8",
    )
    expected = Decimal(literal)
    if expected > 1:
        with pytest.raises(ValueError, match="Invalid report threshold.*between 0 and 1"):
            load_report(path)
    else:
        assert load_report(path)["threshold"].as_tuple() == expected.as_tuple()


@pytest.mark.parametrize("negative", [False, True])
def test_h25_04_typed_decimal_beyond_integer_conversion_limit(tmp_path, negative):
    limit = getattr(sys, "get_int_max_str_digits", lambda: 0)()
    if not limit:
        pytest.skip("Python integer conversion limit is disabled")
    cutoff = Decimal(("-" if negative else "") + "1" + "0" * limit)
    report = check(["alpha"], ["alpha"], methods=["exact"], threshold=cutoff, show_progress=False)
    path = tmp_path / "report.json"
    report.to_json(path)
    saved = load_report(path)["threshold"]
    assert saved.as_tuple() == cutoff.as_tuple()
    # The exception for typed thresholds must be limited to that field.
    payload = path.read_text(encoding="utf-8")
    path.write_text(payload.replace('"threshold_type": "decimal",', ''), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid report threshold.*integer conversion limit"):
        load_report(path)
    path.write_text(payload.replace('"train_size": 1', '"train_size": ' + "9" * (limit + 1)),
                    encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid report train_size.*integer conversion limit"):
        load_report(path)


def test_h25_04_wide_numpy_threshold_roundtrips(tmp_path):
    if np.finfo(np.longdouble).maxexp < 15000:
        pytest.skip("NumPy longdouble lacks the required exponent range")
    cutoff = np.longdouble("1e4500")
    report = check(["alpha"], ["alpha"], methods=["exact"], threshold=cutoff, show_progress=False)
    path = tmp_path / "report.json"
    report.to_json(path)
    saved = load_report(path)["threshold"]
    assert isinstance(saved, Decimal)
    numerator, denominator = cutoff.as_integer_ratio()
    assert saved.as_integer_ratio() == (numerator, denominator)


def test_h25_05_signaling_numpy_nan_rejected_before_numeric_comparison(legacy_promotion):
    legacy_promotion("legacy")
    cutoff = np.uint32(0x7f800001).view(np.float32)
    with np.errstate(invalid="raise"):
        with pytest.raises(ValueError, match="min_score must be a real numeric scalar"):
            ContaminationReport().flagged(min_score=cutoff)
        with pytest.raises(ValueError, match="Fuzzy threshold must be between 0 and 1"):
            find_fuzzy_matches([], [], threshold=cutoff, show_progress=False)
        with pytest.raises(ValueError, match="Semantic threshold must be between 0 and 1"):
            find_semantic_matches([], [], threshold=cutoff, show_progress=False)
        with pytest.raises(ValueError, match="Fuzzy threshold must be between 0 and 1"):
            split(["alpha"], eval_size=0, methods=["fuzzy"], threshold=cutoff)


@pytest.mark.parametrize("kind", [int, Fraction])
@pytest.mark.parametrize("negative", [False, True])
def test_h25_06_large_finite_exact_threshold_roundtrips(tmp_path, kind, negative):
    cutoff = kind((-1 if negative else 1) * 10**309)
    options = dict(methods=["exact"], show_progress=False)
    with localcontext() as context:
        context.prec = 3
        context.traps[FloatOperation] = True
        context.traps[Inexact] = True
        context.clear_flags()
        report = check(["alpha"], ["alpha"], threshold=cutoff, **options)
        assert report.total_matches == 1
        path = tmp_path / "report.json"
        report.to_json(path)
        saved = load_report(path)["threshold"]
        assert saved == cutoff
        assert check(["alpha"], ["alpha"], threshold=saved, **options).matches == report.matches
        assert not any(context.flags.values())


@pytest.mark.parametrize("cutoff", [10**4500, Fraction(10**4500), Fraction(2 * 10**309 + 1, 2)],
                         ids=["large-int", "large-fraction", "half"])
def test_h25_06_large_exact_thresholds_preserve_value(tmp_path, cutoff):
    path = tmp_path / "report.json"
    report = check(["alpha"], ["alpha"], methods=["exact"], threshold=cutoff, show_progress=False)
    report.to_json(path)
    assert load_report(path)["threshold"] == cutoff


@pytest.mark.parametrize("methods", [["exact"], ["ngram"]])
@pytest.mark.parametrize("cutoff", [True, np.bool_(True), "0.5", None, np.array(0.5),
                                    0.5j, np.timedelta64(1, "ns"), float("nan"),
                                    float("inf"), Decimal("sNaN")])
def test_h25_07_unscored_checks_require_finite_numeric_thresholds(methods, cutoff):
    with pytest.raises(ValueError, match="threshold must be a finite real numeric scalar"):
        check(["alpha"], ["alpha"], methods=methods, threshold=cutoff, show_progress=False)


def test_h25_07_invalid_exact_threshold_rejected_by_split_and_report_export(tmp_path):
    for count in (0, 1, 2):
        with pytest.raises(ValueError, match="threshold must be a finite real numeric scalar"):
            split(["alpha", "beta"], eval_size=count, methods=["exact"], threshold=True)
    target = tmp_path / "report.json"
    target.write_text("KEEP", encoding="utf-8")
    with pytest.raises(ValueError, match="threshold must be a finite real numeric scalar"):
        ContaminationReport(methods_used=["exact"], threshold="0.5").to_json(target)
    assert target.read_text(encoding="utf-8") == "KEEP"


@pytest.mark.parametrize("literal", ["0.0000", "-0.00", "-0E+12", "0E+12", "-0", "0"])
def test_h25_08_typed_decimal_zero_preserves_quantum(tmp_path, literal):
    cutoff = Decimal(literal)
    options = dict(methods=["fuzzy"], show_progress=False)
    report = check(["alpha"], ["alpha"], threshold=cutoff, **options)
    path = tmp_path / "report.json"
    with localcontext() as context:
        context.prec = 3
        context.traps[FloatOperation] = True
        context.traps[Inexact] = True
        context.clear_flags()
        report.to_json(path)
        saved = load_report(path)["threshold"]
        assert saved.as_tuple() == cutoff.as_tuple()
        assert check(["alpha"], ["alpha"], threshold=saved, **options).matches == report.matches
        assert not any(context.flags.values())
