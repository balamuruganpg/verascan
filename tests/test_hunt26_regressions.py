"""Regression coverage for the six VeraScan 0.7.17 hunt26 findings."""

from __future__ import annotations

import json
import sys
from decimal import Decimal, FloatOperation, Inexact, localcontext
from fractions import Fraction

import numpy as np
import pytest
from pypdf import PdfReader

from verascan import ContaminationReport, MatchRecord, check
from verascan.dashboard import load_report


@pytest.mark.parametrize("method", ["exact", "ngram"])
@pytest.mark.parametrize(
    "cutoff",
    [Fraction(int(sys.float_info.max) - 1), Fraction(int(sys.float_info.max) + 1),
     Fraction(-1, 10**325), Fraction(1, 10), Fraction(7, 2**1100)],
    ids=["below-max", "above-max", "negative-tiny", "tenth", "dyadic"],
)
def test_h26_01_unscored_fraction_threshold_roundtrips(tmp_path, method, cutoff):
    options = dict(methods=[method], ngram_n=1, show_progress=False)
    report = check(["alpha"], ["alpha"], threshold=cutoff, **options)
    path = tmp_path / "report.json"
    with localcontext() as context:
        context.prec = 3
        context.traps[FloatOperation] = context.traps[Inexact] = True
        context.clear_flags()
        report.to_json(path)
        saved = load_report(path)["threshold"]
        assert saved == cutoff
        assert report.total_matches == 1
        assert check(["alpha"], ["alpha"], threshold=saved, **options).matches == report.matches
        assert not any(context.flags.values())


@pytest.mark.parametrize("method", ["fuzzy", "semantic"])
@pytest.mark.parametrize("cutoff", [Decimal("1.0000000000000000001"),
                                    Fraction(-1, 10**325), -0.5, 2])
@pytest.mark.parametrize("declared", [True, False])
def test_h26_02_invalid_similarity_threshold_preserves_destination(
    tmp_path, method, cutoff, declared
):
    path = tmp_path / "report.json"
    path.write_text("KEEP", encoding="utf-8")
    report = ContaminationReport(
        train_size=1, eval_size=1, threshold=cutoff,
        methods_used=[method] if declared else [],
        matches=[] if declared else [MatchRecord(0, 0, "alpha", "alpha", 1.0, method)],
    )
    with pytest.raises(ValueError, match="threshold.*between 0 and 1"):
        report.to_dict()
    with pytest.raises(ValueError, match="threshold.*between 0 and 1"):
        report.to_json(path)
    assert path.read_text(encoding="utf-8") == "KEEP"


@pytest.mark.parametrize("marker", ['', '"threshold_type":"decimal",'])
@pytest.mark.parametrize("literal", ["1.0000000000000000001", "-1e-325", "2", "0.5"])
def test_h26_03_explicit_fuzzy_threshold_requires_range(tmp_path, marker, literal):
    path = tmp_path / "report.json"
    path.write_text(
        '{"train_size":0,"eval_size":0,"matches":[],"threshold_methods":["fuzzy"],'
        + marker + f'"threshold":{literal}}}', encoding="utf-8",
    )
    if 0 <= Decimal(literal) <= 1:
        expected = Decimal(literal) if marker else float(literal)
        assert load_report(path)["threshold"] == expected
    else:
        with pytest.raises(ValueError, match="Invalid report threshold.*between 0 and 1"):
            load_report(path)


@pytest.mark.parametrize("literal", ["-0", "-0e0", "-0.00", "0", "0e2"])
def test_h26_04_typed_decimal_zero_preserves_sign_and_exponent(tmp_path, literal):
    path = tmp_path / "report.json"
    path.write_text(
        '{"train_size":-0,"eval_size":0,"matches":[],"threshold_type":"decimal",'
        f'"threshold":{literal}}}', encoding="utf-8",
    )
    saved = load_report(path)
    assert saved["threshold"].as_tuple() == Decimal(literal).as_tuple()
    assert type(saved["train_size"]) is int and saved["train_size"] == 0


def test_h26_04_untyped_integer_zero_retains_integer_representation(tmp_path):
    path = tmp_path / "report.json"
    path.write_text('{"train_size":-0,"eval_size":0,"matches":[],"threshold":-0}',
                    encoding="utf-8")
    saved = load_report(path)
    assert type(saved["threshold"]) is int and saved["threshold"] == 0


def test_h26_05_tiny_fraction_threshold_can_be_displayed(tmp_path):
    limit = getattr(sys, "get_int_max_str_digits", lambda: 0)()
    if not limit:
        pytest.skip("Python integer conversion limit is disabled")
    cutoff = Fraction(1, 10**limit)
    report = check(["alpha"], ["alpha"], methods=["fuzzy"], threshold=cutoff,
                   show_progress=False)
    with localcontext() as context:
        context.prec = 3
        context.traps[FloatOperation] = context.traps[Inexact] = True
        context.clear_flags()
        assert report.total_matches == 1 and report.flagged(min_score=cutoff) == report.matches
        report.to_json(tmp_path / "report.json")
        assert load_report(tmp_path / "report.json")["threshold"] == 5e-324
        label = f"1E-{limit}"
        assert label in report.summary()
        html = tmp_path / "report.html"
        report.to_html(html)
        assert label in html.read_text(encoding="utf-8")
        pdf = tmp_path / "report.pdf"
        report.to_pdf(pdf)
        assert label in "".join(page.extract_text() for page in PdfReader(pdf).pages)
        assert not any(context.flags.values())


@pytest.mark.parametrize("field", ["score", "raw_score"])
def test_h26_06_precise_imported_scores_filter_and_export(tmp_path, field):
    path = tmp_path / "report.json"
    rows = []
    for index, literal in enumerate(("0.205", "0.20500000000000001", "0.20499999999999999")):
        fields = f'"{field}":{literal}'
        if field == "raw_score":
            fields = '"score":0.205,' + fields
        rows.append(f'{{"eval_index":{index},"train_index":0,"eval_text":"alpha",'
                    '"train_text":"beta","method":"fuzzy",' + fields + "}")
    path.write_text('{"train_size":1,"eval_size":3,"matches":[' + ",".join(rows) + "]}",
                    encoding="utf-8")
    data = load_report(path)
    cutoff = data["matches"][1][field]
    assert isinstance(cutoff, Decimal)
    report = ContaminationReport(train_size=1, eval_size=3, methods_used=["fuzzy"], threshold=0.0,
                                 matches=[MatchRecord(**row) for row in data["matches"]])
    with localcontext() as context:
        context.prec = 3
        context.traps[FloatOperation] = context.traps[Inexact] = True
        context.clear_flags()
        assert report.flagged(min_score=cutoff) == [report.matches[1]]
        assert report.flagged(min_score=Fraction(cutoff)) == [report.matches[1]]
        for boundary in (0.205, np.float64("0.205")):
            exact = Decimal.from_float(float(boundary))
            assert [m.eval_index for m in report.flagged(min_score=boundary)] == [
                i for i, row in enumerate(data["matches"])
                if (row[field] if isinstance(row[field], Decimal)
                    else Decimal.from_float(row[field])) >= exact
            ]
        report.to_json(path)
        wire = json.loads(path.read_text(encoding="utf-8"), parse_float=Decimal)
        assert wire["matches"][1][field] == cutoff
        assert load_report(path)["matches"] == data["matches"]
        assert not any(context.flags.values())
