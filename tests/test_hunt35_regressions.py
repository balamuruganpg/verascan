"""Regression coverage for the VeraScan 0.7.26 hunt35 rate-label finding."""

from __future__ import annotations

from decimal import (
    MAX_EMAX,
    ROUND_CEILING,
    ROUND_DOWN,
    ROUND_FLOOR,
    ROUND_HALF_DOWN,
    ROUND_HALF_EVEN,
    ROUND_HALF_UP,
    ROUND_UP,
    Decimal,
    FloatOperation,
    Inexact,
    Overflow,
    Rounded,
    localcontext,
)
from fractions import Fraction

import pytest

from verascan import ContaminationReport, MatchRecord
from verascan.cli import _format_gate_percent
from verascan.dashboard import load_report, report_metrics
from verascan.report import format_contamination_rate

# One flagged row. The dashboard metric compares these labels directly.
_DASHBOARD_CASES = [
    (1000, "Low", "0.1%"),
    (20, "High", "5.0%"),
    (10**10, "Low", "1e-08%"),
]

# Six significant digits. One-digit exponents gain a leading zero; wider
# exponents and the fixed labels already required by earlier hunts stay put.
_SCIENTIFIC_CASES = [
    (1e-10, "1e-08%"),
    (Decimal("1e-10"), "1e-08%"),
    (Fraction(1, 10**10), "1e-08%"),
    (Decimal("1e-9"), "1e-07%"),
    (Decimal("1e-11"), "1e-09%"),
    (Decimal("1e-12"), "1e-10%"),
    (Decimal("1e-324"), "1e-322%"),
    (Decimal("1e-1000029"), "1e-1000027%"),
    (Decimal("2.34569e-18"), "2.34569e-16%"),
    (Decimal("1.23457e-19"), "1.23457e-17%"),
    (Decimal("1.23457e-324"), "1.23457e-322%"),
    (Decimal("3.33333e-324"), "3.33333e-322%"),
    (Decimal("0.0499999999999999999"), "<5.0%"),
    (Decimal("0.05"), "5.0%"),
    (0.9995, "99.95%"),
    (1.0, "100.0%"),
    (0.0, "0.0%"),
    (1 / 15525, "0.006%"),
]

# Exact percent, six significant digits, half-even. Same strings hunt 34 locks.
_GATES = [
    (Decimal("-9.999995e10"), "-1.00000e+13%"),
    (Decimal("-1.234565e20"), "-1.23456e+22%"),
    (Decimal(f"-9.999999999e{MAX_EMAX - 2}"), f"-1.00000e+{MAX_EMAX + 1}%"),
    (Decimal(f"-9.999995e{MAX_EMAX - 1}"), f"-1.00000e+{MAX_EMAX + 2}%"),
]

_ROUNDINGS = [
    ROUND_HALF_EVEN,
    ROUND_HALF_UP,
    ROUND_HALF_DOWN,
    ROUND_DOWN,
    ROUND_UP,
    ROUND_FLOOR,
    ROUND_CEILING,
]
_CONTEXT_EXTRAS = [
    {},
    {"prec": 1},
    {"prec": 50},
    {"Emin": -5, "Emax": 5},
    {"Emin": -5, "Emax": 5, "clamp": 1},
    {"capitals": 0},
]


def _one_match_report(eval_size: int) -> ContaminationReport:
    return ContaminationReport(
        train_size=1,
        eval_size=eval_size,
        methods_used=["exact"],
        matches=[MatchRecord(0, 0, "shared", "shared", 1.0, "exact")],
    )


@pytest.mark.parametrize(("eval_size", "status", "label"), _DASHBOARD_CASES)
def test_h35_01_dashboard_rate_labels_without_streamlit(tmp_path, eval_size, status, label):
    report = _one_match_report(eval_size)
    assert report.contamination_status == status
    assert report.formatted_contamination_rate == label
    assert format_contamination_rate(report.contamination_rate) == label
    assert f"({label})" in report.summary()

    path = tmp_path / "report.json"
    report.to_json(path)
    flagged, rate, loaded_status = report_metrics(load_report(path))
    assert (flagged, loaded_status) == (1, status)
    assert format_contamination_rate(rate) == label


def test_h35_02_one_in_1e10_labels_match_float_exponent_width(tmp_path):
    report = _one_match_report(10**10)
    label = "1e-08%"
    assert report.contamination_rate == 1e-10
    assert isinstance(report.contamination_rate, float)
    assert (
        "Contaminated    : 1 / 10000000000 eval samples (1e-08%)" in report.summary()
    )

    html_path = tmp_path / "report.html"
    report.to_html(html_path)
    html = html_path.read_text(encoding="utf-8")
    assert "Low Risk Contamination (1e-08%)" in html
    assert "1 of 10000000000 evaluation examples flagged (1e-08%)" in html
    assert html.count(label) == 4
    assert "style='width: 1e-08%;'" in html
    assert "1e-8%" not in html


@pytest.mark.parametrize(("rate", "label"), _SCIENTIFIC_CASES)
def test_h35_03_scientific_exponent_width(rate, label):
    assert format_contamination_rate(rate) == label


def test_h35_04_ambient_decimal_context_preserves_labels():
    """Rounding, precision, exponent limits, traps, clamp, and capitals."""
    report = _one_match_report(10**10)
    for rounding in _ROUNDINGS:
        for extra in _CONTEXT_EXTRAS:
            with localcontext() as context:
                context.rounding = rounding
                for name, value in extra.items():
                    setattr(context, name, value)
                context.traps[Inexact] = True
                context.traps[FloatOperation] = True
                context.traps[Overflow] = True
                context.traps[Rounded] = True
                context.clear_flags()
                assert format_contamination_rate(report.contamination_rate) == "1e-08%", extra
                assert report.formatted_contamination_rate == "1e-08%"
                for rate, label in _SCIENTIFIC_CASES:
                    assert format_contamination_rate(rate) == label, (extra, rate, label)
                assert not any(context.flags.values())
                context.clear_flags()
                for limit, threshold in _GATES:
                    assert _format_gate_percent(limit) == threshold, (extra, limit)
                assert not any(context.flags.values())
