"""Regression coverage for the VeraScan 0.7.27 hunt36 formatting findings."""

from __future__ import annotations

from decimal import (
    MAX_EMAX,
    ROUND_DOWN,
    Decimal,
    FloatOperation,
    Inexact,
    Overflow,
    Rounded,
    localcontext,
)

import pytest
from typer.testing import CliRunner

from tests.test_hunt18_regressions import _check_cli_options, _run_dashboard, _write_jsonl
from verascan import ContaminationReport, MatchRecord
from verascan.cli import _format_gate_percent, app
from verascan.report import _decimal_percent, _rate_bar_width, format_contamination_rate

# Negative limits are outside [0, 1], so they miss the rate formatter. The
# expected spellings are the hunt 35 exponent width and the fixed-point ".6g"
# result. Positive controls stay on the locked rate formatter.
_NEGATIVE_GATES = [
    ("-1e-10", "-1e-08%"),
    ("-1e-9", "-1e-07%"),
    ("-1e-11", "-1e-09%"),
    ("-1.23457e-9", "-1.23457e-07%"),
    ("-9.999995e-10", "-1.00000e-07%"),
    ("-0.5", "-50%"),
    ("-0.1", "-10%"),
    ("-1", "-100%"),
    ("-1.5", "-150%"),
    ("-10", "-1000%"),
    ("-1.25", "-125%"),
]
_POSITIVE_CONTROLS = [
    ("1e-10", "1e-08%"),
    ("1e-9", "1e-07%"),
    ("1e-11", "1e-09%"),
]
# Already locked by hunts 20 and 34. The fold must not rewrite these.
_LOCKED_GATES = [
    (Decimal("-9.999995e10"), "-1.00000e+13%"),
    (Decimal("-1.234565e20"), "-1.23456e+22%"),
    (Decimal("-1e308"), "-1e+310%"),
    (Decimal(f"-9.999995e{MAX_EMAX - 1}"), f"-1.00000e+{MAX_EMAX + 2}%"),
]
_CONTEXTS = [
    {},
    {"prec": 1},
    {"rounding": ROUND_DOWN},
    {"capitals": 0},
    {"Emin": -5, "Emax": 5},
]
# Float control, then the two Decimal widths from the report.
_WIDTHS = [
    (10**10, "1e-08"),
    (10**324, "1e-322"),
    (10**25 // 1234565, "1.23457e-17"),
]


def _one_match(eval_size: int) -> ContaminationReport:
    return ContaminationReport(
        train_size=1,
        eval_size=eval_size,
        methods_used=["exact"],
        matches=[MatchRecord(0, 0, "shared", "shared", 1.0, "exact")],
    )


def _apply_context(context, extra: dict[str, object]) -> None:
    for name, value in extra.items():
        setattr(context, name, value)


@pytest.mark.parametrize("command", ["check", "audit"])
@pytest.mark.parametrize(("literal", "threshold"), _NEGATIVE_GATES)
def test_h36_01_negative_gates_use_rate_spelling(tmp_path, command, literal, threshold):
    if command == "check":
        options = _check_cli_options(tmp_path, ["alpha"])
        rate = "100.0%"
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
        rate = "0.0%"
    result = CliRunner().invoke(app, [*options, f"--fail-above={literal}"])
    assert result.exit_code == 1, result.output
    assert f"Contamination rate {rate} exceeds threshold {threshold}" in result.stderr
    assert _format_gate_percent(Decimal(literal)) == threshold


@pytest.mark.parametrize(("literal", "threshold"), _POSITIVE_CONTROLS)
def test_h36_02_positive_gate_controls_keep_padded_exponents(tmp_path, literal, threshold):
    result = CliRunner().invoke(
        app, [*_check_cli_options(tmp_path, ["alpha"]), f"--fail-above={literal}"]
    )
    assert result.exit_code == 1, result.output
    assert f"Contamination rate 100.0% exceeds threshold {threshold}" in result.stderr


def test_h36_03_gate_spelling_ignores_decimal_context():
    """Precision, rounding, capitals, and exponent limits do not change the text."""
    cases = [(Decimal(literal), threshold) for literal, threshold in _NEGATIVE_GATES]
    cases += [(Decimal(literal), threshold) for literal, threshold in _POSITIVE_CONTROLS]
    cases += _LOCKED_GATES
    for extra in _CONTEXTS:
        with localcontext() as context:
            _apply_context(context, extra)
            context.traps[Inexact] = True
            context.traps[FloatOperation] = True
            context.traps[Overflow] = True
            context.traps[Rounded] = True
            context.clear_flags()
            for limit, threshold in cases:
                assert _format_gate_percent(limit) == threshold, (extra, limit, threshold)
            assert not any(context.flags.values()), extra


@pytest.mark.parametrize(("eval_size", "width"), _WIDTHS)
def test_h36_04_html_width_uses_locked_rate_spelling(tmp_path, eval_size, width):
    report = _one_match(eval_size)
    label = f"{width}%"
    assert report.formatted_contamination_rate == label
    raw = str(_decimal_percent(report.contamination_rate)) if isinstance(
        report.contamination_rate, Decimal
    ) else None
    for extra in _CONTEXTS:
        with localcontext() as context:
            _apply_context(context, extra)
            html_path = tmp_path / f"report-{extra.get('capitals', 'default')}-{extra.get('prec', 28)}.html"
            report.to_html(html_path)
            html = html_path.read_text(encoding="utf-8")
        assert f"style='width: {width}%;'" in html, extra
        assert label in html
        assert "style='width: 1E-" not in html
        if raw is not None and raw != width:
            assert raw not in html, extra


@pytest.mark.parametrize(("eval_size", "width"), _WIDTHS[1:])
@pytest.mark.parametrize("capitals", [1, 0])
def test_h36_05_dashboard_width_uses_locked_rate_spelling(
    tmp_path, monkeypatch, eval_size, width, capitals
):
    report = _one_match(eval_size)
    path = tmp_path / "report.json"
    report.to_json(path)
    label = f"{width}%"
    with localcontext() as context:
        context.capitals = capitals
        dashboard = _run_dashboard(path, monkeypatch)
    blobs = [call.args[0] for call in dashboard.html.call_args_list if call.args]
    assert any(label in blob for blob in blobs)
    assert any(f'style="width:{width}%"' in blob for blob in blobs)
    assert all("1E-" not in blob for blob in blobs)


def test_h36_06_boundary_labels_keep_numeric_bar_widths():
    """Near-5% and near-100% labels start with '<' and are not CSS widths."""
    for rate in (Decimal("0.0499999999999999999"), Decimal("0.9999999999999999999")):
        label = format_contamination_rate(rate)
        assert label.startswith("<")
        width = _rate_bar_width(rate)
        assert width == str(_decimal_percent(rate))
        assert not width.startswith("<")
        assert float(width) <= 100
