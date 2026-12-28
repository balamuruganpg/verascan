"""Regression coverage for the VeraScan 0.7.29 hunt38 findings (F1, F2)."""

from __future__ import annotations

import sys
from decimal import MAX_EMAX, Decimal, FloatOperation, Inexact, localcontext
from fractions import Fraction

import pytest
from typer.testing import CliRunner

from tests.test_hunt18_regressions import _check_cli_options, _run_dashboard
from verascan import ContaminationReport, MatchRecord, check
from verascan.cli import _parse_decimal_option, _parse_threshold, app
from verascan.loaders import load_eval_payload
from verascan.split import _split_loaded


# --------------------------------------------------------------------------- #
# F1: threshold labels must not follow the ambient Decimal ``capitals``.
# --------------------------------------------------------------------------- #


def test_h38_01_tiny_fraction_threshold_label_ignores_capitals(tmp_path):
    """test_h26_05 with ``capitals=0`` added to its non-default context."""
    pypdf = pytest.importorskip("pypdf")
    limit = sys.get_int_max_str_digits()
    report = check(
        ["alpha"], ["alpha"], methods=["fuzzy"], threshold=Fraction(1, 10**limit),
        show_progress=False,
    )
    label = f"1E-{limit}"
    with localcontext() as context:
        context.prec = 3
        context.capitals = 0
        context.traps[FloatOperation] = context.traps[Inexact] = True
        # ``localcontext()`` copies the ambient flags too; earlier tests may have
        # left untrapped ones set, so start this check from a clean slate.
        context.clear_flags()
        assert f"Threshold       : {label} (fuzzy)" in report.summary()
        html = tmp_path / "report.html"
        report.to_html(html)
        assert label in html.read_text(encoding="utf-8")
        pdf = tmp_path / "report.pdf"
        report.to_pdf(pdf)
        assert label in "".join(page.extract_text() for page in pypdf.PdfReader(pdf).pages)
        assert not any(context.flags.values())


def test_h38_01_decimal_threshold_label_ignores_capitals(tmp_path, monkeypatch):
    cutoff = Decimal("1E-300")
    with localcontext() as context:
        context.capitals = 0
        report = check(["alpha"], ["alpha"], methods=["fuzzy"], threshold=cutoff,
                       show_progress=False)
        assert "Threshold       : 1E-300 (fuzzy)" in report.summary()
        result = _split_loaded(
            load_eval_payload(["alpha", "beta"]), eval_size=1, methods=["fuzzy"],
            threshold=cutoff, column="text", seed=0, move_to="train", output_train=None,
            output_eval=None,
        )[2]
        assert "Threshold       : 1E-300 (fuzzy)" in result.summary()
        html = tmp_path / "report.html"
        report.to_html(html)
        assert "Threshold: 1E-300 (fuzzy)" in html.read_text(encoding="utf-8")
        path = tmp_path / "report.json"
        report.to_json(path)
        # The JSON number keeps the default-context exponent letter as well.
        assert '"threshold": 1E-300,' in path.read_text(encoding="utf-8")
        streamlit = _run_dashboard(path, monkeypatch)
    rendered = "".join(call.args[0] for call in streamlit.html.call_args_list)
    assert "<span>Threshold: 1E-300 (fuzzy)</span>" in rendered


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ("1E-400", "1E-400 underflows the supported JSON float range."),
        ("1E+400", "1E+400 is not a finite JSON number."),
    ],
)
def test_h38_01_decimal_export_errors_ignore_capitals(tmp_path, value, message):
    """Export diagnostics quote a Decimal the same way in every context."""
    target = tmp_path / "clean.jsonl"
    rows = [{"text": "alpha", "meta": {"weights": [Decimal(value)]}}]
    clean = check(["other"], rows, methods=["exact"], show_progress=False)
    with localcontext() as context:
        context.capitals = 0
        with pytest.raises(ValueError) as caught:
            clean.to_cleaned(target)
    assert str(caught.value) == message
    assert not target.exists()


def test_h38_01_report_score_error_ignores_capitals():
    report = ContaminationReport(
        train_size=1, eval_size=1, threshold=0, methods_used=["fuzzy"],
        matches=[MatchRecord(0, 0, "alpha", "beta", Decimal("1E-400"), "fuzzy")],
    )
    with localcontext() as context:
        context.capitals = 0
        with pytest.raises(ValueError) as caught:
            report.to_dict()
    assert str(caught.value) == (
        "Invalid report match score: 1E-400 underflows the supported JSON float range."
    )


# --------------------------------------------------------------------------- #
# F2: finite literals above Decimal's exponent range are not "non-finite".
# --------------------------------------------------------------------------- #


def _audit_options(tmp_path):
    _check_cli_options(tmp_path, ["alpha"])
    return ["audit", "--train", str(tmp_path / "train.jsonl"), "--benchmarks", "gsm8k",
            "--synthetic", "--methods", "exact", "--no-progress"]


@pytest.mark.parametrize("command", ["check", "audit"])
@pytest.mark.parametrize("magnitude", [MAX_EMAX - 1, MAX_EMAX, MAX_EMAX + 1, MAX_EMAX + 2,
                                       10 * MAX_EMAX])
def test_h38_02_gate_rule_continues_past_decimal_exponent_range(tmp_path, command, magnitude):
    """The locked h20_10 rule, across the seam where construction stops working."""
    args = _check_cli_options(tmp_path, ["alpha"]) if command == "check" else _audit_options(
        tmp_path
    )
    runner = CliRunner()
    result = runner.invoke(app, [*args, f"--fail-above=1e{magnitude}"])
    assert result.exit_code == 0, result.output
    result = runner.invoke(app, [*args, f"--fail-above=-1e{magnitude}"])
    assert result.exit_code == 1, result.output
    assert f"exceeds threshold -1e+{magnitude + 2}%" in result.stderr


_ABOVE_RANGE = [
    # Equal values on both sides of the seam print the same threshold.
    (f"-1e{MAX_EMAX + 1}", f"-1e+{MAX_EMAX + 3}%"),
    (f"-10e{MAX_EMAX}", f"-1e+{MAX_EMAX + 3}%"),
    (f"-1.0e{MAX_EMAX + 1}", f"-1e+{MAX_EMAX + 3}%"),
    (f"-1.5e{MAX_EMAX + 1}", f"-1.5e+{MAX_EMAX + 3}%"),
    (f"-1.5e{MAX_EMAX + 1:_}", f"-1.5e+{MAX_EMAX + 3}%"),
    (f"-1.5E+{MAX_EMAX + 1}", f"-1.5e+{MAX_EMAX + 3}%"),
    # Six significant digits, half-even, keep the locked ``1.00000`` rounding zeros.
    (f"-9.999995e{MAX_EMAX + 1}", f"-1.00000e+{MAX_EMAX + 4}%"),
    (f"-1.234565e{MAX_EMAX + 1}", f"-1.23456e+{MAX_EMAX + 3}%"),
]


@pytest.mark.parametrize(("literal", "threshold"), _ABOVE_RANGE)
def test_h38_02_failing_gate_above_range_prints_its_magnitude(tmp_path, literal, threshold):
    result = CliRunner().invoke(
        app, [*_check_cli_options(tmp_path, ["alpha"]), f"--fail-above={literal}"]
    )
    assert result.exit_code == 1, result.output
    assert f"Contamination rate 100.0% exceeds threshold {threshold}" in result.stderr


def test_h38_02_in_range_neighbor_of_the_seam_keeps_its_spelling(tmp_path):
    # 0.1e(MAX_EMAX + 1) is 1e(MAX_EMAX), which Decimal can still represent.
    result = CliRunner().invoke(
        app, [*_check_cli_options(tmp_path, ["alpha"]), f"--fail-above=-0.1e{MAX_EMAX + 1}"]
    )
    assert result.exit_code == 1, result.output
    assert f"exceeds threshold -1e+{MAX_EMAX + 2}%" in result.stderr


def test_h38_02_above_range_literals_parse_to_bounded_finite_values():
    for literal, sign in ((f"1e{MAX_EMAX + 1}", 0), (f"-1e{MAX_EMAX + 1}", 1)):
        limit, percent = _parse_decimal_option(literal)
        # Tuple construction: ``-1 * Decimal("1e<MAX_EMAX>")`` would itself
        # overflow the default context's Emax (999999).
        assert limit.is_finite() and limit == Decimal((sign, (1,), MAX_EMAX))
        assert percent == f"{'-' if sign else ''}1e+{MAX_EMAX + 3}%"
    # Zero coefficients are still zero, and the small side is unchanged.
    assert _parse_decimal_option(f"-0e{MAX_EMAX + 1}") == (Decimal("-0"), None)
    assert _parse_decimal_option("-1e-2000000000000000000")[1] == "-1e-1999999999999999998%"


@pytest.mark.parametrize("literal", ["nan", "inf", "-inf", "abc", ""])
def test_h38_02_non_finite_gates_are_still_rejected(tmp_path, literal):
    result = CliRunner().invoke(
        app, [*_check_cli_options(tmp_path, ["alpha"]), f"--fail-above={literal}"]
    )
    assert result.exit_code == 2, result.output
    assert "--fail-above must be a finite number." in result.output


@pytest.mark.parametrize("literal", [f"1e{MAX_EMAX + 1}", f"-1e{MAX_EMAX + 1}"])
def test_h38_02_above_range_similarity_threshold_is_out_of_range(literal):
    with pytest.raises(ValueError, match="Fuzzy threshold must be between 0 and 1"):
        _parse_threshold(literal, ["fuzzy"])
