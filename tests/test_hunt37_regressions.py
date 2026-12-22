"""Regression coverage for the VeraScan 0.7.28 hunt37 formatting findings."""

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
    InvalidOperation,
    Overflow,
    Rounded,
    localcontext,
)
from fractions import Fraction

import pytest
import typer
from typer.testing import CliRunner

from tests.test_hunt18_regressions import _check_cli_options, _write_jsonl
from verascan import ContaminationReport, MatchRecord
from verascan.cli import (
    _distinct_fail_percents,
    _fail_gate,
    _format_gate_percent,
    _parse_decimal_option,
    app,
)

# Equal to a locked literal, but the CLI text carries extra coefficient zeros.
_REDUNDANT_GATES = [
    ("-1.0e-10", "-1e-10", "-1e-08%"),
    ("-1.00e-10", "-1e-10", "-1e-08%"),
    ("-10e-11", "-1e-10", "-1e-08%"),
    ("-1.00000e-10", "-1e-10", "-1e-08%"),
    ("-1.0e-9", "-1e-9", "-1e-07%"),
    ("-10e-10", "-1e-9", "-1e-07%"),
    ("-1.0e-11", "-1e-11", "-1e-09%"),
    ("-10e-12", "-1e-11", "-1e-09%"),
    ("-0.500", "-0.5", "-50%"),
    ("-1.500", "-1.5", "-150%"),
    ("-1.250", "-1.25", "-125%"),
    ("-1.2500", "-1.25", "-125%"),
    ("-10.000", "-10", "-1000%"),
    ("-10.0000", "-10", "-1000%"),
    ("-1.0e308", "-1e308", "-1e+310%"),
    ("-1.00e308", "-1e308", "-1e+310%"),
    ("-10e307", "-1e308", "-1e+310%"),
]
# Positive in-range literals already normalize. They must stay on that spelling.
_POSITIVE_CONTROLS = [
    ("1.0e-10", "1e-08%"),
    ("1.00000e-10", "1e-08%"),
]
# Past Decimal's exponent range. Rounding zeros stay; padding zeros do not.
_EXTREME_PERCENTS = [
    ("-9.999995e-2000000000000000000", "-1.00000e-1999999999999999997%"),
    ("9.999995e-2000000000000000000", "1.00000e-1999999999999999997%"),
    ("-1.234565e-2000000000000000000", "-1.23456e-1999999999999999998%"),
    ("-1.0e-2000000000000000000", "-1e-1999999999999999998%"),
    ("1e-2000000000000000000", "1e-1999999999999999998%"),
]
# Primary spellings collide at ``1e-08%`` / ``1e-07%``. The limit is reprinted
# with its full coefficient and a two-digit exponent.
_COLLISIONS = [
    (10**10, Decimal("9.999995e-11"), "1e-08%", "9.999995e-09%"),
    (10**9, Decimal("9.999995e-10"), "1e-07%", "9.999995e-08%"),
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
_CONTEXTS = [
    {},
    {"prec": 1},
    {"prec": 6},
    {"prec": 50},
    {"Emin": -5, "Emax": 5},
    {"Emin": -5, "Emax": 5, "clamp": 1},
    {"capitals": 0},
    {"capitals": 1},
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
@pytest.mark.parametrize(("literal", "locked", "threshold"), _REDUNDANT_GATES)
def test_h37_01_redundant_negative_literals_match_locked_spelling(
    tmp_path, command, literal, locked, threshold
):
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
    assert _format_gate_percent(Decimal(locked)) == threshold
    assert Decimal(literal) == Decimal(locked)


@pytest.mark.parametrize(("literal", "threshold"), _POSITIVE_CONTROLS)
def test_h37_02_positive_in_range_literals_keep_locked_spelling(tmp_path, literal, threshold):
    result = CliRunner().invoke(
        app, [*_check_cli_options(tmp_path, ["alpha"]), f"--fail-above={literal}"]
    )
    assert result.exit_code == 1, result.output
    assert f"Contamination rate 100.0% exceeds threshold {threshold}" in result.stderr
    assert _format_gate_percent(Decimal(literal)) == threshold


@pytest.mark.parametrize(("literal", "threshold"), _EXTREME_PERCENTS)
def test_h37_03_extreme_underflow_keeps_rounded_coefficient(tmp_path, literal, threshold):
    result = CliRunner().invoke(
        app, [*_check_cli_options(tmp_path, ["alpha"]), f"--fail-above={literal}"]
    )
    assert result.exit_code == 1, result.output
    assert f"Contamination rate 100.0% exceeds threshold {threshold}" in result.stderr
    assert _parse_decimal_option(literal)[1] == threshold


@pytest.mark.parametrize(("eval_size", "limit", "rate", "threshold"), _COLLISIONS)
def test_h37_04_collision_fallback_pads_exponent(capsys, eval_size, limit, rate, threshold):
    exact = Fraction(1, eval_size)
    assert _distinct_fail_percents(exact, limit, exact_rate=exact) == (rate, threshold)
    with pytest.raises(typer.Exit) as caught:
        _fail_gate(_one_match(eval_size), limit)
    assert caught.value.exit_code == 1
    err = capsys.readouterr().err
    assert f"Contamination rate {rate} exceeds threshold {threshold}" in err
    assert "e-8%" not in err
    assert "e-9%" not in err


def test_h37_05_spellings_ignore_decimal_context():
    """Precision, rounding, exponent limits, clamp, capitals, and traps."""
    gates = [(Decimal(literal), threshold) for literal, _, threshold in _REDUNDANT_GATES]
    gates.append((Decimal("-9.999995e-10"), "-1.00000e-07%"))
    gates.append((Decimal("-1.230004"), "-123.000%"))
    gates.append((Decimal("-1000000"), "-1e+08%"))
    gates.append((Decimal("-1e6"), "-1e+08%"))
    gates.extend((Decimal(literal), threshold) for literal, threshold in _POSITIVE_CONTROLS)
    gates.append((Decimal(f"-9.999995e{MAX_EMAX - 1}"), f"-1.00000e+{MAX_EMAX + 2}%"))
    gates.append((Decimal(f"-1.0e{MAX_EMAX - 1}"), f"-1e+{MAX_EMAX + 1}%"))
    inside = Decimal("-9.999995e-1000000000000000000")
    for rounding in _ROUNDINGS:
        for extra in _CONTEXTS:
            with localcontext() as context:
                context.rounding = rounding
                _apply_context(context, extra)
                context.traps[Inexact] = True
                context.traps[FloatOperation] = True
                context.traps[Overflow] = True
                context.traps[Rounded] = True
                context.traps[InvalidOperation] = True
                context.clear_flags()
                for limit, threshold in gates:
                    assert _format_gate_percent(limit) == threshold, (extra, rounding, limit)
                assert _format_gate_percent(inside) == "-1.00000e-999999999999999997%"
                for literal, threshold in _EXTREME_PERCENTS:
                    assert _parse_decimal_option(literal)[1] == threshold, (extra, literal)
                for eval_size, limit, rate, threshold in _COLLISIONS:
                    exact = Fraction(1, eval_size)
                    assert _distinct_fail_percents(exact, limit, exact_rate=exact) == (
                        rate,
                        threshold,
                    ), (extra, rounding, limit)
                assert not any(context.flags.values()), (extra, rounding)
