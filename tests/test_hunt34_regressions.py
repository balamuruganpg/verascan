"""Regression coverage for the VeraScan 0.7.25 hunt34 gate-percentage finding."""

from __future__ import annotations

from decimal import MAX_EMAX, ROUND_DOWN, ROUND_HALF_EVEN, ROUND_HALF_UP, localcontext

import pytest
from typer.testing import CliRunner

from tests.test_hunt18_regressions import _check_cli_options, _write_jsonl
from verascan.cli import app

# Exact percent, six significant digits, half-even. The first tie keeps an odd
# digit by rounding away; the second tie keeps an even digit.
_CASES = [
    ("-9.999995e10", "-1.00000e+13%"),
    ("-1.234565e20", "-1.23456e+22%"),
    (f"-9.999999999e{MAX_EMAX - 2}", f"-1.00000e+{MAX_EMAX + 1}%"),
    (f"-9.999995e{MAX_EMAX - 1}", f"-1.00000e+{MAX_EMAX + 2}%"),
]


@pytest.mark.parametrize("command", ["check", "audit"])
@pytest.mark.parametrize(
    "rounding",
    [ROUND_HALF_EVEN, ROUND_DOWN, ROUND_HALF_UP],
    ids=["half-even", "down", "half-up"],
)
@pytest.mark.parametrize(("literal", "threshold"), _CASES)
def test_h34_01_gate_percent_rounds_half_even(tmp_path, command, rounding, literal, threshold):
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
    with localcontext() as context:
        context.rounding = rounding
        context.clear_flags()
        result = CliRunner().invoke(app, [*options, f"--fail-above={literal}"])
        assert not any(context.flags.values())
    assert result.exit_code == 1, result.output
    assert f"Contamination rate {rate} exceeds threshold {threshold}" in result.stderr
