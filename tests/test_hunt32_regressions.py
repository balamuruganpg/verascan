"""Regression coverage for the VeraScan 0.7.24 hunt32 split-ratio finding."""

from __future__ import annotations

import json
from decimal import Decimal, FloatOperation, Inexact, localcontext
from fractions import Fraction

import pytest
from typer.testing import CliRunner

from verascan import split
from verascan.cli import app
from verascan.loaders import load_texts

_CASES = [
    (5, 0.1, 1, "80.0%", "20.0%"),
    (5, 0.3, 1, "80.0%", "20.0%"),
    (5, 0.7, 3, "40.0%", "60.0%"),
    (5, 0.9, 5, "0.0%", "100.0%"),
    (10, 0.05, 1, "90.0%", "10.0%"),
    (10, 0.15, 1, "90.0%", "10.0%"),
    (30, 0.85, 25, "16.7%", "83.3%"),
    (5, 0.2, 1, "80.0%", "20.0%"),
    (10, 0.2, 2, "80.0%", "20.0%"),
]


def _write_jsonl(path, texts):
    path.write_text("".join(json.dumps({"text": text}) + "\n" for text in texts), encoding="utf-8")
    return str(path)


@pytest.mark.parametrize(
    ("count", "ratio", "eval_count", "train_percent", "eval_percent"),
    _CASES,
)
def test_h32_01_cli_float_spellings_match_exact_binary_ratios(
    tmp_path, count, ratio, eval_count, train_percent, eval_percent
):
    rows = [f"row-{index}-unique" for index in range(count)]
    assert round(count * Fraction(ratio)) == eval_count
    assert round(count * Fraction(Decimal(str(ratio)))) != eval_count or ratio in {0.2}
    train, evaluation = split(rows, methods=["exact"], eval_size=ratio, seed=0)
    assert (len(train), len(evaluation)) == (count - eval_count, eval_count)
    source = _write_jsonl(tmp_path / "rows.jsonl", rows)
    train_path = tmp_path / "train.jsonl"
    eval_path = tmp_path / "eval.jsonl"
    result = CliRunner().invoke(
        app,
        [
            "split",
            "--input",
            source,
            "--methods",
            "exact",
            "--no-progress",
            "--seed",
            "0",
            f"--eval-size={ratio}",
            "--output-train",
            str(train_path),
            "--output-eval",
            str(eval_path),
        ],
    )
    assert result.exit_code == 0, result.output
    assert f"  Total samples   : {count}" in result.output
    assert f"  Train split     : {count - eval_count} samples ({train_percent} of input)" in result.output
    assert f"  Eval split      : {eval_count} samples ({eval_percent} of input)" in result.output
    assert "  Dropped rows    : 0" in result.output
    assert load_texts(train_path) == list(train)
    assert load_texts(eval_path) == list(evaluation)
    assert len(train_path.read_text(encoding="utf-8").splitlines()) == count - eval_count
    assert len(eval_path.read_text(encoding="utf-8").splitlines()) == eval_count


@pytest.mark.parametrize("mode", ["default", "restricted", "traps"])
def test_h32_02_binary_ratio_rounding_ignores_decimal_context(tmp_path, mode):
    rows = [f"row-{index}-unique" for index in range(5)]
    source = _write_jsonl(tmp_path / "rows.jsonl", rows)
    eval_path = tmp_path / "eval.jsonl"
    with localcontext() as context:
        if mode == "restricted":
            context.prec = 1
            context.traps[FloatOperation] = True
            context.traps[Inexact] = True
        elif mode == "traps":
            context.traps[FloatOperation] = True
            context.traps[Inexact] = True
        context.clear_flags()
        result = CliRunner().invoke(
            app,
            [
                "split",
                "--input",
                source,
                "--methods",
                "exact",
                "--no-progress",
                "--seed",
                "0",
                "--eval-size=0.1",
                "--output-eval",
                str(eval_path),
            ],
        )
        assert result.exit_code == 0, result.output
        assert len(load_texts(eval_path)) == 1
        assert "  Train split     : 4 samples (80.0% of input)" in result.output
        assert "  Eval split      : 1 samples (20.0% of input)" in result.output
        assert not any(context.flags.values())


def test_h32_03_longer_decimal_spellings_keep_exact_products(tmp_path):
    """Digits beyond a float's shortest spelling stay on the exact decimal product."""
    source = _write_jsonl(tmp_path / "rows.jsonl", [f"row-{index}-unique" for index in range(45)])
    eval_path = tmp_path / "eval.jsonl"
    result = CliRunner().invoke(
        app,
        [
            "split",
            "--input",
            source,
            "--methods",
            "exact",
            "--no-progress",
            "--seed",
            "0",
            "--eval-size=0.70000000000000001",
            "--output-eval",
            str(eval_path),
        ],
    )
    assert result.exit_code == 0, result.output
    assert len(load_texts(eval_path)) == 32
    assert round(45 * Fraction(Decimal("0.70000000000000001"))) == 32
    assert round(45 * Fraction(0.7)) == 31
