"""Regression coverage for the five VeraScan 0.7.13 hunt22 findings."""

from __future__ import annotations

import sys
from decimal import Decimal, FloatOperation, Inexact, InvalidOperation, localcontext
from fractions import Fraction
from math import nextafter, sqrt
from types import SimpleNamespace

import numpy as np
import pytest
from typer.testing import CliRunner

from tests.test_hunt18_regressions import _check_cli_options, _gate_percentages, _write_jsonl
from tests.test_review4_regressions import _IndexFlatIP
from verascan import check, split
from verascan.cli import app
from verascan.dashboard import load_report


def test_h22_01_cli_preserves_strict_shortest_float_spelling(tmp_path, monkeypatch):
    class Model:
        def __init__(self, *args, **kwargs):
            pass

        def encode(self, texts, **kwargs):
            return [[1.0, 0.0] if text == "alpha" else [0.3, sqrt(1 - 0.3**2)] for text in texts]

    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=Model))
    monkeypatch.setitem(sys.modules, "faiss", SimpleNamespace(IndexFlatIP=_IndexFlatIP))
    monkeypatch.setattr("verascan.engines.semantic._PROBED", False)
    monkeypatch.setattr("verascan.engines.semantic._SEMANTIC_ERROR", None)
    options = dict(methods=["semantic"], show_progress=False)
    score = check(["alpha"], ["beta"], threshold=0, **options).matches[0].raw_score
    literal = str(score)
    assert Decimal.from_float(score) < Decimal(literal)
    path = tmp_path / "report.json"
    cli_options = _check_cli_options(tmp_path, ["beta"], methods="semantic")
    with localcontext() as context:
        context.traps[FloatOperation] = True
        for cutoff, expected in ((literal, 0), (str(Decimal.from_float(score)), 1)):
            assert check(["alpha"], ["beta"], threshold=Decimal(cutoff), **options).total_matches == expected
            result = CliRunner().invoke(
                app, [*cli_options, f"--threshold={cutoff}", "--output-json", str(path)]
            )
            assert result.exit_code == 0, result.output
            saved = load_report(path)
            assert saved["total_matches"] == expected
            assert saved["threshold"] == (score if expected else nextafter(score, 1))


def test_h22_02_numpy_fraction_cutoffs_match_python_fractions(tmp_path):
    train = ["atgwkfhhuomwvsnbmwsnyvwbfociwfoqprtyabpkj"]
    evaluation = ["atgwkfhhuomwvsnbmwsnyvwbfowiwfoqprtyabpkj"]
    options = dict(methods=["fuzzy"], show_progress=False)
    ordinary = Fraction(144115188075855872, 188232082384791343)
    numpy_fraction = Fraction(np.int64(ordinary.numerator), np.int64(ordinary.denominator))
    assert ordinary == numpy_fraction
    assert ordinary > Fraction(49, 64)
    boundary = check(train, evaluation, threshold=49 / 64, **options)
    assert boundary.matches[0].raw_score == 49 / 64
    path = tmp_path / "report.json"
    with np.errstate(over="raise"):
        for cutoff in (ordinary, numpy_fraction):
            report = check(train, evaluation, threshold=cutoff, **options)
            assert report.total_matches == 0
            assert boundary.flagged(min_score=cutoff) == []
            report.to_json(path)
            saved = load_report(path)["threshold"]
            assert saved == nextafter(49 / 64, 1)
            assert check(train, evaluation, threshold=saved, **options).matches == report.matches
    assert boundary.flagged(min_score=Fraction(10**400)) == []


@pytest.mark.parametrize(
    ("count", "ratio", "expected"),
    [(3, nextafter(1 / 6, 1), 1), (3, 1 / 6, 0), (2, 0.25, 0), (6, 0.25, 2)],
)
def test_h22_03_split_rounds_exact_float_ratios(tmp_path, count, ratio, expected):
    rows = [f"row {index}" for index in range(count)]
    assert round(count * Fraction(ratio)) == expected
    train, evaluation = split(rows, methods=["exact"], eval_size=ratio)
    assert len(evaluation) == expected
    assert len(train) == count - expected
    source = _write_jsonl(tmp_path / "rows.jsonl", rows)
    path = tmp_path / "eval.jsonl"
    result = CliRunner().invoke(
        app,
        ["split", "--input", source, "--methods", "exact", "--no-progress",
         f"--eval-size={ratio}", "--output-eval", str(path)],
    )
    assert result.exit_code == 0, result.output
    assert len(path.read_text(encoding="utf-8").splitlines()) == expected


@pytest.mark.parametrize("mode", ["default", "restricted", "no-invalid-trap"])
def test_h22_04_extreme_cli_exponents_ignore_decimal_context(tmp_path, mode):
    options = _check_cli_options(tmp_path, ["beta"], methods="fuzzy")
    path = tmp_path / "report.json"
    literal = "1e-2000000000000000000"
    runner = CliRunner()
    with localcontext() as context:
        if mode == "restricted":
            context.Emax = 5
            context.Emin = -100
            context.traps[FloatOperation] = True
            context.traps[Inexact] = True
        elif mode == "no-invalid-trap":
            context.traps[InvalidOperation] = False
        context.clear_flags()
        result = runner.invoke(app, [*options, f"--threshold={literal}", "--output-json", str(path)])
        assert result.exit_code == 0, repr(result.exception)
        saved = load_report(path)
        assert saved["total_matches"] == 0
        assert saved["threshold"] == nextafter(0, 1)
        result = runner.invoke(app, [*options, f"--fail-above=-{literal}"])
        assert result.exit_code == 1, repr(result.exception)
        assert "exceeds threshold -1e-1999999999999999998%" in result.stderr
        assert not any(context.flags.values())


@pytest.mark.parametrize("trap", [False, True])
def test_h22_05_recurring_gate_diagnostic_ignores_inexact_trap(tmp_path, trap):
    options = _check_cli_options(tmp_path, ["alpha", "beta", "gamma"])
    literal = "0.333333333333333333333333333333333333"
    with localcontext() as context:
        context.prec = 5
        context.traps[FloatOperation] = True
        context.traps[Inexact] = trap
        context.clear_flags()
        result = CliRunner().invoke(app, [*options, f"--fail-above={literal}"])
        assert result.exit_code == 1, repr(result.exception)
        assert isinstance(result.exception, SystemExit)
        rate, limit = _gate_percentages(result.stderr)
        assert rate > limit == Decimal("33.3333333333333333333333333333333333")
        assert not any(context.flags.values())
