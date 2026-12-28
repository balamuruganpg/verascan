"""Every report surface must not depend on the caller's Decimal context.

Hunts 34 to 38 each found one surface that followed an ambient Decimal setting
(rounding, precision, exponent limits, ``capitals``, or a trap). This module
checks the whole class at once. It renders each surface under the default
context, then again under hostile contexts with every signal trapped. The
bytes must match and no flag may be raised.
"""

from __future__ import annotations

import json
import re
import runpy
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from decimal import (
    MAX_EMAX,
    ROUND_05UP,
    ROUND_CEILING,
    ROUND_DOWN,
    ROUND_FLOOR,
    ROUND_HALF_DOWN,
    ROUND_HALF_EVEN,
    ROUND_HALF_UP,
    ROUND_UP,
    Clamped,
    Decimal,
    DivisionByZero,
    FloatOperation,
    Inexact,
    InvalidOperation,
    Overflow,
    Rounded,
    Subnormal,
    Underflow,
    localcontext,
)
from fractions import Fraction
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from typer.testing import CliRunner

from verascan import ContaminationReport, MatchRecord, audit, check
from verascan._decimal_text import decimal_text, number_text
from verascan.cli import app
from verascan.dashboard import load_report
from verascan.loaders import load_eval_payload
from verascan.report import format_contamination_rate, format_match_score
from verascan.split import _split_loaded

_SIGNALS = (
    Clamped,
    DivisionByZero,
    FloatOperation,
    Inexact,
    InvalidOperation,
    Overflow,
    Rounded,
    Subnormal,
    Underflow,
)
_ROUNDINGS = (
    ROUND_HALF_EVEN,
    ROUND_HALF_UP,
    ROUND_HALF_DOWN,
    ROUND_DOWN,
    ROUND_UP,
    ROUND_FLOOR,
    ROUND_CEILING,
    ROUND_05UP,
)
_VARIANTS: tuple[dict[str, Any], ...] = (
    {},
    {"prec": 1},
    {"prec": 3},
    {"Emin": -5, "Emax": 5},
    {"Emin": -5, "Emax": 5, "clamp": 1},
    {"capitals": 0},
)
# Every rounding mode crossed with every single-setting variant.
_MATRIX = [{"rounding": rounding, **variant} for rounding in _ROUNDINGS for variant in _VARIANTS]
# Slower surfaces (PDF, dashboard, CLI, pipelines) use combined settings.
_COMBINED = [
    {"capitals": 0},
    {"prec": 1, "rounding": ROUND_DOWN, "Emin": -5, "Emax": 5, "clamp": 1, "capitals": 0},
    {"prec": 3, "rounding": ROUND_CEILING, "capitals": 0},
    {"rounding": ROUND_05UP, "Emin": -5, "Emax": 5, "capitals": 0},
]
_TIMESTAMP = re.compile(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} UTC")


def _context_id(settings: dict[str, Any]) -> str:
    return ",".join(f"{name}={value}" for name, value in settings.items()) or "default"


@contextmanager
def _hostile(settings: dict[str, Any]) -> Iterator[None]:
    """Apply *settings*, trap every signal, and require that none is raised."""
    with localcontext() as context:
        for name, value in settings.items():
            setattr(context, name, value)
        for signal in _SIGNALS:
            context.traps[signal] = True
        context.clear_flags()
        yield
        raised = [signal.__name__ for signal, value in context.flags.items() if value]
        assert not raised, (settings, raised)


def _invariant(render: Callable[[], str], contexts: list[dict[str, Any]]) -> str:
    expected = render()
    for settings in contexts:
        with _hostile(settings):
            actual = render()
        assert actual == expected, _context_id(settings)
    return expected


def _one_match_report(eval_size: int, flagged: int = 1, **options: Any) -> ContaminationReport:
    matches = [MatchRecord(i, 0, "shared", "shared", 1.0, "exact") for i in range(flagged)]
    return ContaminationReport(
        train_size=1, eval_size=eval_size, methods_used=["exact"], matches=matches, **options
    )


def _reports() -> dict[str, ContaminationReport]:
    limit = sys.get_int_max_str_digits()
    options = {"show_progress": False}
    reports = {
        "float-threshold": check(
            ["alpha beta gamma delta epsilon"],
            ["alpha beta gamma delta epsilon", "alpha beta gamma delta epsilom", "other row"],
            methods=["exact", "fuzzy"],
            threshold=0.85,
            **options,
        ),
        "decimal-threshold": check(
            ["alpha"], ["alpha"], methods=["fuzzy"], threshold=Decimal("1E-300"), **options
        ),
        "fraction-threshold": check(
            ["alpha"], ["alpha"], methods=["fuzzy"], threshold=Fraction(1, 10**limit), **options
        ),
        "longdouble-threshold": check(
            ["alpha"],
            ["alpha"],
            methods=["fuzzy"],
            threshold=np.nextafter(np.longdouble("0.85"), np.longdouble(1)),
            **options,
        ),
        "decimal-scores": ContaminationReport(
            train_size=2,
            eval_size=3,
            methods_used=["fuzzy"],
            threshold=Decimal("1E-300"),
            matches=[
                MatchRecord(0, 0, "a", "a", Decimal("1E-300"), "fuzzy", raw_score=Decimal("1E-300")),
                MatchRecord(1, 1, "b c", "b d", Decimal("0.123456789"), "fuzzy"),
                MatchRecord(2, 0, "x", "x", Decimal("-0"), "fuzzy"),
            ],
        ),
        # 1 / 10^400 is a Decimal rate far below binary64.
        "tiny-decimal-rate": _one_match_report(10**400),
        "two-digit-exponent-rate": _one_match_report(10**10),
        "recurring-rate": _one_match_report(3),
        "near-five-percent": _one_match_report(20001, flagged=1000),
        "near-hundred-percent": _one_match_report(2000, flagged=1999),
    }
    return reports


_REPORTS = _reports()


def _summary(report: ContaminationReport) -> str:
    return report.summary()


def _json_text(report: ContaminationReport, path: Path) -> str:
    report.to_json(path)
    return path.read_text(encoding="utf-8")


def _html_text(report: ContaminationReport, path: Path) -> str:
    report.to_html(path)
    return _TIMESTAMP.sub("<timestamp>", path.read_text(encoding="utf-8"))


def _pdf_text(report: ContaminationReport, path: Path) -> str:
    from pypdf import PdfReader

    report.to_pdf(path)
    text = "\n".join(page.extract_text() for page in PdfReader(path).pages)
    return _TIMESTAMP.sub("<timestamp>", text)


@pytest.mark.parametrize("name", sorted(_REPORTS))
def test_summary_json_and_html_ignore_decimal_context(tmp_path, name):
    report = _REPORTS[name]
    _invariant(lambda: _summary(report), _MATRIX)
    _invariant(lambda: _json_text(report, tmp_path / "report.json"), _MATRIX)
    _invariant(lambda: _html_text(report, tmp_path / "report.html"), _COMBINED)


@pytest.mark.parametrize("name", ["decimal-threshold", "fraction-threshold", "decimal-scores"])
def test_pdf_text_ignores_decimal_context(tmp_path, name):
    pytest.importorskip("pypdf")
    _invariant(lambda: _pdf_text(_REPORTS[name], tmp_path / "report.pdf"), _COMBINED)


def test_locked_exponent_spellings_survive_lowercase_capitals(tmp_path):
    """The hunt38 F1 surfaces keep ``1E-…`` with ``capitals=0``."""
    limit = sys.get_int_max_str_digits()
    tiny = _REPORTS["fraction-threshold"]
    with _hostile({"capitals": 0, "prec": 3}):
        assert f"Threshold       : 1E-{limit} (fuzzy)" in tiny.summary()
        assert f"1E-{limit}" in _html_text(tiny, tmp_path / "tiny.html")
    decimal = _REPORTS["decimal-scores"]
    with _hostile({"capitals": 0}):
        assert "Threshold       : 1E-300 (fuzzy)" in decimal.summary()
        assert "Threshold: 1E-300 (fuzzy)" in _html_text(decimal, tmp_path / "decimal.html")
        assert "data-score='1E-300'" in _html_text(decimal, tmp_path / "decimal.html")
        exported = _json_text(decimal, tmp_path / "decimal.json")
        assert '"threshold": 1E-300' in exported
        assert '"score": -0e0' in exported
        assert format_match_score(Decimal("1E-300")) == "1E-300"


def test_split_and_audit_summaries_ignore_decimal_context():
    payload = load_eval_payload(["alpha", "beta"])

    def split_summary() -> str:
        return _split_loaded(
            payload,
            eval_size=1,
            methods=["fuzzy"],
            threshold=Decimal("1E-300"),
            column="text",
            seed=0,
            move_to="train",
            output_train=None,
            output_eval=None,
        )[2].summary()

    def audit_summary() -> str:
        return audit(
            ["alpha"],
            ["gsm8k"],
            methods=["exact", "fuzzy"],
            threshold=Decimal("1E-300"),
            synthetic=True,
            show_progress=False,
        ).summary()

    assert "Threshold       : 1E-300 (fuzzy)" in _invariant(split_summary, _COMBINED)
    assert "Threshold       : 1E-300 (fuzzy)" in _invariant(audit_summary, _COMBINED)


def test_check_pipeline_ignores_decimal_context():
    """Matching, scoring, and the rate are computed independently of the caller."""

    def run() -> str:
        report = check(
            ["The capital of France is Paris.", "alpha beta gamma delta epsilon zeta"],
            [
                "The capital of France is Paris.",
                "alpha beta gamma delta epsilon zetas",
                "An unseen evaluation example.",
            ],
            methods=["exact", "ngram", "fuzzy"],
            threshold=Decimal("0.8"),
            show_progress=False,
        )
        return json.dumps(report.to_dict(), default=number_text, sort_keys=True)

    _invariant(run, _COMBINED)


def _dashboard_calls(path: Path, monkeypatch) -> str:
    streamlit = MagicMock()
    streamlit.cache_data.side_effect = lambda **options: lambda function: function
    streamlit.columns.side_effect = lambda spec, **options: [
        nullcontext() for _ in range(spec if isinstance(spec, int) else len(spec))
    ]
    streamlit.container.side_effect = lambda **options: nullcontext()
    streamlit.multiselect.side_effect = lambda label, items, *, default, **options: default
    streamlit.slider.side_effect = lambda label, low, high, value, step, **options: value
    streamlit.text_input.return_value = ""
    streamlit.selectbox.side_effect = lambda label, items, **options: items[0]
    streamlit.toggle.return_value = False
    streamlit.session_state = {}
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, "streamlit", streamlit)
        patch.setitem(sys.modules, "altair", MagicMock())
        patch.setattr(sys, "argv", ["dashboard_app.py", str(path)])
        runpy.run_module("verascan.dashboard_app", run_name="__main__")
    streamlit.error.assert_not_called()
    rendered = []
    for name, args, kwargs in streamlit.mock_calls:
        texts = [repr(value) for value in (*args, *kwargs.values()) if isinstance(value, str)]
        if texts:
            rendered.append(f"{name}: {' | '.join(texts)}")
    return "\n".join(rendered)


@pytest.mark.parametrize("name", ["decimal-threshold", "decimal-scores", "tiny-decimal-rate"])
def test_dashboard_ignores_decimal_context(tmp_path, monkeypatch, name):
    path = tmp_path / "report.json"
    _REPORTS[name].to_json(path)
    rendered = _invariant(lambda: _dashboard_calls(path, monkeypatch), _COMBINED)
    if name != "tiny-decimal-rate":
        assert "1E-300" in rendered


def test_dashboard_scope_panel_keeps_locked_threshold_spelling(tmp_path, monkeypatch):
    """With no pairs, the scope panel prints the stored threshold itself."""
    report = check(["alpha"], ["omega"], methods=["fuzzy"], threshold=Decimal("1E-300"))
    path = tmp_path / "report.json"
    report.to_json(path)
    assert load_report(path)["threshold"] == Decimal("1E-300")
    with _hostile({"capitals": 0}):
        rendered = _dashboard_calls(path, monkeypatch)
    assert "<dt>Similarity threshold</dt><dd>1E-300</dd>" in rendered


_GATE_LITERALS = [
    "0.5",
    "-0.5",
    "-1.0e-10",
    "-9.999995e-10",
    "1e308",
    "-1e309",
    f"1e{MAX_EMAX}",
    f"-1e{MAX_EMAX}",
    f"1e{MAX_EMAX + 1}",
    f"-1e{MAX_EMAX + 1}",
    "-9.999995e-2000000000000000000",
    "1e-2000000000000000000",
]


def test_cli_gate_output_ignores_decimal_context(tmp_path):
    data = tmp_path / "data.jsonl"
    data.write_text('{"text": "alpha"}\n{"text": "beta"}\n', encoding="utf-8")
    train = tmp_path / "train.jsonl"
    train.write_text('{"text": "alpha"}\n', encoding="utf-8")
    runner = CliRunner()

    def run(literal: str) -> str:
        result = runner.invoke(
            app,
            [
                "check",
                "--train",
                str(train),
                "--eval",
                str(data),
                "--methods",
                "exact,fuzzy",
                "--threshold",
                "1e-300",
                "--no-progress",
                f"--fail-above={literal}",
            ],
        )
        return f"exit={result.exit_code}\n{result.output}"

    for literal in _GATE_LITERALS:
        _invariant(lambda: run(literal), _COMBINED)


def test_decimal_text_matches_default_str_in_every_context():
    values = [
        Decimal("1E-300"),
        Decimal("-0"),
        Decimal("0E-10"),
        Decimal("0.85"),
        Decimal("123.4500"),
        Decimal("1E+5"),
        Decimal(f"-1E+{MAX_EMAX}"),
        Decimal("-1E-1999999999999999997"),
        Decimal("NaN"),
        Decimal("-Infinity"),
    ]
    expected = [str(value) for value in values]
    for settings in _MATRIX:
        with _hostile(settings):
            assert [decimal_text(value) for value in values] == expected, settings
            assert [number_text(value) for value in values] == expected, settings
    assert number_text(0.85) == "0.85"
    assert number_text(Fraction(1, 3)) == "1/3"
    assert format_contamination_rate(Fraction(1, 10**400)) == "1e-398%"
