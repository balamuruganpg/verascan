"""JSON loading and optional local Streamlit dashboard launcher."""

from __future__ import annotations

import importlib.util
import json
import math
import subprocess
import sys
from decimal import Decimal, InvalidOperation, localcontext
from fractions import Fraction
from pathlib import Path
from typing import Any, cast

from verascan.loaders import (
    _JSON_FLOAT_OVERFLOW,
    _JSON_FLOAT_UNDERFLOW,
    _JSON_INT_OVERFLOW,
    _decode_json_value,
    _InvalidJSONConstant,
    _JSONNegativeZero,
    _json_too_deep,
    _JSONObject,
    _parse_json,
    _parse_json_float,
)
from verascan.report import (
    _fraction_decimal,
    _validate_report_match_score,
    calculate_contamination_rate,
    contamination_status,
    format_contamination_rate,
)

_PRECISE_REPORT_FIELDS = {"threshold", "contamination_rate"}
_PRECISE_MATCH_FIELDS = {"score", "raw_score"}


def report_metrics(data: dict[str, Any]) -> tuple[int, float | Decimal, str]:
    """Calculate report metrics from match rows, including for older exports."""
    matches = data["matches"]
    flagged = len({match["eval_index"] for match in matches})
    eval_size = data["eval_size"]
    rate = calculate_contamination_rate(flagged, eval_size)
    precise_rate = _fraction_decimal(Fraction(flagged, eval_size) if eval_size else Fraction(0))
    # Keep the usual numeric rate whenever it formats to the exact row-count
    # label. Retain additional precision when binary64 would change that label.
    if format_contamination_rate(rate) != format_contamination_rate(precise_rate):
        rate = precise_rate
    return flagged, rate, contamination_status(len(matches), rate)


def _parse_report_float(literal: str) -> Decimal | _InvalidJSONConstant:
    value = _parse_json_float(literal)
    if isinstance(value, _InvalidJSONConstant):
        return value
    if value:
        return Decimal(literal)
    # Preserve the quantum of a zero when Decimal can represent its exponent.
    # A zero significand remains valid even with an oversized exponent.
    with localcontext() as context:
        context.traps[InvalidOperation] = False
        exact = Decimal(literal)
    return exact if exact.is_finite() else Decimal.from_float(value)


def _parse_precise_report_field(key: str, value: Any, *, decimal_threshold: bool) -> Any:
    typed_threshold = key == "threshold" and decimal_threshold
    if typed_threshold and isinstance(value, int) and not isinstance(value, bool):
        if isinstance(value, _JSONNegativeZero):
            return Decimal("-0")
        return Decimal(value)
    if isinstance(value, _InvalidJSONConstant) and (
        value.detail == _JSON_FLOAT_UNDERFLOW
        or (typed_threshold and value.detail in {_JSON_FLOAT_OVERFLOW, _JSON_INT_OVERFLOW})
    ):
        # Parse the original number without depending on binary64 range or
        # leaking Decimal errors into the caller's context.
        with localcontext() as context:
            context.traps[InvalidOperation] = False
            exact = Decimal(value.literal)
        if exact.is_finite() and (key == "threshold" or exact > 0):
            return exact
    return value


def _parse_match_decimal_zeros(value: Any) -> Any:
    """Restore typed integer negative zeros before generic JSON decoding."""
    if not isinstance(value, list):
        return value
    matches = []
    for row in value:
        if isinstance(row, _JSONObject):
            fields = dict(row.pairs)
            row = _JSONObject([
                (
                    key,
                    Decimal("-0") if (
                        key in _PRECISE_MATCH_FIELDS
                        and isinstance(item, _JSONNegativeZero)
                        and fields.get(f"{key}_type") == "decimal"
                    ) else item,
                )
                for key, item in row.pairs
            ])
        matches.append(row)
    return matches


def load_report(path: str) -> dict[str, Any]:
    """Read and validate JSON reports, including the 0.5.0 export schema."""
    location = f"in Verascan JSON report '{path}'"
    try:
        parsed = _parse_json(
            Path(path).read_text(encoding="utf-8"), parse_float=_parse_report_float
        )
    except (json.JSONDecodeError, UnicodeError) as exc:
        raise ValueError(f"Invalid JSON {location}: {exc}") from exc
    except RecursionError as exc:
        raise _json_too_deep(location) from exc

    if isinstance(parsed, _JSONObject):
        decimal_threshold = dict(parsed.pairs).get("threshold_type") == "decimal"
        fields = []
        for key, value in parsed.pairs:
            if key in _PRECISE_REPORT_FIELDS:
                value = _parse_precise_report_field(key, value, decimal_threshold=decimal_threshold)
            elif key == "matches":
                value = _parse_match_decimal_zeros(value)
            fields.append((key, value))
        parsed = _JSONObject(fields)
    data = _decode_json_value(parsed, location, include_fields=True, preserve_decimals=True)
    try:
        _validate_report(data)
    except ValueError as exc:
        raise ValueError(f"Invalid Verascan JSON report '{path}': {exc}") from exc
    report = cast(dict[str, Any], _decode_json_value(parsed, location))
    for key in _PRECISE_REPORT_FIELDS:
        exact = data.get(key)
        if key == "threshold" and exact is not None and data.get("threshold_type") == "decimal":
            report[key] = Decimal(exact)
        elif isinstance(exact, Decimal) and (
            exact != Decimal(str(report[key]))
            or (key == "contamination_rate" and 0 < exact < Decimal.from_float(sys.float_info.min))
        ):
            report[key] = exact
    for match, exact_match in zip(report["matches"], data["matches"]):
        for key in _PRECISE_MATCH_FIELDS:
            exact = exact_match.get(key)
            if match.get(f"{key}_type") == "decimal" and exact is not None:
                match[key] = Decimal(exact)
                # Keep decoded rows directly usable as MatchRecord arguments.
                del match[f"{key}_type"]
            elif isinstance(exact, Decimal) and exact != Decimal(str(match[key])):
                match[key] = exact
    return report


def _validate_report(data: Any) -> None:
    if not isinstance(data, dict):
        raise ValueError("A Verascan report must be a JSON object.")
    for key in ("train_size", "eval_size"):
        value = data.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"Invalid report field '{key}': expected a non-negative integer.")
    matches = data.get("matches")
    if not isinstance(matches, list):
        raise ValueError("Invalid report: 'matches' must be a list.")
    for match in matches:
        if not isinstance(match, dict):
            raise ValueError("Invalid report: each match must be an object.")
        for field in ("eval_text", "train_text", "method"):
            if not isinstance(match.get(field), str):
                raise ValueError(f"Invalid report match field '{field}': expected text.")
        for field, size in (("eval_index", "eval_size"), ("train_index", "train_size")):
            index = match.get(field)
            if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < data[size]:
                raise ValueError(f"Invalid report match '{field}': row index is out of bounds.")
        _validate_report_match_score(match.get("score"), "score")
        if "raw_score" in match:
            _validate_report_match_score(match["raw_score"], "raw_score")
        if "benchmark" in match and not isinstance(match["benchmark"], str):
            raise ValueError("Invalid report match benchmark: expected text.")
    for field in ("methods_used", "benchmarks", "threshold_methods"):
        value = data.get(field, [])
        if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
            raise ValueError(f"Invalid report field '{field}': expected a list of names.")
    if "threshold" in data:
        threshold = data["threshold"]
        try:
            finite = (
                threshold.is_finite()
                if isinstance(threshold, Decimal)
                else not isinstance(threshold, bool)
                and isinstance(threshold, int)
                and math.isfinite(threshold)
            )
        except OverflowError:
            finite = False
        if not finite:
            raise ValueError("Invalid report threshold: expected a finite number.")
        methods = set(data.get("methods_used", []))
        methods.update(match["method"] for match in matches)
        methods.update(data.get("threshold_methods", []))
        typed_threshold = data.get("threshold_type") == "decimal"
        # Legacy untyped semantic reports may contain finite out-of-range cutoffs.
        requires_range = "fuzzy" in methods or (typed_threshold and "semantic" in methods)
        if requires_range and not 0 <= threshold <= 1:
            raise ValueError("Invalid report threshold: expected a number between 0 and 1.")


def demo_report() -> dict[str, Any]:
    """Return five labeled planted pairs without reading or writing user data."""
    from verascan import AuditReport, MatchRecord

    pairs = [
        ("What is the capital of France?", "What is the capital of France?", "exact", "mmlu", 1.0),
        (
            "A shop sells 12 apples at $2 each. What is the total?",
            "A shop sells 12 apples at $2 each. What is the total?",
            "exact",
            "gsm8k",
            1.0,
        ),
        (
            "Explain why plants need sunlight to grow.",
            "Explain why green plants need sunlight for growth.",
            "semantic",
            "mmlu",
            0.9632,
        ),
        (
            "def add(a, b):\n    return a + b",
            "def add(x, y):\n    return x + y",
            "fuzzy",
            "humaneval",
            0.9184,
        ),
        (
            "A train travels 60 miles in two hours. Find its average speed.",
            "A train covers 60 miles in 2 hours. Calculate its average speed.",
            "semantic",
            "gsm8k",
            0.8841,
        ),
    ]
    report = AuditReport(
        train_size=1000,
        eval_size=100,
        methods_used=["exact", "fuzzy", "semantic"],
        benchmarks=["mmlu", "gsm8k", "humaneval"],
        threshold=0.85,
        matches=[
            MatchRecord(i, 10 + i, evaluation, training, score, method)
            for i, (training, evaluation, method, _, score) in enumerate(pairs)
        ],
        eval_records=[{"benchmark": pair[3]} for pair in pairs],
    )
    return report.to_dict()


def launch_dashboard(path: str, *, demo: bool = False) -> int:
    """Run the packaged dashboard using this interpreter, bound to localhost."""
    if not demo:
        load_report(path)
    if importlib.util.find_spec("streamlit") is None:
        raise ImportError(
            'The dashboard requires Streamlit. Install pip install "verascan[dashboard]".'
        )
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(Path(__file__).with_name("dashboard_app.py")),
            "--server.address=127.0.0.1",
            "--browser.gatherUsageStats=false",
            "--theme.base=dark",
            "--theme.primaryColor=#ffffff",
            "--theme.backgroundColor=#000000",
            "--theme.secondaryBackgroundColor=#141414",
            "--theme.textColor=#ffffff",
            "--",
            str(Path(path).resolve()),
        ]
        + (["--demo"] if demo else []),
        check=False,
    ).returncode
