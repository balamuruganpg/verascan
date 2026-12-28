"""ContaminationReport and supporting data structures."""

from __future__ import annotations

import html
import json
import math
import re
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from decimal import (
    MAX_EMAX,
    MIN_EMIN,
    ROUND_CEILING,
    ROUND_HALF_EVEN,
    Context,
    Decimal,
    localcontext,
)
from fractions import Fraction
from numbers import Real
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from jinja2 import Template
from markupsafe import Markup

from verascan._decimal_text import decimal_text, number_text
from verascan._version import __version__
from verascan.loaders import _JSON_FLOAT_UNDERFLOW, LoadedEval, write_dataset_rows
from verascan.normalize import aligned_word_spans, comparison_token, format_compatible

_HIGH_CONTAMINATION_DECIMAL_RATE = Decimal("0.05")
_HIGH_CONTAMINATION_RATE = float(_HIGH_CONTAMINATION_DECIMAL_RATE)
_HTML_OMISSIONS = re.compile(r"[\x00\ud800-\udfff]")

# ---------------------------------------------------------------------------
# MatchRecord
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MatchRecord:
    """A single flagged pair of texts."""

    eval_index: int
    train_index: int
    eval_text: str
    train_text: str
    score: float | Decimal
    method: str  # "exact" | "ngram" | "fuzzy" | "semantic"
    diff: str | None = None  # word-level diff HTML (populated by report)
    # Unrounded score used for cutoff comparisons, when available.
    raw_score: float | Decimal | None = None


def _steps_to_opcodes(
    steps: list[tuple[int, int, int]],
) -> list[tuple[str, int, int, int, int]]:
    """Merge one-token edits into the opcode spans the reports render."""
    tags = ("equal", "replace", "delete", "insert")
    opcodes: list[tuple[str, int, int, int, int]] = []
    for how, i, j in steps:
        tag = tags[how]
        if how == 0 or how == 1:
            span = (tag, i, i + 1, j, j + 1)
        elif how == 2:
            span = (tag, i, i + 1, j, j)
        else:
            span = (tag, i, i, j, j + 1)
        if opcodes and opcodes[-1][0] == tag:
            previous = opcodes[-1]
            opcodes[-1] = (tag, previous[1], span[2], previous[3], span[4])
        else:
            opcodes.append(span)
    return opcodes


def _token_keys(words: list[str]) -> list[str]:
    """Fold each whitespace token for the review diff."""
    return [comparison_token(word) for word in words]


def _align_words_linear(
    a_keys: list[str], b_keys: list[str]
) -> list[tuple[str, int, int, int, int]]:
    """Diagonal alignment for sequences too long for the edit table.

    A mismatch whose next tokens agree is a substitution. That keeps a
    repeated word matched in place instead of striking a shifted copy.
    Equality uses the folded token, so a homoglyph is not a mismatch.
    """
    steps: list[tuple[int, int, int]] = []
    i = 0
    j = 0
    n = len(a_keys)
    m = len(b_keys)
    while i < n and j < m:
        if a_keys[i] == b_keys[j]:
            steps.append((0, i, j))
            i += 1
            j += 1
        elif i + 1 < n and j + 1 < m and a_keys[i + 1] == b_keys[j + 1]:
            steps.append((1, i, j))
            i += 1
            j += 1
        elif (
            j + 1 < m
            and a_keys[i] == b_keys[j + 1]
            and not (i + 1 < n and a_keys[i + 1] == b_keys[j])
        ):
            steps.append((3, i, j))
            j += 1
        elif i + 1 < n and a_keys[i + 1] == b_keys[j]:
            steps.append((2, i, j))
            i += 1
        else:
            steps.append((1, i, j))
            i += 1
            j += 1
    while i < n:
        steps.append((2, i, j))
        i += 1
    while j < m:
        steps.append((3, i, j))
        j += 1
    return _steps_to_opcodes(steps)


def _surplus_opcodes(
    a_keys: list[str], b_keys: list[str]
) -> list[tuple[str, int, int, int, int]] | None:
    """Mark only tokens one side has more of, when the other side is covered.

    An extra word makes the multisets unequal, so the equal-count short
    circuit does not apply. The edit alignment then strikes a shifted copy
    that both sides still contain. When every token on one side still appears
    on the other, that copy stays unmarked and only the surplus is inserted
    or deleted. A real substitution covers neither side and stays on the
    edit alignment. Runs are O(n), including a rotation too long for the table.
    """
    a_counts = Counter(a_keys)
    b_counts = Counter(b_keys)
    a_covers_b = all(count <= a_counts[key] for key, count in b_counts.items())
    b_covers_a = all(count <= b_counts[key] for key, count in a_counts.items())
    if a_covers_b == b_covers_a:
        return None

    shorter, longer = (b_keys, a_keys) if a_covers_b else (a_keys, b_keys)
    surplus = 2 if a_covers_b else 3
    steps: list[tuple[int, int, int]] = []
    matched = 0
    for index, key in enumerate(longer):
        in_order = matched < len(shorter) and key == shorter[matched]
        i, j = (index, matched) if a_covers_b else (matched, index)
        steps.append((0 if in_order else surplus, i, j))
        matched += in_order
    if matched == len(shorter):
        return _steps_to_opcodes(steps)

    # For a rotation, keep shared words unmarked in the longer text's order.
    remaining = b_counts if a_covers_b else a_counts
    opcodes: list[tuple[str, int, int, int, int]] = []
    equal, change = ("equal", "delete") if a_covers_b else ("equal_eval", "insert")
    for index, key in enumerate(longer):
        tag = equal if remaining[key] > 0 else change
        remaining[key] -= 1
        start = index
        if opcodes and opcodes[-1][0] == tag:
            previous = opcodes.pop()
            start = previous[1] if a_covers_b else previous[3]
        opcode = (tag, start, index + 1, 0, 0) if a_covers_b else (tag, 0, 0, start, index + 1)
        opcodes.append(opcode)
    return opcodes


def _align_words(a: list[str], b: list[str]) -> list[tuple[str, int, int, int, int]]:
    """Minimize word edits, keeping the most unchanged words among tied paths."""
    a_keys = _token_keys(a)
    b_keys = _token_keys(b)
    if a_keys == b_keys or Counter(a_keys) == Counter(b_keys):
        # Same words, including a moved copy and a copy the fold erases.
        # Striking one of them deletes a token both sides still contain.
        return [("equal", 0, len(a), 0, len(b))] if a else []
    surplus = _surplus_opcodes(a_keys, b_keys)
    if surplus is not None:
        return surplus
    n = len(a)
    m = len(b)
    if n * m > 1_000_000:
        return _align_words_linear(a_keys, b_keys)
    width = m + 1
    dist = [0] * ((n + 1) * width)
    parent = bytearray((n + 1) * width)
    # One edit costs more than all the possible unchanged words combined.
    # Score suffixes so the diagonal tie-break keeps the earliest repeated word.
    edit_cost = min(n, m) + 1

    def at(i: int, j: int) -> int:
        return i * width + j

    for i in range(n - 1, -1, -1):
        dist[at(i, m)] = (n - i) * edit_cost
        parent[at(i, m)] = 2
    for j in range(m - 1, -1, -1):
        dist[at(n, j)] = (m - j) * edit_cost
        parent[at(n, j)] = 3
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            same = a_keys[i] == b_keys[j]
            best = dist[at(i + 1, j + 1)] + (-1 if same else edit_cost)
            how = 0 if same else 1
            delete = dist[at(i + 1, j)] + edit_cost
            if delete < best:
                best = delete
                how = 2
            insert = dist[at(i, j + 1)] + edit_cost
            if insert < best:
                best = insert
                how = 3
            dist[at(i, j)] = best
            parent[at(i, j)] = how
    steps: list[tuple[int, int, int]] = []
    i = j = 0
    while i < n or j < m:
        how = parent[at(i, j)]
        steps.append((how, i, j))
        i += how != 3
        j += how != 2
    return _steps_to_opcodes(steps)


def _word_diff_opcodes(
    train: str, eval_text: str
) -> tuple[list[tuple[int, int]], list[tuple[int, int]], list[tuple[str, int, int, int, int]]]:
    """Word alignment shared by the HTML report and the PDF report.

    See :func:`_align_words`. A repeated word that still appears on both
    sides stays unmarked; only the tokens that actually changed are struck.
    A pair the fold already treats as the same text, including a homoglyph
    or a format character that changes how ``str.split`` cuts the line,
    stays unmarked after its word boundaries are aligned.
    """
    compatible = format_compatible(train, eval_text)
    if resolved := aligned_word_spans(train, eval_text, has_edits=not compatible):
        train_spans, eval_spans = resolved
    else:
        train_spans = [match.span() for match in re.finditer(r"\S+", train)]
        eval_spans = [match.span() for match in re.finditer(r"\S+", eval_text)]
    if compatible:
        equal = [("equal", 0, len(train_spans), 0, len(eval_spans))]
        return train_spans, eval_spans, equal if train_spans or eval_spans else []
    train_words = [train[start:end] for start, end in train_spans]
    eval_words = [eval_text[start:end] for start, end in eval_spans]
    return train_spans, eval_spans, _align_words(train_words, eval_words)


def stored_similarity(score: float | Fraction, threshold: float) -> float:
    """Four-decimal similarity that stays faithful to the admitting comparison.

    Fuzzy Jaccard estimates and semantic cosines use this one rule:

    - round to four decimal places;
    - a value of at least 1 stays 1;
    - any lower value is never stored as 1 (rounding 0.99996 or 0.999991
      must not invent a perfect score);
    - if rounding would fall under *threshold*, store the next four-decimal
      value that still meets *threshold*;
    - if that adjustment would itself be a manufactured 1, store *score*
      unchanged so ``flagged(min_score=threshold)`` still contains the pair.
    """
    # The effective cutoff is also used for admission and Fraction exports.
    # Equivalent cutoffs must produce identical stored scores on replay.
    threshold = binary64_cutoff(threshold)
    # MinHash counts provide an exact ratio; cosine scores are binary64.
    value = score if isinstance(score, Fraction) else float(score)
    clamped = max(-1, min(1, value))
    stored = float(round(clamped, 4))
    if clamped < 1.0 and stored >= 1.0:
        stored = 0.9999
    if stored < threshold:
        bumped = math.floor(threshold * 10000 + 1) / 10000
        if bumped > 1.0:
            bumped = 1.0
        if (bumped >= 1.0 and clamped < 1.0) or bumped < threshold:
            return float(clamped)
        stored = bumped
    return stored


def _is_real_numeric_scalar(value: Any) -> bool:
    return isinstance(value, (Real, Decimal)) and not isinstance(
        value, (bool, np.bool_, np.timedelta64)
    )


def _is_finite_real_numeric_scalar(value: Any) -> bool:
    if not _is_real_numeric_scalar(value):
        return False
    if isinstance(value, Decimal):
        return value.is_finite()
    if isinstance(value, (float, np.floating)):
        return bool(np.isfinite(value))
    # Integers and fractions are finite even beyond the binary64 range.
    return True


def _python_fraction(value: Fraction) -> Fraction:
    # Some fractions retain fixed-width NumPy integer components.
    return Fraction(int(value.numerator), int(value.denominator))


def _fraction_decimal(value: Fraction, *, rounding: str = ROUND_HALF_EVEN) -> Decimal:
    """Convert a fraction with enough precision for an exact terminating decimal."""
    fraction = _python_fraction(value)
    numerator = Decimal(fraction.numerator)
    if fraction.denominator == 1:
        return numerator
    # The denominator's bit length bounds the additional digits required for
    # terminating decimals. Recurring fractions retain a precise approximation.
    precision = len(numerator.as_tuple().digits) + max(28, fraction.denominator.bit_length())
    context = Context(
        prec=precision, rounding=rounding, Emin=MIN_EMIN, Emax=MAX_EMAX, traps=[]
    )
    return context.divide(numerator, Decimal(fraction.denominator))


def validate_report_threshold(threshold: float) -> None:
    """Require a finite real threshold even when no similarity engine uses it."""
    if not _is_finite_real_numeric_scalar(threshold):
        raise ValueError("threshold must be a finite real numeric scalar.")


def validate_similarity_threshold(threshold: float, name: str) -> None:
    """Require a real numeric scalar within the supported similarity range."""
    if isinstance(threshold, Fraction):
        threshold = _python_fraction(threshold)
    if not _is_finite_real_numeric_scalar(threshold) or not 0 <= threshold <= 1:
        raise ValueError(f"{name} must be between 0 and 1.")


def _validate_report_match_score(value: Any, field: str) -> None:
    """Require a match score representable in the supported report number domain."""
    lower = -1 if field == "score" else 0
    if (
        not isinstance(value, (int, float, Decimal))
        or not _is_finite_real_numeric_scalar(value)
        or not lower <= value <= 1
    ):
        raise ValueError(f"Invalid report match {field}: expected a number between {lower} and 1.")
    if isinstance(value, Decimal) and value and float(value) == 0:
        raise ValueError(
            f"Invalid report match {field}: {decimal_text(value)} {_JSON_FLOAT_UNDERFLOW}."
        )


def binary64_cutoff(threshold: float | Decimal | Fraction) -> float:
    """Return the smallest binary64 score that meets a numeric cutoff."""
    if isinstance(threshold, Fraction):
        # Some integer scalars retain their fixed-width types inside a Fraction.
        # Use Python integers for conversion and exact cross-multiplication.
        threshold = _python_fraction(threshold)
    rounded = float(threshold)
    # Explicit conversion keeps the comparison exact even when the caller
    # traps implicit Decimal/float operations.
    comparison = Decimal.from_float(rounded) if isinstance(threshold, Decimal) else rounded
    return math.nextafter(rounded, math.inf) if comparison < threshold else rounded


def _fraction_report_cutoff(
    threshold: Fraction, matches: Sequence[MatchRecord], *, uses_similarity: bool
) -> float | Decimal:
    """Serialize a cutoff preserving admission for both float and Decimal scores."""
    fraction = _python_fraction(threshold)
    if uses_similarity and not any(
        isinstance(match.score if match.raw_score is None else match.raw_score, Decimal)
        for match in matches
    ):
        return binary64_cutoff(fraction)

    # A terminating fraction is exact. Round a recurring fraction upward so
    # that excluded Decimal scores remain excluded, then cap the approximation
    # at the admitting binary64 cutoff and any admitted Decimal scores.
    precise = _fraction_decimal(fraction, rounding=ROUND_CEILING)
    if -1 <= fraction <= 1:
        precise = min(precise, Decimal.from_float(binary64_cutoff(fraction)))
    for match in matches:
        score = match.score if match.raw_score is None else match.raw_score
        if isinstance(score, Decimal) and score >= fraction:
            precise = min(precise, score)
    return precise


def format_match_score(
    score: float | Decimal, raw_score: float | Decimal | None = None
) -> str:
    """Show the cutoff value, using four decimals when they represent it exactly."""
    cutoff_score = score if raw_score is None else raw_score
    rendered = f"{cutoff_score:.4f}"
    if isinstance(cutoff_score, Decimal):
        return rendered if Decimal(rendered) == cutoff_score else decimal_text(cutoff_score)
    return rendered if float(rendered) == cutoff_score else repr(cutoff_score)


def _visible_html_text(text: str) -> str:
    return _HTML_OMISSIONS.sub(lambda match: f"[U+{ord(match[0]):04X} omitted]", text)


def _word_diff_html(a: str, b: str) -> str:
    """Return an HTML fragment highlighting word-level differences.

    Escapes all input strings safely to prevent raw HTML/script injection
    when datasets contain code, XML, or special characters.
    """
    a_spans, b_spans, opcodes = _word_diff_opcodes(a, b)
    a_words = [html.escape(_visible_html_text(a[start:end])) for start, end in a_spans]
    b_words = [html.escape(_visible_html_text(b[start:end])) for start, end in b_spans]
    parts: list[str] = []
    for tag, i1, i2, j1, j2 in opcodes:
        if tag == "equal":
            parts.append(" ".join(a_words[i1:i2]))
        elif tag == "equal_eval":
            parts.append(" ".join(b_words[j1:j2]))
        elif tag == "replace":
            parts.append(
                f"<del>{' '.join(a_words[i1:i2])}</del> <ins>{' '.join(b_words[j1:j2])}</ins>"
            )
        elif tag == "delete":
            parts.append(f"<del>{' '.join(a_words[i1:i2])}</del>")
        elif tag == "insert":
            parts.append(f"<ins>{' '.join(b_words[j1:j2])}</ins>")
    return " ".join(parts)


def _decimal_percent(rate: Decimal) -> Decimal:
    """Scale a finite rate by 100 without rounding to the Decimal context."""
    if not rate.is_finite():
        return rate
    if rate.is_zero():
        return Decimal(0).copy_sign(rate)
    sign, digits, exponent = rate.as_tuple()
    return Decimal((sign, digits, int(exponent) + 2))


def _pad_scientific_exponent(text: str) -> str:
    """Give a one-digit scientific exponent the two-digit width of binary64.

    Decimal's general format drops the leading zero (``1e-8``). Padding is a
    text edit, so capitals, precision, and exponent limits cannot change it
    or signal a flag.
    """
    mantissa, separator, exponent = text.partition("e")
    if not separator:
        return text
    sign = exponent[0] if exponent[:1] in "+-" else ""
    digits = exponent[len(sign) :]
    if sign and len(digits) == 1 and digits.isdigit():
        exponent = f"{sign}0{digits}"
    return mantissa + separator + exponent


def _below_high_contamination_rate(rate: float | Decimal) -> bool:
    cutoff = (
        _HIGH_CONTAMINATION_DECIMAL_RATE if isinstance(rate, Decimal) else _HIGH_CONTAMINATION_RATE
    )
    return rate < cutoff


def format_contamination_rate(rate: float | Decimal | Fraction) -> str:
    """Format contamination rate as a percentage string, never showing '0.0%' if rate > 0."""
    if isinstance(rate, Fraction):
        rate = _fraction_decimal(rate)
    elif isinstance(rate, float):
        # Rates exposed as floats use their decimal spelling for display.
        # This avoids binary multiplication shifting a decimal half-tie.
        rate = Decimal(str(rate))
    if rate <= 0:
        return "0.0%"
    pct = _decimal_percent(rate) if isinstance(rate, Decimal) else rate * 100
    with localcontext() as context:
        context.rounding = ROUND_HALF_EVEN
        standard = f"{rate:.1%}"
        if _below_high_contamination_rate(rate) and standard == "5.0%":
            precise = f"{pct:.6f}".rstrip("0").rstrip(".")
            return f"{precise}%" if precise != "5" else "<5.0%"
        # 0.9995 is not the whole evaluation set. One decimal would print 100.0%.
        if rate < 1 and standard == "100.0%":
            for decimals in range(2, 16):
                precise = f"{pct:.{decimals}f}".rstrip("0").rstrip(".")
                if precise != "100":
                    return f"{precise}%"
            precise = f"{pct:.16g}"
            return f"{precise}%" if Decimal(precise) < 100 else "<100.0%"
        if standard != "0.0%":
            return standard
        for decimals in (3, 4, 5, 6):
            val = f"{pct:.{decimals}f}".rstrip("0").rstrip(".")
            if val and float(val) > 0:
                return f"{val}%"
        rendered = f"{pct:.6g}"
    if isinstance(pct, Decimal):
        # Strip redundant decimal zeros without applying the ambient context's
        # exponent limits, which can round a strictly positive value to zero.
        mantissa, separator, exponent = rendered.partition("e")
        if "." in mantissa:
            mantissa = mantissa.rstrip("0").rstrip(".")
            rendered = mantissa + separator + exponent
        rendered = _pad_scientific_exponent(rendered)
    return f"{rendered}%"


def _rate_bar_width(rate: float | Decimal) -> str:
    """Return the numeric CSS width for a contamination-rate bar.

    Float bars keep the raw percent spelling. Decimal bars use the locked
    ``format_contamination_rate`` spelling, so capitals and the unrounded
    coefficient cannot change the width.
    """
    if isinstance(rate, Decimal):
        label = format_contamination_rate(rate)
        if label.endswith("%") and not label.startswith("<"):
            return label[:-1]
        percent = _decimal_percent(rate)
        return decimal_text(min(percent, Decimal(100)))
    return str(min(rate * 100, 100))


def calculate_contamination_rate(flagged: int, eval_size: int) -> float | Decimal:
    """Return the row fraction with enough precision for its percentage label."""
    if not flagged or not eval_size:
        return 0.0
    fraction = Fraction(flagged, eval_size)
    rate: float | Decimal = flagged / eval_size
    # An exact subnormal fraction can round up to the smallest normal float.
    if rate <= sys.float_info.min and fraction < sys.float_info.min:
        # Use the usual 28 digits of precision even when a caller has set
        # narrower exponent limits, reduced precision or enabled traps.
        context = Context(prec=28, rounding=ROUND_HALF_EVEN, Emin=MIN_EMIN, Emax=MAX_EMAX, traps=[])
        rate = context.divide(Decimal(flagged), Decimal(eval_size))
    # Preserve the usual numeric rate whenever it formats to the row-count
    # label. Either binary64 or 28-digit Decimal division can hide a half-tie.
    precise_rate = _fraction_decimal(fraction)
    if format_contamination_rate(rate) != format_contamination_rate(precise_rate):
        return precise_rate
    return rate


def contamination_status(total_matches: int, rate: float | Decimal) -> str:
    """Classify a report using the published Clean, Low and High scale."""
    if not total_matches:
        return "Clean"
    return "Low" if _below_high_contamination_rate(rate) else "High"


def threshold_methods(methods: Sequence[str]) -> list[str]:
    return [method for method in methods if method in {"fuzzy", "semantic"}]


def _numpy_float_cutoff(threshold: np.floating[Any]) -> float | Decimal:
    """Represent a NumPy floating cutoff without losing its precision."""
    rounded = float(threshold)
    if np.isfinite(threshold) and threshold != rounded:
        # A longdouble's shortest spelling can coincide with the rounded
        # float's spelling while their values straddle a score.
        numerator, denominator = threshold.as_integer_ratio()
        # The denominator is a power of two. Build its exact decimal
        # expansion without depending on the caller's Decimal context.
        places = denominator.bit_length() - 1
        coefficient = Decimal(numerator * 5**places).as_tuple()
        return Decimal((coefficient.sign, coefficient.digits, -places))
    return rounded


def matching_criteria(methods: Sequence[str], threshold: float) -> list[tuple[str, str]]:
    """Describe the criterion for engines with similarity or overlap scores."""
    criteria = []
    scored_methods = threshold_methods(methods)
    if scored_methods:
        try:
            # number_text keeps a Decimal's ``1E-300`` independent of the
            # caller's ``capitals`` setting.
            label = number_text(
                _numpy_float_cutoff(threshold) if isinstance(threshold, np.floating) else threshold
            )
        except ValueError:
            if not isinstance(threshold, Fraction):
                raise
            # Large rational components may exceed Python's integer string limit.
            label = decimal_text(_fraction_decimal(threshold))
        criteria.append(("Threshold", f"{label} ({', '.join(scored_methods)})"))
    if "ngram" in methods:
        criteria.append(("N-gram", "any retained overlap"))
    return criteria


def _encode_report_json(value: Any, encoder: json.JSONEncoder) -> str:
    """Encode report containers while keeping finite Decimals as JSON numbers."""
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError("Out of range Decimal values are not JSON compliant")
        encoded = decimal_text(value)
        # Preserve signed zero even in readers that decode JSON integers as int.
        return "-0e0" if encoded == "-0" else encoded
    if isinstance(value, dict) and value:
        fields = [
            f"{encoder.encode(key)}: {_encode_report_json(item, encoder)}"
            for key, item in value.items()
        ]
        return "{\n  " + ",\n".join(fields).replace("\n", "\n  ") + "\n}"
    if isinstance(value, list) and value:
        items = [_encode_report_json(item, encoder) for item in value]
        return "[\n  " + ",\n".join(items).replace("\n", "\n  ") + "\n]"
    return encoder.encode(value)


# ---------------------------------------------------------------------------
# ContaminationReport
# ---------------------------------------------------------------------------


@dataclass
class ContaminationReport:
    """Holds all contamination results and provides export helpers."""

    train_size: int = 0
    eval_size: int = 0
    matches: list[MatchRecord] = field(default_factory=list)
    methods_used: list[str] = field(default_factory=list)
    threshold: float = 0.85
    eval_texts: list[str] = field(default_factory=list, repr=False)
    eval_records: list[dict[str, Any]] | None = field(default=None, repr=False)
    eval_columns: list[str] | None = field(default=None, repr=False)
    eval_column: str = "text"
    _eval_frame: pd.DataFrame | None = field(default=None, init=False, repr=False, compare=False)

    # ---- query helpers -------------------------------------------------- #

    def flagged(self, *, min_score: float | Decimal | Fraction = 0.0) -> list[MatchRecord]:
        """Return matches at or above *min_score*, using the unrounded score when available."""
        if (
            not _is_real_numeric_scalar(min_score)
            or (isinstance(min_score, Decimal) and min_score.is_nan())
            or (isinstance(min_score, (float, np.floating)) and np.isnan(min_score))
        ):
            raise ValueError("min_score must be a real numeric scalar other than NaN.")
        if isinstance(min_score, np.integer):
            min_score = int(min_score)
        elif isinstance(min_score, Fraction):
            min_score = _python_fraction(min_score)

        # Imported Decimal scores require the original numeric cutoff. In
        # particular, converting a Decimal cutoff to binary64 may exclude equality.
        precise_cutoff = min_score
        if isinstance(min_score, np.floating) and np.isfinite(min_score):
            precise_cutoff = Fraction(*min_score.as_integer_ratio())
        elif isinstance(min_score, (float, np.floating)):
            precise_cutoff = Decimal.from_float(float(min_score))
        # For engine scores, maintain the binary64 admitting comparison and
        # avoid NumPy promotion narrowing a Python score.
        cutoff = (
            binary64_cutoff(min_score) if isinstance(min_score, (Decimal, np.floating)) else min_score
        )
        matches = []
        for match in self.matches:
            score = match.score if match.raw_score is None else match.raw_score
            if score >= (precise_cutoff if isinstance(score, Decimal) else cutoff):
                matches.append(match)
        return matches

    @property
    def total_matches(self) -> int:
        """Total number of flagged matches."""
        return len(self.matches)

    @property
    def contamination_rate(self) -> float | Decimal:
        """Fraction of eval examples that appear in at least one match."""
        return calculate_contamination_rate(len(self.contaminated_indices()), self.eval_size)

    @property
    def formatted_contamination_rate(self) -> str:
        """Contamination rate formatted as a percentage string, never showing '0.0%' if matches exist."""
        rate = Fraction(len(self.contaminated_indices()), self.eval_size) if self.eval_size else Fraction(0)
        return format_contamination_rate(rate)

    @property
    def contamination_status(self) -> str:
        return contamination_status(self.total_matches, self.contamination_rate)

    @property
    def matching_criteria(self) -> list[tuple[str, str]]:
        return matching_criteria(self.methods_used, self.threshold)

    @property
    def exact_count(self) -> int:
        return sum(1 for m in self.matches if m.method == "exact")

    @property
    def fuzzy_count(self) -> int:
        return sum(1 for m in self.matches if m.method == "fuzzy")

    @property
    def ngram_count(self) -> int:
        return sum(1 for m in self.matches if m.method == "ngram")

    @property
    def semantic_count(self) -> int:
        return sum(1 for m in self.matches if m.method == "semantic")

    # ---- display -------------------------------------------------------- #

    def summary(self) -> str:
        """Return a human-readable summary string."""
        unique_eval = {m.eval_index for m in self.matches}
        lines = [
            "",
            "=" * 47,
            "  Verascan Contamination Report",
            "=" * 47,
            f"  Train size      : {self.train_size:,}",
            f"  Eval size       : {self.eval_size:,}",
            f"  Methods         : {', '.join(self.methods_used)}",
            *[f"  {label:<16}: {value}" for label, value in self.matching_criteria],
            "-" * 47,
            f"  Total matches   : {len(self.matches)}",
            f"  Contaminated    : {len(unique_eval)} / {self.eval_size} eval samples "
            f"({self.formatted_contamination_rate})",
        ]
        if self.exact_count:
            lines.append(f"    Exact matches : {self.exact_count}")
        if self.ngram_count:
            lines.append(f"    N-gram matches: {self.ngram_count}")
        if self.fuzzy_count:
            lines.append(f"    Fuzzy matches : {self.fuzzy_count}")
        if self.semantic_count:
            lines.append(f"    Semantic hits : {self.semantic_count}")
        lines.append("=" * 47)
        lines.append("")
        text = "\n".join(lines)
        return text

    # ---- serialisation -------------------------------------------------- #

    def to_dict(self) -> dict[str, Any]:
        """Serialise the report to a plain dict."""
        validate_report_threshold(self.threshold)
        scored_methods = threshold_methods(self.methods_used)
        uses_similarity = bool(scored_methods) or any(
            match.method in {"fuzzy", "semantic"} for match in self.matches
        )
        if uses_similarity:
            validate_similarity_threshold(self.threshold, "Report threshold")
        for match in self.matches:
            _validate_report_match_score(match.score, "score")
            if match.raw_score is not None:
                _validate_report_match_score(match.raw_score, "raw_score")
        threshold: float | Decimal = self.threshold
        if isinstance(threshold, np.floating):
            threshold = _numpy_float_cutoff(threshold)
        elif isinstance(threshold, np.integer):
            threshold = int(threshold)
        elif isinstance(threshold, Fraction):
            threshold = _fraction_report_cutoff(
                threshold, self.matches, uses_similarity=uses_similarity
            )
        if isinstance(threshold, int) and abs(threshold) > sys.float_info.max:
            threshold = Decimal(threshold)
        return {
            "version": __version__,
            "train_size": self.train_size,
            "eval_size": self.eval_size,
            "threshold": threshold,
            # Decimal and float cutoffs can share the same JSON spelling
            # while admitting different binary64 scores.
            **({"threshold_type": "decimal"} if isinstance(threshold, Decimal) else {}),
            "methods_used": self.methods_used,
            "threshold_methods": scored_methods,
            "contamination_rate": self.contamination_rate,
            "total_matches": len(self.matches),
            "exact_matches": self.exact_count,
            "ngram_matches": self.ngram_count,
            "fuzzy_matches": self.fuzzy_count,
            "semantic_matches": self.semantic_count,
            "matches": [
                {
                    "eval_index": m.eval_index,
                    "train_index": m.train_index,
                    "eval_text": m.eval_text,
                    "train_text": m.train_text,
                    "score": m.score,
                    "method": m.method,
                    **({"raw_score": m.raw_score} if m.raw_score is not None else {}),
                }
                for m in self.matches
            ],
        }

    def to_json(self, path: str) -> None:
        """Write the report to a JSON file."""
        encoder = json.JSONEncoder(indent=2, ensure_ascii=False, allow_nan=False)
        data = self.to_dict()
        for match in data["matches"]:
            for key in ("score", "raw_score"):
                # Identical JSON spellings can represent distinct cutoffs.
                if isinstance(match.get(key), Decimal):
                    match[f"{key}_type"] = "decimal"
        rendered = _encode_report_json(data, encoder)
        Path(path).write_text(rendered, encoding="utf-8", errors="backslashreplace")

    def to_pdf(self, path: str) -> None:
        """Write a paginated PDF with summary, match table and highlighted differences."""
        from verascan.pdf_report import write_pdf

        write_pdf(self, path)

    def to_html(self, path: str) -> None:
        """Render a self-contained, modern HTML report."""
        report = self.to_dict()
        benchmark_keys = {
            name: str(index) for index, name in enumerate(report.get("benchmarks", []))
        }
        enriched = []
        for m, match_dict in zip(self.matches, report["matches"]):
            benchmark = match_dict.get("benchmark")
            if (
                benchmark is None
                and self.eval_records is not None
                and m.eval_index < len(self.eval_records)
            ):
                benchmark = self.eval_records[m.eval_index].get("benchmark")
            enriched.append(
                {
                    **asdict(m),
                    # The data-score attribute must not follow the caller's capitals.
                    "score": number_text(m.score),
                    "eval_text": _visible_html_text(m.eval_text),
                    "train_text": _visible_html_text(m.train_text),
                    "benchmark": _visible_html_text(benchmark)
                    if isinstance(benchmark, str)
                    else benchmark,
                    "benchmark_key": benchmark_keys.get(benchmark, "")
                    if isinstance(benchmark, str)
                    else "",
                    "score_label": format_match_score(m.score, m.raw_score),
                    "diff_html": Markup(_word_diff_html(m.train_text, m.eval_text)),
                }
            )

        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        html_out = _HTML_TEMPLATE.render(
            report=report,
            matches=enriched,
            benchmark_keys=benchmark_keys,
            benchmark_pair_counts=Counter(match["benchmark_key"] for match in enriched),
            status=self.contamination_status,
            criteria=self.matching_criteria,
            flagged_examples=len(self.contaminated_indices()),
            contamination_pct=self.formatted_contamination_rate,
            contamination_pct_width=_rate_bar_width(report["contamination_rate"]),
            timestamp=timestamp,
            version=__version__,
        )
        Path(path).write_text(_visible_html_text(html_out), encoding="utf-8")

    # ---- cleaned eval export -------------------------------------------- #

    def contaminated_indices(self) -> set[int]:
        """Return eval indices that appear in at least one match."""
        return {m.eval_index for m in self.matches}

    def _eval_row_count(self) -> int:
        if self._eval_frame is not None:
            return len(self._eval_frame)
        if self.eval_records is not None:
            return len(self.eval_records)
        if self.eval_texts:
            return len(self.eval_texts)
        return self.eval_size

    def _eval_payload(self) -> LoadedEval:
        if (
            self.eval_records is None
            and self._eval_frame is None
            and not self.eval_texts
            and self.eval_size > 0
        ):
            raise ValueError(
                "Cannot export eval examples because the original evaluation "
                "set was not retained. Run verascan.check() so the report "
                "keeps eval data, or set `eval_texts` / `eval_records`."
            )
        return LoadedEval(self.eval_texts, self.eval_records, self.eval_columns, self._eval_frame)

    def _slice_eval(self, indices: list[int]) -> list[str] | pd.DataFrame:
        return self._eval_payload().take(indices)

    def cleaned_eval(self) -> list[str] | pd.DataFrame:
        """Return evaluation examples that were **not** flagged as contaminated.

        The return type matches the original eval input to :func:`verascan.check`:
        a ``list[str]`` for list inputs, or a :class:`pandas.DataFrame` (original
        columns preserved) for DataFrame / CSV / JSONL / HuggingFace Dataset
        inputs.

        When no contamination is found the cleaned set equals the original eval.
        """
        return self._slice_eval(self._eval_indices(contaminated=False))

    def contaminated_eval(self) -> list[str] | pd.DataFrame:
        """Return evaluation examples that were flagged as contaminated.

        Same return-type rules as :meth:`cleaned_eval`. Rows follow original
        eval order; each index appears once even if it matched multiple times.
        """
        return self._slice_eval(self._eval_indices(contaminated=True))

    def _eval_indices(self, *, contaminated: bool) -> list[int]:
        flagged = self.contaminated_indices()
        return [i for i in range(self._eval_row_count()) if (i in flagged) == contaminated]

    def to_cleaned(self, path: str) -> None:
        """Write the cleaned evaluation set to *path*.

        Format is inferred from the suffix:

        * ``.csv`` — CSV with header
        * ``.jsonl`` — JSON Lines
        * ``.json`` — JSON array of records

        List inputs are written using the original text column name (default
        ``"text"``). Tabular inputs keep every original column.
        """
        self._write_eval_export(self._eval_indices(contaminated=False), path)

    def to_contaminated(self, path: str) -> None:
        """Write flagged evaluation examples to *path*. See :meth:`to_cleaned`."""
        self._write_eval_export(self._eval_indices(contaminated=True), path)

    def _write_eval_export(self, indices: list[int], path: str) -> None:
        write_dataset_rows(self._eval_payload(), indices, path, column=self.eval_column)


# ---------------------------------------------------------------------------
# Jinja2 HTML template (Modern, responsive, self-contained, interactive)
# ---------------------------------------------------------------------------

_TEMPLATE_PATH = Path(__file__).with_name("report.html")
_HTML_TEMPLATE = Template(_TEMPLATE_PATH.read_text(encoding="utf-8"), autoescape=True)
