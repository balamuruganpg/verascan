"""Command-line interface for Verascan."""

from __future__ import annotations

import re
import sys
from collections.abc import Sequence
from decimal import (
    MAX_EMAX,
    MIN_EMIN,
    MIN_ETINY,
    ROUND_HALF_EVEN,
    Context,
    Decimal,
    InvalidOperation,
    localcontext,
)
from fractions import Fraction
from pathlib import Path
from typing import NoReturn

import typer

from verascan._version import __version__
from verascan.loaders import is_local_source, validate_dataset_output, validate_output_paths
from verascan.report import (
    ContaminationReport,
    _decimal_percent,
    _pad_scientific_exponent,
    binary64_cutoff,
    format_contamination_rate,
)

_USER_ERRORS = (OSError, ValueError, KeyError, TypeError, ImportError, RuntimeError)
_REPORT_SUFFIXES = {".pdf", ".json", ".html"}
_DECIMAL_DIGITS = r"\d(?:_?\d)*"
_DECIMAL_NUMBER = re.compile(
    rf"[+-]?(?:{_DECIMAL_DIGITS}(?:\.(?:{_DECIMAL_DIGITS})?)?|\.{_DECIMAL_DIGITS})"
    rf"(?:[eE][+-]?{_DECIMAL_DIGITS})?"
)

app = typer.Typer(
    name="verascan",
    help="Detect data contamination between training and evaluation sets.",
    add_completion=False,
    no_args_is_help=True,
    rich_markup_mode=None,
)


def _fail(exc: Exception) -> NoReturn:
    typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
    raise typer.Exit(code=2) from exc


def _parse_decimal_option(value: str) -> tuple[Decimal, str | None]:
    literal = value.strip()
    if _DECIMAL_NUMBER.fullmatch(literal):
        # Construction must signal an unrepresentable exponent, regardless of
        # the caller's traps. Keep the fallback arithmetic independent as well.
        with localcontext(
            Context(
                prec=28,
                rounding=ROUND_HALF_EVEN,
                Emin=MIN_EMIN,
                Emax=MAX_EMAX,
                traps=[InvalidOperation],
            )
        ) as context:
            try:
                return Decimal(literal), None
            except InvalidOperation:
                coefficient_text, _, exponent_text = literal.lower().partition("e")
                coefficient = Decimal(coefficient_text)
                if coefficient.is_zero():
                    return coefficient, None
                scale = Decimal(exponent_text) if exponent_text else Decimal(0)
                if scale:
                    # Outside Decimal's own exponent range, only the sign and the
                    # side of the range affect a binary64 cutoff or row gate:
                    # below it, the distinction from zero; above it, a magnitude
                    # past every rate. Keep the original magnitude for a failing
                    # gate's diagnostic.
                    normalized = _strip_trailing_coefficient_zeros(coefficient)
                    mantissa, _, shift = f"{normalized:.5e}".partition("e")
                    # ``.5e`` always writes six digits. Padding on a shorter
                    # coefficient is not significant. A longer coefficient has
                    # already been rounded, and those zeros are the locked
                    # ``1.00000`` spelling (``9.999995`` half-even).
                    if len(normalized.as_tuple().digits) <= 6:
                        mantissa = mantissa.rstrip("0").rstrip(".")
                    context.prec = len(exponent_text) + len(shift) + 2
                    exponent = scale + Decimal(shift) + 2
                    # ``+`` matches the in-range spelling (``-1e+1000000000000000001%``).
                    percent = f"{mantissa}e{exponent:+f}%"
                    sign = int(coefficient.is_signed())
                    bounded = Decimal((sign, (1,), MIN_ETINY if scale < 0 else MAX_EMAX))
                    return bounded, percent
    return Decimal("NaN"), None


def _parse_fail_above(value: str) -> tuple[Decimal, str | None]:
    limit, extreme_percent = _parse_decimal_option(value)
    if not limit.is_finite():
        raise ValueError("--fail-above must be a finite number.")
    return limit, extreme_percent


def _strip_trailing_coefficient_zeros(value: Decimal) -> Decimal:
    """Drop coefficient zeros that do not change the value.

    ``.6g`` keeps those zeros whenever the coefficient has at most six
    digits, so ``Decimal('-1.0e-10')`` and ``Decimal('-1e-10')`` would
    print different percentages. Zeros created later by rounding to six
    digits (the locked ``1.00000``) are not in this coefficient. Tuple
    construction ignores precision, exponent limits, and traps.
    """
    if not value.is_finite() or value.is_zero():
        return value
    sign, digits, exponent = value.as_tuple()
    if not isinstance(exponent, int) or len(digits) <= 1:
        return value
    count = len(digits)
    while count > 1 and digits[count - 1] == 0:
        count -= 1
    if count == len(digits):
        return value
    return Decimal((sign, digits[:count], exponent + len(digits) - count))


def _plain_gate_percent(percent: Decimal) -> Decimal:
    """Fold a positive exponent when ``.6g`` would leave fixed-point notation.

    Scaling by 100 adds 2 to the stored exponent. A short coefficient such as
    ``5e1`` is the number 50, but Decimal prints scientific notation whenever
    that stored exponent is positive. Fold the shift only while the percent is
    still in the six-significant-digit fixed range (absolute value below
    ``1e6``). Larger magnitudes already print in scientific notation, and
    expanding them would change a locked coefficient such as ``-1e+310``.
    """
    sign, digits, exponent = percent.as_tuple()
    if not isinstance(exponent, int) or exponent <= 0 or percent.adjusted() >= 6:
        return percent
    return Decimal((sign, digits + (0,) * exponent, 0))


def _format_gate_percent(value: Decimal) -> str:
    """Format a gate threshold with the same rules as a contamination rate."""
    if 0 <= value <= 1:
        return format_contamination_rate(value)
    # Six significant digits stay half-even when the caller set another mode.
    with localcontext() as context:
        context.rounding = ROUND_HALF_EVEN
        if value.adjusted() > MAX_EMAX - 2:
            # The limit is finite but its percentage may exceed Decimal's own
            # exponent range. Shift the exponent in its scientific spelling.
            normalized = _strip_trailing_coefficient_zeros(value)
            mantissa, _, exponent = f"{normalized:.6g}".partition("e")
            return f"{mantissa}e+{int(exponent) + 2}%"
        percent = _plain_gate_percent(
            _strip_trailing_coefficient_zeros(_decimal_percent(value))
        )
        rendered = _pad_scientific_exponent(f"{percent:.6g}")
    return f"{rendered}%"


def _distinct_fail_percents(
    rate: float | Decimal, fail_above: float | Decimal, *, exact_rate: Fraction | None = None
) -> tuple[str, str]:
    """Keep the displayed rate strictly above the displayed failing limit."""
    limit = fail_above if isinstance(fail_above, Decimal) else Decimal(str(fail_above))
    rate_text = format_contamination_rate(exact_rate if exact_rate is not None else rate)
    threshold_text = _format_gate_percent(limit)
    # Rounding a percentage at the exponent boundary can also make its
    # printed exponent too large for Decimal to parse back.
    if limit < 0 and limit.adjusted() >= MAX_EMAX - 2:
        return rate_text, threshold_text
    if (
        not rate_text.startswith("<")
        and not threshold_text.startswith("<")
        and Decimal(rate_text[:-1]) > Decimal(threshold_text[:-1])
    ):
        return rate_text, threshold_text

    limit_percent = _decimal_percent(limit)
    if rate_text.startswith("<") or Decimal(rate_text[:-1]) <= limit_percent:
        if exact_rate is None:
            rate_percent = _decimal_percent(Decimal(str(rate)))
        else:
            # Enough digits to distinguish the row fraction from the decimal gate.
            gate_digits = len(limit.as_tuple().digits)
            denominator_digits = len(str(exact_rate.denominator))
            context = Context(
                prec=max(28, gate_digits + denominator_digits + 2),
                rounding=ROUND_HALF_EVEN,
                Emin=MIN_EMIN,
                Emax=MAX_EMAX,
                traps=[],
            )
            rate_percent = context.divide(
                Decimal(exact_rate.numerator * 100), Decimal(exact_rate.denominator)
            )
        rate_text = _format_unrounded_percent(rate_percent)
    return rate_text, _format_unrounded_percent(limit_percent)


def _format_unrounded_percent(percent: Decimal) -> str:
    """Print every coefficient digit, with a two-digit scientific exponent.

    The collision fallback must not apply six-digit gate rounding again.
    General format still drops the leading zero on a one-digit exponent
    (``e-9``). Padding restores the locked ``e-09`` width and cannot signal.
    """
    return f"{_pad_scientific_exponent(f'{percent:g}')}%"


def _fail_gate(
    report: ContaminationReport, fail_above: Decimal, extreme_percent: str | None = None
) -> None:
    flagged = len(report.contaminated_indices())
    exact_rate = Fraction(flagged, report.eval_size) if flagged else Fraction(0)
    if fail_above >= 0:
        if not flagged or fail_above >= 1:
            return
        # Extremely small exponents cannot reach even one row. Avoid expanding
        # such a limit into an integer ratio for the comparison.
        if fail_above.adjusted() >= -len(str(report.eval_size)) and exact_rate <= fail_above:
            return

    if extreme_percent is None:
        rate_text, threshold_text = _distinct_fail_percents(
            report.contamination_rate, fail_above, exact_rate=exact_rate
        )
    else:
        rate_text, threshold_text = report.formatted_contamination_rate, extreme_percent
    typer.secho(
        f"\n✘ FAIL: Contamination rate {rate_text} exceeds threshold {threshold_text}",
        fg=typer.colors.RED,
        err=True,
    )
    raise typer.Exit(code=1)


def _parse_threshold(value: str | None, methods: Sequence[str] = ()) -> float:
    if value is None:
        return 0.85
    exact, _ = _parse_decimal_option(value)
    if not exact.is_finite() or not 0 <= exact <= 1:
        for method in ("fuzzy", "semantic"):
            if method in methods:
                raise ValueError(f"{method.capitalize()} threshold must be between 0 and 1.")
        raise ValueError("Similarity threshold must be between 0 and 1.")
    rounded = float(exact)
    spelling = Decimal(str(rounded))
    # Preserve ordinary decimal cutoffs such as 0.85. Beyond binary64's
    # guaranteed decimal precision, even its shortest spelling may be stricter
    # than the actual float, so compare against the exact binary64 value.
    if spelling != exact or len(spelling.as_tuple().digits) > sys.float_info.dig:
        return binary64_cutoff(exact)
    return rounded


def _require_report_suffix(path: str) -> None:
    if Path(path).suffix.lower() not in _REPORT_SUFFIXES:
        raise ValueError("Report output must end in .pdf, .json, or .html.")


def _require_json_sidecar_suffix(path: str | None) -> None:
    if path is not None and Path(path).suffix.lower() != ".json":
        raise ValueError("--output-json must end in .json.")


def _write_report(report: ContaminationReport, path: str, *, label_format: bool = True) -> None:
    extension = Path(path).suffix.lower()
    if extension == ".pdf":
        kind, writer = "PDF", report.to_pdf
    elif extension == ".html":
        kind, writer = "HTML", report.to_html
    elif extension == ".json":
        kind, writer = "JSON", report.to_json
    else:
        raise ValueError("Report output must end in .pdf, .json, or .html.")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    writer(path)
    label = f"{kind} report" if label_format else "Report"
    typer.echo(f"{label} written to: {path}")


def _write_json_sidecar(report: ContaminationReport, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    report.to_json(path)
    typer.echo(f"JSON report written to: {path}")


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"verascan {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: bool = typer.Option(
        False,
        "--version",
        "-V",
        help="Show version and exit.",
        callback=_version_callback,
        is_eager=True,
    ),
) -> None:
    """Verascan — detect data contamination between training and evaluation sets."""


@app.command()
def check(
    train: str = typer.Option(..., "--train", "-t", help="Path to training data (CSV, JSONL, or JSON)."),
    eval: str = typer.Option(..., "--eval", "-e", help="Path to evaluation data (CSV, JSONL, or JSON)."),
    methods: str = typer.Option(
        "exact,fuzzy",
        "--methods",
        "-m",
        help="Comma-separated detection methods: exact, ngram, fuzzy, semantic.",
    ),
    threshold: str | None = typer.Option(
        None, "--threshold", help="Similarity threshold (0-1, default: 0.85)."
    ),
    column: str = typer.Option("text", "--column", "-c", help="Name of the text column."),
    fail_above: str = typer.Option(
        "1.0",
        "--fail-above",
        help="Exit with code 1 if contamination rate exceeds this (useful for CI).",
    ),
    output: str | None = typer.Option(
        None,
        "--output",
        "-o",
        help="Write report to this path (.pdf, .json, or secondary .html).",
    ),
    output_cleaned: str | None = typer.Option(
        None,
        "--output-cleaned",
        help="Write decontaminated eval set to this path (.csv, .jsonl, or .json).",
    ),
    output_json: str | None = typer.Option(
        None, "--output-json", help="Write a machine-readable JSON report to a .json path."
    ),
    train_split: str | None = typer.Option(
        None,
        "--train-split",
        help="Hugging Face split for training data (default: train[:2000]).",
    ),
    eval_split: str | None = typer.Option(
        None,
        "--eval-split",
        help="Hugging Face split for evaluation data (default: test).",
    ),
    config: str | None = typer.Option(
        None,
        "--config",
        help="Hugging Face dataset configuration name.",
    ),
    no_progress: bool = typer.Option(False, "--no-progress", help="Disable progress bars."),
) -> None:
    """Run a contamination check and print a summary."""
    from verascan.core import check as run_check

    method_list = [m.strip() for m in methods.split(",") if m.strip()]

    try:
        gate, extreme_percent = _parse_fail_above(fail_above)
        cutoff = _parse_threshold(threshold, method_list)
        validate_output_paths(
            (train, eval),
            {"--output": output, "--output-cleaned": output_cleaned, "--output-json": output_json},
        )
        if output:
            _require_report_suffix(output)
        _require_json_sidecar_suffix(output_json)
        if output_cleaned:
            validate_dataset_output(output_cleaned)
        if train_split is not None and is_local_source(train):
            raise ValueError("--train-split requires a Hugging Face dataset name for --train.")
        if eval_split is not None and is_local_source(eval):
            raise ValueError("--eval-split requires a Hugging Face dataset name for --eval.")
        if config is not None and is_local_source(train) and is_local_source(eval):
            raise ValueError("--config requires a Hugging Face dataset name.")
        report = run_check(
            train=train,
            eval=eval,
            methods=method_list,
            threshold=cutoff,
            column=column,
            train_split=train_split,
            eval_split=eval_split,
            config=config,
            show_progress=not no_progress,
        )
        if output:
            _write_report(report, output)
        if output_json:
            _write_json_sidecar(report, output_json)
        if output_cleaned:
            Path(output_cleaned).parent.mkdir(parents=True, exist_ok=True)
            report.to_cleaned(output_cleaned)
            typer.echo(f"Cleaned eval written to: {output_cleaned}")
        typer.echo(report.summary())
    except _USER_ERRORS as exc:
        _fail(exc)

    _fail_gate(report, gate, extreme_percent)


@app.command()
def gpu(
    train: str = typer.Option(
        ..., "--train", "-t", help="Training file or Hugging Face dataset name."
    ),
    benchmarks: str = typer.Option("mmlu,gsm8k,humaneval", "--benchmarks", "-b"),
    column: str = typer.Option("text", "--column", "-c"),
    device: str = typer.Option("cuda", "--device", help="NVIDIA CUDA device: cuda or cuda:N."),
    batch_size: int = typer.Option(
        256, "--batch-size", min=1, help="Embedding/index/search batch size."
    ),
    threshold: str | None = typer.Option(
        None, "--threshold", help="Similarity threshold (0-1, default: 0.85)."
    ),
    model_name: str = typer.Option("all-MiniLM-L6-v2", "--model-name"),
    max_train: int | None = typer.Option(None, "--max-train", min=1, help="Limit training rows."),
    max_eval: int | None = typer.Option(
        None, "--max-eval", min=1, help="Limit rows per benchmark."
    ),
    train_split: str | None = typer.Option(
        None, "--train-split", help="HF training split (default: train)."
    ),
    benchmark_split: str = typer.Option("test", "--benchmark-split"),
    config: str | None = typer.Option(None, "--config", help="HF training dataset configuration."),
    output: str = typer.Option(
        "report.pdf", "--output", "-o", help="Report path: .pdf, .json, or .html."
    ),
    output_json: str | None = typer.Option(
        None, "--output-json", help="JSON sidecar (.json) for the dashboard."
    ),
    synthetic: bool = typer.Option(False, "--synthetic", help="Use offline benchmark stand-ins."),
    no_progress: bool = typer.Option(False, "--no-progress"),
) -> None:
    """Audit public benchmarks using NVIDIA CUDA embeddings and GPU-preferred FAISS."""
    from verascan.gpu import cuda_info, gpu_audit

    try:
        cutoff = _parse_threshold(threshold)
        extension = Path(output).suffix.lower()
        if extension not in {".pdf", ".json", ".html"}:
            raise ValueError("GPU report output must end in .pdf, .json, or .html.")
        validate_output_paths((train,), {"--output": output, "--output-json": output_json})
        _require_json_sidecar_suffix(output_json)
        if train_split is not None and is_local_source(train):
            raise ValueError("--train-split requires a Hugging Face dataset name for --train.")
        if config is not None and is_local_source(train):
            raise ValueError("--config requires a Hugging Face dataset name for --train.")
        info = cuda_info(device)
        typer.echo(
            f"CUDA device: {info['name']} ({info['device']}); runtime {info['cuda_version']}"
        )
        typer.echo(
            f"Memory: {info['free_memory'] / 1024**3:.2f} GiB free / "
            f"{info['total_memory'] / 1024**3:.2f} GiB total; batch size {batch_size}"
        )
        report = gpu_audit(
            train,
            benchmarks,
            column=column,
            device=device,
            batch_size=batch_size,
            threshold=cutoff,
            model_name=model_name,
            max_train=max_train,
            max_eval=max_eval,
            train_split=train_split,
            config=config,
            benchmark_split=benchmark_split,
            synthetic=synthetic,
            show_progress=not no_progress,
        )
        _write_report(report, output, label_format=False)
        if output_json:
            _write_json_sidecar(report, output_json)
        typer.echo(report.summary())
    except _USER_ERRORS as exc:
        _fail(exc)


@app.command()
def dashboard(
    report: str = typer.Argument(..., help="Path to a Verascan JSON report."),
    demo: bool = typer.Option(
        False, "--demo", help="Preview five planted pairs without changing the report."
    ),
) -> None:
    """Open a local interactive Streamlit report dashboard."""
    from verascan.dashboard import launch_dashboard

    try:
        code = launch_dashboard(report, demo=demo)
    except _USER_ERRORS as exc:
        _fail(exc)
    raise typer.Exit(code=code)


def _parse_eval_size(value: str) -> Decimal | int:
    message = "--eval-size requires a ratio between 0 and 1 or a nonnegative integer row count."
    literal = value.strip()
    if not _DECIMAL_NUMBER.fullmatch(literal):
        raise ValueError(message)
    coefficient, scientific, exponent = literal.lower().partition("e")
    if scientific:
        # Bound the exponent before Decimal combines it with the coefficient.
        # Beyond this bound, every nonzero value rounds to zero rows or caps at sys.maxsize.
        limit = len(coefficient) + len(str(sys.maxsize)) + 1
        bounded = int(max(-limit, min(limit, Decimal(exponent))))
        exact = Decimal(f"{coefficient}e{bounded}")
    else:
        exact = Decimal(coefficient)

    if exact.is_finite() and exact >= 0:
        # A plain 1 is a row count. Decimal and exponent spellings up to 1 are ratios.
        plain_count = not scientific and "." not in coefficient
        if not plain_count and exact <= 1:
            return exact
        if exact == exact.to_integral_value():
            # Cap before conversion so a large exponent never expands into an integer.
            return int(min(exact, sys.maxsize))
    raise ValueError(message)


def _float_from_shortest_spelling(ratio: Decimal) -> float | None:
    """Return binary64 when *ratio* equals that value's shortest decimal spelling."""
    # float(Decimal) must not follow the caller's precision or traps.
    with localcontext(Context(traps=[])):
        try:
            binary = float(ratio)
        except (OverflowError, ValueError):
            return None
    if not 0.0 <= binary <= 1.0 or Decimal(str(binary)) != ratio:
        return None
    return binary


def _round_eval_ratio(ratio: Decimal, rows: int) -> int:
    # Tiny exponents cannot yield half a row. Skip constructing their denominators.
    if ratio.is_zero() or ratio.adjusted() < -len(str(rows)) - 1:
        return 0
    # Match split(eval_size=float). The decimal value of a float's shortest
    # spelling can land on a half-row tie that the exact binary product does not.
    binary = _float_from_shortest_spelling(ratio)
    product = Fraction(binary) if binary is not None else Fraction(ratio)
    return round(rows * product)


@app.command()
def split(
    input: str = typer.Option(..., "--input", "-i", help="Path to input dataset (CSV, JSONL, or JSON)."),
    eval_size: str = typer.Option(
        "0.2", "--eval-size", help="Evaluation ratio (e.g. 1.0) or integer row count (e.g. 1)."
    ),
    output_train: str | None = typer.Option(
        None, "--output-train", help="Path to write train split (.csv, .jsonl, or .json)."
    ),
    output_eval: str | None = typer.Option(
        None, "--output-eval", help="Path to write eval split (.csv, .jsonl, or .json)."
    ),
    methods: str = typer.Option(
        "exact,fuzzy",
        "--methods",
        "-m",
        help="Comma-separated detection methods: exact, ngram, fuzzy, semantic.",
    ),
    threshold: str | None = typer.Option(
        None, "--threshold", help="Similarity threshold (0-1, default: 0.85)."
    ),
    column: str = typer.Option("text", "--column", "-c", help="Name of the text column."),
    seed: int = typer.Option(42, "--seed", "-s", help="Random seed for reproducible shuffling."),
    move_to: str = typer.Option(
        "train", "--move-to", help="Action for contaminated candidates: 'train' or 'drop'."
    ),
    no_progress: bool = typer.Option(False, "--no-progress", help="Disable progress bars."),
) -> None:
    """Create a train/eval split and remove overlap found by the selected methods."""
    from verascan.core import _validate_methods
    from verascan.loaders import load_eval_payload
    from verascan.split import _split_loaded

    try:
        method_list = _validate_methods([m.strip() for m in methods.split(",") if m.strip()])
        cutoff = _parse_threshold(threshold, method_list)
        validate_output_paths(
            (input,), {"--output-train": output_train, "--output-eval": output_eval}
        )
        parsed_eval_size = _parse_eval_size(eval_size)
        payload = load_eval_payload(input, column=column)
        if isinstance(parsed_eval_size, Decimal):
            parsed_eval_size = _round_eval_ratio(parsed_eval_size, len(payload.texts))
        _, _, summary = _split_loaded(
            payload,
            eval_size=parsed_eval_size,
            methods=method_list,
            threshold=cutoff,
            column=column,
            seed=seed,
            move_to=move_to,
            output_train=output_train,
            output_eval=output_eval,
            show_progress=not no_progress,
        )
    except _USER_ERRORS as exc:
        _fail(exc)

    typer.echo(summary.summary())
    if output_train:
        typer.echo(f"  Train set written to: {output_train}")
    if output_eval:
        typer.echo(f"  Eval set written to : {output_eval}")


@app.command()
def audit(
    train: str = typer.Option(..., "--train", "-t", help="Path to training data (CSV, JSONL, or JSON)."),
    benchmarks: str = typer.Option(
        "mmlu,gsm8k,humaneval",
        "--benchmarks",
        "-b",
        help="Comma-separated benchmark presets: mmlu, gsm8k, humaneval.",
    ),
    methods: str = typer.Option(
        "exact,fuzzy",
        "--methods",
        "-m",
        help="Comma-separated detection methods: exact, ngram, fuzzy, semantic.",
    ),
    threshold: str | None = typer.Option(
        None, "--threshold", help="Similarity threshold (0-1, default: 0.85)."
    ),
    column: str = typer.Option(
        "text", "--column", "-c", help="Name of the text column in train data."
    ),
    fail_above: str = typer.Option(
        "1.0",
        "--fail-above",
        help="Exit with code 1 if contamination rate exceeds this (useful for CI).",
    ),
    output: str | None = typer.Option(
        None,
        "--output",
        "-o",
        help="Write report to this path (.pdf, .json, or secondary .html).",
    ),
    output_json: str | None = typer.Option(
        None,
        "--output-json",
        help="Write a machine-readable JSON report to a .json path.",
    ),
    synthetic: bool = typer.Option(
        False,
        "--synthetic",
        help="Use small synthetic stand-ins for testing (no Hugging Face download).",
    ),
    split: str | None = typer.Option(
        None,
        "--split",
        help="Hugging Face split or slice. Names starting with 'train' apply to training data; other names apply to benchmarks.",
    ),
    train_split: str | None = typer.Option(
        None,
        "--train-split",
        help="Explicit training dataset split (default: train[:2000]).",
    ),
    benchmark_split: str = typer.Option(
        "test", "--benchmark-split", help="Explicit split for benchmark datasets."
    ),
    config: str | None = typer.Option(
        None,
        "--config",
        help="Hugging Face dataset configuration name for train data.",
    ),
    no_progress: bool = typer.Option(False, "--no-progress", help="Disable progress bars."),
) -> None:
    """Audit a training dataset against popular public evaluation benchmarks."""
    from verascan.audit import audit as run_audit

    benchmark_list = [b.strip() for b in benchmarks.split(",") if b.strip()]
    method_list = [m.strip() for m in methods.split(",") if m.strip()]

    try:
        gate, extreme_percent = _parse_fail_above(fail_above)
        cutoff = _parse_threshold(threshold, method_list)
        validate_output_paths((train,), {"--output": output, "--output-json": output_json})
        if output:
            _require_report_suffix(output)
        _require_json_sidecar_suffix(output_json)
        report = run_audit(
            train=train,
            benchmarks=benchmark_list,
            methods=method_list,
            threshold=cutoff,
            column=column,
            split=split,
            train_split=train_split,
            benchmark_split=benchmark_split,
            config=config,
            synthetic=synthetic,
            show_progress=not no_progress,
        )
        if output:
            _write_report(report, output)
        if output_json:
            _write_json_sidecar(report, output_json)
        typer.echo(report.summary())
    except _USER_ERRORS as exc:
        _fail(exc)

    _fail_gate(report, gate, extreme_percent)
