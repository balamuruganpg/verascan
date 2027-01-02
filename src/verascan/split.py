"""Dataset splitting utility to prevent train/eval data contamination.

Creates a train/eval split by detecting overlap with the selected methods and
moving or dropping contaminated evaluation examples.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import pandas as pd

from verascan.core import _validate_methods, check
from verascan.engines.fuzzy import _validate_fuzzy_parameters
from verascan.engines.ngram import _validate_ngram_parameters
from verascan.loaders import (
    DataInput,
    LoadedEval,
    _commit_dataset_text,
    _render_dataset_rows,
    load_eval_payload,
    require_hf_dataset_name,
    validate_output_paths,
)
from verascan.report import (
    format_contamination_rate,
    matching_criteria,
    validate_report_threshold,
)


def _format_split_percentage(count: int, total: int) -> str:
    """Format one decimal place from the exact fraction of input rows."""
    whole, tenth = divmod(round(Fraction(count * 1000, total or 1)), 10)
    return f"{whole}.{tenth}%"


@dataclass(frozen=True)
class SplitResult:
    """Summary metrics of the split operation."""

    total_samples: int
    train_size: int
    eval_size: int
    moved_count: int
    methods_used: list[str]
    threshold: float
    seed: int | None
    residual_leakage: str | None = None

    @property
    def eval_ratio(self) -> float:
        if self.total_samples == 0:
            return 0.0
        return self.eval_size / self.total_samples

    def summary(self) -> str:
        """Return a summary with sizes relative to the input dataset."""
        dropped = self.total_samples - self.train_size - self.eval_size
        methods = ", ".join(self.methods_used)
        residual = (
            self.residual_leakage
            if self.residual_leakage is not None
            else f"0.0% with {methods} on retained rows"
        )
        lines = [
            "",
            "=" * 47,
            "  Verascan Split Summary",
            "=" * 47,
            f"  Total samples   : {self.total_samples:,}",
            f"  Methods         : {methods}",
            *[
                f"  {label:<16}: {value}"
                for label, value in matching_criteria(self.methods_used, self.threshold)
            ],
            f"  Seed            : {self.seed}",
            "-" * 47,
            f"  Train split     : {self.train_size:,} samples "
            f"({_format_split_percentage(self.train_size, self.total_samples)} of input)",
            f"  Eval split      : {self.eval_size:,} samples "
            f"({_format_split_percentage(self.eval_size, self.total_samples)} of input)",
            f"  Dropped rows    : {dropped:,}",
            f"  Purified leakage: {self.moved_count:,} candidate eval samples moved to train",
            f"  Residual leakage: {residual}",
            "=" * 47,
            "",
        ]
        text = "\n".join(lines)
        return text


def split(
    data: DataInput,
    *,
    eval_size: float | int = 0.2,
    methods: Sequence[str] | None = None,
    threshold: float = 0.85,
    column: str = "text",
    split: str | None = None,
    config: str | None = None,
    seed: int | None = 42,
    move_to: str = "train",
    output_train: str | None = None,
    output_eval: str | None = None,
    model_name: str = "all-MiniLM-L6-v2",
    batch_size: int = 64,
    num_perm: int = 128,
    ngram_n: int = 13,
    ngram_max_count: int = 10,
    show_progress: bool = False,
) -> tuple[Any, Any]:
    """Split *data* into train and eval sets, removing overlap detected by the selected methods.

    Parameters
    ----------
    data:
        Input dataset. Accepts a file path (CSV or JSONL), a :class:`pandas.DataFrame`,
        a ``list[str]``, or a HuggingFace Dataset / dataset name.
    eval_size:
        Target evaluation ratio as a float between 0.0 and 1.0 (e.g. 0.2 for 20%),
        or an absolute number of evaluation rows as an integer.
    methods:
        Detection methods to run during leak verification. Defaults to ``["exact", "fuzzy"]``.
        Include ``"semantic"`` for embedding-based checks (requires ``verascan[semantic]``).
    threshold:
        Similarity threshold for fuzzy and semantic methods (0 – 1).
    column:
        Name of the text column to evaluate.
    split:
        Split to load when *data* is a Hugging Face dataset name (default: ``"train[:2000]"``).
    config:
        Optional dataset configuration when *data* is a Hugging Face dataset name.
    seed:
        Random seed for shuffling before partition. Set to ``None`` for non-deterministic split.
    move_to:
        Where to place candidate eval rows that are found to leak into train.
        ``"train"`` (default) moves them into the training set so no data is discarded.
        ``"drop"`` discards contaminated candidate rows completely.
    output_train:
        Optional file path to save the training split (.csv, .jsonl, or .json).
    output_eval:
        Optional file path to save the evaluation split (.csv, .jsonl, or .json).
    model_name:
        Model name for semantic embeddings (if ``"semantic"`` is in methods).
    batch_size:
        Batch size for semantic embeddings.
    num_perm:
        Number of MinHash permutations for fuzzy matching.
    ngram_n:
        Word n-gram size for matching and residual diagnostics.
    ngram_max_count:
        Training document frequency cap for n-gram matching and residual diagnostics.
    show_progress:
        Whether to display tqdm progress bars during check iterations.

    Returns
    -------
    tuple[Any, Any]
        A ``(train, eval)`` tuple. The data type matches the input:
        ``list[str]`` for string lists, or :class:`pandas.DataFrame` for
        DataFrames and tabular file paths.
    """
    methods_list = _validate_methods(methods)
    validate_output_paths((data,), {"--output-train": output_train, "--output-eval": output_eval})
    # A local or in-memory dataset would silently ignore these.
    require_hf_dataset_name("split", split, data, "data")
    require_hf_dataset_name("config", config, data, "data")
    payload = load_eval_payload(data, column=column, split=split, config=config)
    train, evaluation, _ = _split_loaded(
        payload,
        eval_size=eval_size,
        methods=methods_list,
        threshold=threshold,
        column=column,
        seed=seed,
        move_to=move_to,
        output_train=output_train,
        output_eval=output_eval,
        model_name=model_name,
        batch_size=batch_size,
        num_perm=num_perm,
        ngram_n=ngram_n,
        ngram_max_count=ngram_max_count,
        show_progress=show_progress,
    )
    return train, evaluation


def _split_loaded(
    payload: LoadedEval,
    *,
    eval_size: float | int,
    methods: list[str],
    threshold: float,
    column: str,
    seed: int | None,
    move_to: str,
    output_train: str | None,
    output_eval: str | None,
    model_name: str = "all-MiniLM-L6-v2",
    batch_size: int = 64,
    num_perm: int = 128,
    ngram_n: int = 13,
    ngram_max_count: int = 10,
    show_progress: bool = False,
) -> tuple[list[str] | pd.DataFrame, list[str] | pd.DataFrame, SplitResult]:
    if move_to not in {"train", "drop"}:
        raise ValueError(f"Unknown move_to option '{move_to}'. Valid options: 'train', 'drop'")

    # Determine initial target eval count
    n = len(payload.texts)
    if isinstance(eval_size, float):
        if not (0.0 <= eval_size <= 1.0):
            raise ValueError(f"eval_size as float must be between 0.0 and 1.0, got {eval_size}")
        # Round the exact product to avoid creating a spurious half-row tie.
        target_eval = round(n * Fraction(eval_size))
    elif isinstance(eval_size, int) and not isinstance(eval_size, bool):
        if eval_size < 0:
            raise ValueError(f"eval_size as integer cannot be negative, got {eval_size}")
        target_eval = min(eval_size, n)
    else:
        raise TypeError(f"eval_size must be float or int, got {type(eval_size).__name__}")

    # Residual diagnostics use the n-gram parameters for every method.
    ngram_n, ngram_max_count = _validate_ngram_parameters(ngram_n, ngram_max_count)
    if "fuzzy" in methods or ("ngram" in methods and "semantic" not in methods):
        # The fuzzy residual check for short rows uses these settings too.
        _validate_fuzzy_parameters(threshold, num_perm)
    if "semantic" in methods:
        from verascan.engines.semantic import _validate_semantic_parameters

        _validate_semantic_parameters(threshold, batch_size)
    if not {"ngram", "fuzzy", "semantic"}.intersection(methods):
        validate_report_threshold(threshold)

    # Generate shuffled indices
    indices = list(range(n))
    if seed is not None:
        rng = random.Random(seed)
        rng.shuffle(indices)
    else:
        random.shuffle(indices)

    # Initial candidate partition
    eval_indices = indices[:target_eval]
    train_indices = indices[target_eval:]

    all_texts = payload.texts
    moved_count = 0

    # Iteratively detect and purge leakage between candidate train and candidate eval
    while eval_indices and train_indices:
        current_train_texts = [all_texts[i] for i in train_indices]
        current_eval_texts = [all_texts[i] for i in eval_indices]

        report = check(
            current_train_texts,
            current_eval_texts,
            methods=methods,
            threshold=threshold,
            model_name=model_name,
            batch_size=batch_size,
            num_perm=num_perm,
            ngram_n=ngram_n,
            ngram_max_count=ngram_max_count,
            show_progress=show_progress,
        )

        if report.total_matches == 0:
            break

        # Collect original indices of flagged eval items
        flagged_local_indices = {m.eval_index for m in report.matches}
        flagged_original_indices = [eval_indices[idx] for idx in flagged_local_indices]
        flagged_set = set(flagged_original_indices)

        # Remove from candidate eval
        eval_indices = [idx for idx in eval_indices if idx not in flagged_set]
        if move_to == "train":
            # Add to train so data is preserved without any eval leakage
            train_indices.extend(flagged_original_indices)
            moved_count += len(flagged_original_indices)

    residual_leakage = _ngram_blind_residual(
        all_texts,
        train_indices,
        eval_indices,
        methods,
        ngram_n,
        ngram_max_count,
        threshold,
        num_perm,
    )

    exports = [(output_train, train_indices), (output_eval, eval_indices)]
    # Render every destination before opening one, and before materializing the
    # returned frames. A bad JSON value must not commit one file or surface as
    # an unrelated conversion error.
    pending: list[tuple[str, str]] = []
    for output, indices in exports:
        if output:
            pending.append((output, _render_dataset_rows(payload, indices, output, column=column)))
    train_data = payload.take(train_indices)
    eval_data = payload.take(eval_indices)
    for output, _ in pending:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
    for output, text in pending:
        _commit_dataset_text(output, text)

    summary = SplitResult(
        n,
        len(train_indices),
        len(eval_indices),
        moved_count,
        methods,
        threshold,
        seed,
        residual_leakage=residual_leakage,
    )
    return train_data, eval_data, summary


def _ngram_blind_residual(
    texts: list[str],
    train_indices: list[int],
    eval_indices: list[int],
    methods: list[str],
    ngram_n: int,
    ngram_max_count: int,
    threshold: float,
    num_perm: int,
) -> str | None:
    """Describe residual overlap below the word floor or above the frequency cap."""
    if not train_indices or not eval_indices:
        return None
    from verascan.engines.exact import find_exact_matches
    from verascan.engines.fuzzy import find_fuzzy_matches
    from verascan.engines.ngram import _capped_eval_indexes, _gram_readings

    train_texts = [texts[index] for index in train_indices]
    eval_texts = [texts[index] for index in eval_indices]
    capped = _capped_eval_indexes(train_texts, eval_texts, ngram_n, ngram_max_count)
    cap_reason = f"ngram dropped grams appearing in at least {ngram_max_count} training rows"
    short_reason = f"ngram cannot compare rows shorter than {ngram_n} words"

    def percent(indices: set[int]) -> str:
        return format_contamination_rate(Fraction(len(indices), len(eval_texts)))

    messages: list[str] = []
    exact_indices: set[int] = set()
    if set(methods) == {"ngram"}:
        exact = find_exact_matches(train_texts, eval_texts, show_progress=False)
        exact_indices = {match.eval_index for match in exact}
        short_exact = {
            match.eval_index
            for match in exact
            if not _gram_readings(match.train_text, ngram_n)
            or not _gram_readings(match.eval_text, ngram_n)
        }
        if short_exact:
            messages.append(f"{percent(short_exact)} verbatim overlap remains; {short_reason}")

    if capped:
        if "ngram" not in methods:
            cap_reason = (
                "retained rows share an n-gram appearing in at least "
                f"{ngram_max_count} training rows"
            )
        kind = "verbatim" if capped.issubset(exact_indices) else "n-gram"
        messages.append(f"{percent(capped)} {kind} overlap remains; {cap_reason}")

    if "ngram" in methods and not {"fuzzy", "semantic"}.intersection(methods):
        short_eval: list[int] = []
        long_eval: list[int] = []
        for index, text in enumerate(eval_texts):
            if index in exact_indices:
                continue
            group = long_eval if _gram_readings(text, ngram_n) else short_eval
            group.append(index)
        short_train = [text for text in train_texts if not _gram_readings(text, ngram_n)]
        near: set[int] = set()
        for training, indices in ((train_texts, short_eval), (short_train, long_eval)):
            if training and indices:
                fuzzy = find_fuzzy_matches(
                    training,
                    [eval_texts[i] for i in indices],
                    threshold=threshold,
                    num_perm=num_perm,
                    show_progress=False,
                )
                near.update(indices[match.eval_index] for match in fuzzy)
        if near:
            messages.append(f"{percent(near)} near-duplicate overlap remains; {short_reason}")

    return " | ".join(messages) if messages else None
