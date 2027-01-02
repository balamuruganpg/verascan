"""Core orchestration — the public ``verascan.check()`` function."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

from verascan.engines.exact import find_exact_matches
from verascan.engines.fuzzy import find_fuzzy_matches
from verascan.engines.ngram import find_ngram_matches
from verascan.loaders import (
    DataInput,
    is_hf_dataset_name,
    load_eval_payload,
    load_texts,
    require_hf_dataset_name,
)
from verascan.report import (
    ContaminationReport,
    MatchRecord,
    threshold_methods,
    validate_report_threshold,
)

_VALID_METHODS = {"exact", "ngram", "fuzzy", "semantic"}
_DEFAULT_METHODS = ["exact", "fuzzy"]


def _validate_methods(methods: Sequence[str] | None) -> list[str]:
    selected = list(_DEFAULT_METHODS if methods is None else methods)
    if not selected:
        raise ValueError("At least one detection method must be specified.")
    for name in selected:
        if name not in _VALID_METHODS:
            raise ValueError(f"Unknown method '{name}'. Valid methods: {sorted(_VALID_METHODS)}")
    return list(dict.fromkeys(selected))


def check(
    train: DataInput,
    eval: DataInput,
    *,
    methods: Sequence[str] | None = None,
    threshold: float = 0.85,
    column: str = "text",
    eval_column: str | None = None,
    train_split: str | None = None,
    eval_split: str | None = None,
    config: str | None = None,
    train_config: str | None = None,
    eval_config: str | None = None,
    split: str | None = None,
    model_name: str = "all-MiniLM-L6-v2",
    batch_size: int = 64,
    num_perm: int = 128,
    ngram_n: int = 13,
    ngram_max_count: int = 10,
    show_progress: bool = True,
) -> ContaminationReport:
    """Scan *eval* for contamination against *train*.

    Parameters
    ----------
    train, eval:
        Training / evaluation data. Accepts a file path (CSV / JSONL / JSON),
        a :class:`pandas.DataFrame`, a ``list[str]``, or a HuggingFace Dataset / dataset name.
    methods:
        Detection methods to run. Defaults to ``["exact", "fuzzy"]``.
        Add ``"ngram"`` for GPT-3-style 13-gram word overlap, or ``"semantic"``
        for embedding-based matching (requires ``verascan[semantic]``).
    threshold:
        Finite numeric threshold, restricted to 0 – 1 for fuzzy and semantic methods.
    column:
        Column name to extract text from (when inputs are DataFrames/CSVs/JSONL/Datasets).
    eval_column:
        Evaluation text column when it differs from *column*. Audit uses this so
        the training column does not replace other benchmark fields.
    train_split:
        Split to load when *train* is a Hugging Face dataset name (default: ``"train[:2000]"``).
    eval_split:
        Split to load when *eval* is a Hugging Face dataset name (default: ``"test"``).
    config:
        Hugging Face dataset configuration name applied to *train* and *eval*.
    train_config:
        Specific Hugging Face dataset configuration name for *train*.
    eval_config:
        Specific Hugging Face dataset configuration name for *eval*.
    split:
        Convenience alias for *train_split*.
    model_name:
        HuggingFace model name for semantic embeddings (default: ``"all-MiniLM-L6-v2"``).
    batch_size:
        Batch size for semantic embedding computation.
    num_perm:
        Number of MinHash permutations for fuzzy matching.
    ngram_n:
        Word n-gram size for the ``ngram`` method (GPT-3 default: 13).
    ngram_max_count:
        Drop training n-grams seen in at least this many documents
        (too frequent). Default: 10.
    show_progress:
        Whether to display tqdm progress bars.

    Returns
    -------
    ContaminationReport
    """
    methods_list = _validate_methods(methods)
    if not threshold_methods(methods_list):
        validate_report_threshold(threshold)

    # 1. Load texts (retain original eval rows for cleaned-eval export)
    effective_train_split = train_split if train_split is not None else split
    effective_train_config = train_config if train_config is not None else config
    effective_eval_config = eval_config if eval_config is not None else config

    # Local files and in-memory data never read a split or config. Fail
    # before loading instead of scanning rows the caller meant to exclude.
    train_option = "train_split" if train_split is not None else "split"
    require_hf_dataset_name(train_option, effective_train_split, train, "train")
    require_hf_dataset_name("eval_split", eval_split, eval, "eval")
    require_hf_dataset_name("train_config", train_config, train, "train")
    require_hf_dataset_name("eval_config", eval_config, eval, "eval")
    if config is not None and not (
        (train_config is None and is_hf_dataset_name(train))
        or (eval_config is None and is_hf_dataset_name(eval))
    ):
        raise ValueError("config requires a Hugging Face dataset name for train or eval.")

    text_column = column if eval_column is None else eval_column
    train_texts = load_texts(
        train,
        column=column,
        split=effective_train_split,
        config=effective_train_config,
        default_split="train[:2000]",
    )
    eval_payload = load_eval_payload(
        eval,
        column=text_column,
        split=eval_split,
        config=effective_eval_config,
        default_split="test",
    )
    eval_texts = eval_payload.texts

    all_matches: list[MatchRecord] = []

    # --- exact ----------------------------------------------------------- #
    if "exact" in methods_list:
        exact_matches = find_exact_matches(train_texts, eval_texts, show_progress=show_progress)
        all_matches.extend(exact_matches)

    # --- ngram ----------------------------------------------------------- #
    if "ngram" in methods_list:
        matched_eval_ng = {match.eval_index for match in all_matches}
        ngram_eval_texts = [t for i, t in enumerate(eval_texts) if i not in matched_eval_ng]
        idx_map_ng = [i for i in range(len(eval_texts)) if i not in matched_eval_ng]

        ngram_matches = find_ngram_matches(
            train_texts,
            ngram_eval_texts,
            n=ngram_n,
            max_count=ngram_max_count,
            show_progress=show_progress,
        )
        for match in ngram_matches:
            all_matches.append(
                MatchRecord(
                    eval_index=idx_map_ng[match.eval_index],
                    train_index=match.train_index,
                    eval_text=match.eval_text,
                    train_text=match.train_text,
                    score=match.score,
                    method=match.method,
                )
            )

    # --- fuzzy ----------------------------------------------------------- #
    if "fuzzy" in methods_list:
        # Exclude already-matched eval indices to avoid double-counting.
        matched_eval = {match.eval_index for match in all_matches}
        fuzzy_eval_texts = [t for i, t in enumerate(eval_texts) if i not in matched_eval]
        idx_map = [i for i in range(len(eval_texts)) if i not in matched_eval]

        fuzzy_matches = find_fuzzy_matches(
            train_texts,
            fuzzy_eval_texts,
            threshold=threshold,
            num_perm=num_perm,
            show_progress=show_progress,
        )
        # Remap eval_index back to original positions.
        for match in fuzzy_matches:
            all_matches.append(replace(match, eval_index=idx_map[match.eval_index]))

    # --- semantic -------------------------------------------------------- #
    if "semantic" in methods_list:
        from verascan.engines.semantic import find_semantic_matches

        # Exclude already-matched eval indices.
        matched_eval_sem = {match.eval_index for match in all_matches}
        sem_eval_texts = [t for i, t in enumerate(eval_texts) if i not in matched_eval_sem]
        idx_map_sem = [i for i in range(len(eval_texts)) if i not in matched_eval_sem]
        sem_matches = find_semantic_matches(
            train_texts,
            sem_eval_texts,
            threshold=threshold,
            model_name=model_name,
            batch_size=batch_size,
            show_progress=show_progress,
        )
        for match in sem_matches:
            all_matches.append(replace(match, eval_index=idx_map_sem[match.eval_index]))

    # Sort matches by eval_index, then by score descending.
    all_matches.sort(key=lambda item: (item.eval_index, -item.score))

    report = ContaminationReport(
        train_size=len(train_texts),
        eval_size=len(eval_texts),
        matches=all_matches,
        methods_used=methods_list,
        threshold=threshold,
        eval_texts=eval_texts,
        eval_records=eval_payload.records,
        eval_columns=eval_payload.columns,
        eval_column=text_column,
    )
    report._eval_frame = eval_payload.frame
    return report
