"""Fuzzy / near-duplicate detection via MinHash signatures (datasketch).

Uses character-level n-gram shingling. Each pair's MinHash Jaccard estimate is
compared directly. An LSH index can drop a pair whose own estimate is already
above the threshold, so it is not used to decide membership.
"""

from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
from itertools import product
from numbers import Integral

import numpy as np
from datasketch import MinHash
from numpy.typing import NDArray
from tqdm import tqdm

from verascan.normalize import (
    FoldLayout,
    FoldParts,
    aligned_readings,
    fold_layout,
    fold_parts,
    require_unicode_text,
    space_identifier_separators,
)
from verascan.report import (
    MatchRecord,
    binary64_cutoff,
    stored_similarity,
    validate_similarity_threshold,
)

_SHINGLE_SIZE = 5  # character n-gram length


def _shingle(text: str, k: int = _SHINGLE_SIZE) -> set[str]:
    """Return the set of character k-grams in an already folded *text*."""
    if len(text) < k:
        return {text}
    return {text[i : i + k] for i in range(len(text) - k + 1)}


def _signature_pair(
    parts: FoldParts, num_perm: int
) -> tuple[NDArray[np.uint64], NDArray[np.uint64]]:
    """MinHash both soft-character readings. They coincide when there are none."""
    primary = _make_minhash(_shingle(parts.deleted), num_perm).hashvalues
    if parts.deleted == parts.spaced:
        return primary, primary
    return primary, _make_minhash(_shingle(parts.spaced), num_perm).hashvalues


def _make_minhash(shingles: set[str], num_perm: int) -> MinHash:
    mh = MinHash(num_perm=num_perm)
    for s in shingles:
        require_unicode_text(s)
        mh.update(s.encode("utf-8"))
    return mh


def _validate_fuzzy_threshold(threshold: float) -> None:
    validate_similarity_threshold(threshold, "Fuzzy threshold")


def _validate_fuzzy_parameters(threshold: float, num_perm: int) -> None:
    _validate_fuzzy_threshold(threshold)
    if isinstance(num_perm, (bool, np.bool_, np.timedelta64)) or not isinstance(num_perm, Integral):
        raise TypeError("num_perm must be an integer.")
    if num_perm < 2:
        raise ValueError("Fuzzy matching requires at least two MinHash permutations.")
    if int(num_perm) > 2**32:
        raise ValueError("Fuzzy matching supports at most 4294967296 MinHash permutations.")


def find_fuzzy_matches(
    train_texts: list[str],
    eval_texts: list[str],
    *,
    threshold: float = 0.85,
    num_perm: int = 128,
    show_progress: bool = True,
) -> list[MatchRecord]:
    """Return pairs whose MinHash Jaccard estimate is at least *threshold*.

    Parameters
    ----------
    train_texts, eval_texts:
        Lists of raw text strings.
    threshold:
        Minimum estimated Jaccard similarity to report (0–1). ``0`` reports
        every pair, including estimates of zero, because zero still meets it.
    num_perm:
        Number of MinHash permutations (higher → more accurate but slower).
    show_progress:
        Show tqdm progress bars.
    """
    _validate_fuzzy_parameters(threshold, num_perm)
    if not train_texts or not eval_texts:
        return []

    # The vectorized scores are float64. Keep wider numeric cutoffs on the
    # admitting side of the comparison, including fractions and Decimals.
    comparison_threshold = binary64_cutoff(threshold)
    num_perm = int(num_perm)

    @lru_cache(maxsize=256)
    def signature(reading: str) -> NDArray[np.uint64]:
        return np.asarray(_make_minhash(_shingle(reading), num_perm).hashvalues, dtype=np.uint64)

    train_deleted: list[NDArray[np.uint64]] = []
    train_spaced: list[NDArray[np.uint64]] = []
    soft_train: list[int] = []
    train_identifiers: dict[int, NDArray[np.uint64]] = {}
    for index, text in enumerate(
        tqdm(train_texts, desc="MinHash train", disable=not show_progress, leave=False)
    ):
        parts = fold_parts(text)
        deleted, spaced = _signature_pair(parts, num_perm)
        train_deleted.append(deleted)
        train_spaced.append(spaced)
        if parts.has_soft:
            soft_train.append(index)
        identifier = space_identifier_separators(parts.spaced)
        if identifier != parts.spaced:
            train_identifiers[index] = signature(identifier)
    signatures = np.stack(train_deleted)
    spaced_signatures = np.stack(train_spaced)

    @lru_cache(maxsize=256)
    def layouts(text: str) -> tuple[FoldLayout, ...]:
        literal = fold_layout(text)
        if "_" in literal.skeleton:
            identifier = fold_layout(text, space_identifiers=True)
            if identifier != literal:
                return literal, identifier
        return (literal,)

    matches: list[MatchRecord] = []
    for eval_idx, eval_text in enumerate(
        tqdm(eval_texts, desc="Fuzzy scan", disable=not show_progress, leave=False)
    ):
        eval_parts = fold_parts(eval_text)
        eval_deleted, eval_spaced = _signature_pair(eval_parts, num_perm)
        deleted_counts = (signatures == eval_deleted).sum(axis=1)
        spaced_counts = (spaced_signatures == eval_spaced).sum(axis=1)
        counts = np.maximum(deleted_counts, spaced_counts)
        # Compare literal and space readings in both directions.
        identifier = space_identifier_separators(eval_parts.spaced)
        if identifier != eval_parts.spaced:
            alternate = signature(identifier)
            counts = np.maximum(counts, (spaced_signatures == alternate).sum(axis=1))
        else:
            alternate = eval_spaced
        for train_idx, train_identifier in train_identifiers.items():
            counts[train_idx] = max(
                counts[train_idx],
                (train_identifier == eval_spaced).sum(),
                (train_identifier == alternate).sum(),
            )
        candidates = range(len(train_texts)) if eval_parts.has_soft else soft_train
        for train_idx in candidates:
            if counts[train_idx] == num_perm:
                continue
            for train_layout, eval_layout in product(
                layouts(train_texts[train_idx]), layouts(eval_text)
            ):
                for left, right in aligned_readings(train_layout, eval_layout):
                    count = num_perm if left == right else (signature(left) == signature(right)).sum()
                    counts[train_idx] = max(counts[train_idx], count)
                if counts[train_idx] == num_perm:
                    break
        # Preserve the binary64 estimate for membership, while rounding the
        # stored score from the exact number of agreeing permutations.
        scores = counts / num_perm
        for train_idx in np.flatnonzero(scores >= comparison_threshold):
            # ``stored_similarity`` keeps the four-decimal score on the
            # admitting side of ``threshold``. Rounding 0.765625 down to
            # 0.7656 would hide a pair this scan just accepted.
            raw_score = float(scores[train_idx])
            admitted = stored_similarity(Fraction(int(counts[train_idx]), num_perm), comparison_threshold)
            matches.append(
                MatchRecord(
                    eval_index=eval_idx,
                    train_index=int(train_idx),
                    eval_text=eval_text,
                    train_text=train_texts[int(train_idx)],
                    score=admitted,
                    method="fuzzy",
                    raw_score=raw_score,
                )
            )

    return matches
