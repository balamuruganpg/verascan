"""Exact-match contamination detection via content hashing.

Uses SHA-256 hashes of normalised text for O(n+m) lookup.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict

from tqdm import tqdm

from verascan.normalize import fold_parts, format_compatible, require_unicode_text
from verascan.report import MatchRecord


def _hash(text: str) -> str:
    require_unicode_text(text)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def find_exact_matches(
    train_texts: list[str],
    eval_texts: list[str],
    *,
    show_progress: bool = True,
) -> list[MatchRecord]:
    """Return exact duplicates between *train_texts* and *eval_texts*.

    Normalisation (lowercased, whitespace-collapsed, format characters,
    exotic spaces, and confusable letters folded) is applied before
    comparison so that trivially different formatting is ignored. A
    zero-width space or unusual space is matched when it is removed, when
    it is read as a space, and when one character does both.

    Complexity: O(n + m) where n = len(train_texts), m = len(eval_texts).
    """
    # Build hash → list-of-train-indices mapping.
    train_index: dict[str, list[int]] = defaultdict(list)
    by_skeleton: dict[str, list[int]] = defaultdict(list)
    train_soft: list[bool] = []
    for idx, text in enumerate(
        tqdm(train_texts, desc="Hashing train", disable=not show_progress, leave=False)
    ):
        parts = fold_parts(text)
        train_soft.append(parts.has_soft)
        for key in dict.fromkeys((parts.deleted, parts.spaced)):
            train_index[_hash(key)].append(idx)
        by_skeleton[parts.skeleton].append(idx)

    matches: list[MatchRecord] = []
    for eval_idx, eval_text in enumerate(
        tqdm(eval_texts, desc="Exact scan", disable=not show_progress, leave=False)
    ):
        parts = fold_parts(eval_text)
        seen: set[int] = set()
        for key in dict.fromkeys((parts.deleted, parts.spaced)):
            for train_idx in train_index.get(_hash(key), ()):
                if train_idx in seen:
                    continue
                seen.add(train_idx)
                matches.append(
                    MatchRecord(
                        eval_index=eval_idx,
                        train_index=train_idx,
                        eval_text=eval_text,
                        train_text=train_texts[train_idx],
                        score=1.0,
                        method="exact",
                    )
                )
        # One format character can sit inside a word and also replace the
        # spaces. Neither global reading equals the plain text; the skeleton
        # still does, once each soft character is allowed its own choice.
        if parts.has_soft or any(
            train_soft[index] for index in by_skeleton.get(parts.skeleton, ())
        ):
            for train_idx in by_skeleton.get(parts.skeleton, ()):
                if train_idx in seen or (not parts.has_soft and not train_soft[train_idx]):
                    continue
                if not format_compatible(train_texts[train_idx], eval_text):
                    continue
                seen.add(train_idx)
                matches.append(
                    MatchRecord(
                        eval_index=eval_idx,
                        train_index=train_idx,
                        eval_text=eval_text,
                        train_text=train_texts[train_idx],
                        score=1.0,
                        method="exact",
                    )
                )

    return matches
