"""GPT-3-style word n-gram overlap contamination detection.

Implements the classic Brown et al. (2020) open-data check: lowercase and
strip punctuation, build word *n*-grams (default 13), drop grams that are
too frequent in train, and flag eval examples that share any retained gram.

Inspired by the LLMSanitize ``gpt3`` open-data method
(https://github.com/ntunlp/LLMSanitize) — reimplemented to fit Verascan's
``MatchRecord`` / progress-bar conventions.
"""

from __future__ import annotations

import string
from collections import Counter, defaultdict

from tqdm import tqdm

from verascan.normalize import fold_parts, match_keys, resolved_words
from verascan.report import MatchRecord

_DEFAULT_N = 13
_DEFAULT_MAX_COUNT = 10


def _clean_text(text: str) -> str:
    """Fold confusables and invisible characters, then strip punctuation.

    The delete reading and the space reading are equal when *text* has no
    soft characters. Callers that need both readings use :func:`_gram_readings`.
    """
    deleted, _spaced = match_keys(text)
    return " ".join(word.strip(string.punctuation) for word in deleted.split())


def _stored_overlap(overlap: int, total: int) -> float:
    """Return an overlap ratio that stays visible when the hit is real.

    Rounding to four decimals turns one shared gram in a long example into
    ``0.0`` while the row is still flagged. A positive overlap stays at least
    ``0.0001``, which is the smallest four-decimal score HTML and PDF show.
    Almost every gram of a long example must not round up to ``1.0``: a
    changed line is not a perfect overlap.
    """
    if total <= 0 or overlap <= 0:
        return 0.0
    if overlap >= total:
        return 1.0
    stored = round(overlap / total, 4)
    if stored <= 0.0:
        return 0.0001
    if stored >= 1.0:
        return 0.9999
    return stored


def _grams_from_words(words: list[str], n: int) -> list[str]:
    if len(words) < n:
        return []
    return [" ".join(words[i : i + n]) for i in range(len(words) - n + 1)]


def _reading_words(reading: str) -> list[str]:
    return [word for word in (token.strip(string.punctuation) for token in reading.split()) if word]


def _gram_readings(text: str, n: int) -> list[list[str]]:
    """N-grams from each distinct fold reading, preserving repeated grams."""
    readings: list[list[str]] = []
    seen: set[str] = set()
    for reading in match_keys(text):
        if reading in seen:
            continue
        seen.add(reading)
        grams = _grams_from_words(_reading_words(reading), n)
        if grams:
            readings.append(grams)
    return readings


def _word_ngrams(text: str, n: int) -> list[str]:
    """Return ordered word *n*-grams from cleaned *text* (may be empty)."""
    readings = _gram_readings(text, n)
    return readings[0] if readings else []


def find_ngram_matches(
    train_texts: list[str],
    eval_texts: list[str],
    *,
    n: int = _DEFAULT_N,
    max_count: int = _DEFAULT_MAX_COUNT,
    min_collisions: int = 1,
    show_progress: bool = True,
) -> list[MatchRecord]:
    """Flag eval texts that share word *n*-grams with train.

    Parameters
    ----------
    train_texts, eval_texts:
        Lists of raw text strings.
    n:
        Word n-gram size (GPT-3 default: 13).
    max_count:
        Drop training n-grams that appear in at least this many *documents*
        (too frequent / uninformative). GPT-3 / LLMSanitize default: 10.
    min_collisions:
        Minimum number of shared retained n-grams to flag a pair (default: 1).
    show_progress:
        Show tqdm progress bars.

    Scoring
    -------
    For each (eval, train) pair that shares at least *min_collisions*
    retained n-grams, ``score`` is the fraction of the eval example's
    n-grams that also appear in that train document's retained set
    (overlap ratio in ``[0, 1]``).
    """
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    if max_count < 1:
        raise ValueError(f"max_count must be >= 1, got {max_count}")
    if min_collisions < 1:
        raise ValueError(f"min_collisions must be >= 1, got {min_collisions}")

    # ngram → document frequency + list of train indices containing it
    doc_freq: Counter[str] = Counter()
    ngram_to_train: dict[str, list[int]] = defaultdict(list)
    train_ngram_sets: list[set[str]] = []
    by_skeleton: dict[str, list[int]] = defaultdict(list)
    train_soft: list[bool] = []

    for idx, text in enumerate(
        tqdm(train_texts, desc="N-gram train", disable=not show_progress, leave=False)
    ):
        grams: set[str] = set()
        for reading in _gram_readings(text, n):
            grams.update(reading)
        train_ngram_sets.append(grams)
        for gram in grams:
            doc_freq[gram] += 1
            ngram_to_train[gram].append(idx)
        parts = fold_parts(text)
        train_soft.append(parts.has_soft)
        by_skeleton[parts.skeleton].append(idx)

    # Drop too-frequent grams (keep only informative collisions).
    retained: set[str] = {g for g, c in doc_freq.items() if c < max_count}

    def _best_scores(gram_lists: list[list[str]]) -> dict[int, tuple[int, int]]:
        """Best ``(overlap, total)`` per training row across fold readings."""
        best: dict[int, tuple[int, int]] = {}
        for eval_grams in gram_lists:
            if not eval_grams:
                continue
            shared_counts: Counter[int] = Counter()
            for gram in eval_grams:
                if gram not in retained:
                    continue
                for train_idx in ngram_to_train[gram]:
                    shared_counts[train_idx] += 1
            eval_unique = set(eval_grams)
            for train_idx, collisions in shared_counts.items():
                if collisions < min_collisions:
                    continue
                train_retained = train_ngram_sets[train_idx] & retained
                overlap = len(eval_unique & train_retained)
                total = len(eval_unique)
                previous = best.get(train_idx)
                if total > 0 and (previous is None or overlap / total > previous[0] / previous[1]):
                    best[train_idx] = (overlap, total)
        return best

    matches: list[MatchRecord] = []
    for eval_idx, eval_text in enumerate(
        tqdm(eval_texts, desc="N-gram scan", disable=not show_progress, leave=False)
    ):
        gram_lists = _gram_readings(eval_text, n)
        # A copy exact already scores at 1 may only agree after each soft
        # character picks its own reading. Score that resolved word sequence
        # against the frequency cap like any other gram list.
        parts = fold_parts(eval_text)
        for train_idx in by_skeleton.get(parts.skeleton, ()):
            if not parts.has_soft and not train_soft[train_idx]:
                continue
            words = resolved_words(train_texts[train_idx], eval_text)
            if words is None:
                continue
            resolved = _grams_from_words(words, n)
            if resolved:
                gram_lists.append(resolved)
        if not gram_lists or not retained:
            continue
        for train_idx, (overlap, total) in _best_scores(gram_lists).items():
            matches.append(
                MatchRecord(
                    eval_index=eval_idx,
                    train_index=train_idx,
                    eval_text=eval_text,
                    train_text=train_texts[train_idx],
                    score=_stored_overlap(overlap, total),
                    method="ngram",
                )
            )

    return matches
