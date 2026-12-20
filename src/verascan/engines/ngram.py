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
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterator
from fractions import Fraction
from functools import cached_property, lru_cache
from numbers import Integral

import numpy as np
from tqdm import tqdm

from verascan.normalize import (
    FoldLayout,
    aligned_readings,
    fold_layout,
    fold_parts,
    match_keys,
    numeric_token,
)
from verascan.report import MatchRecord

_DEFAULT_N = 13
_DEFAULT_MAX_COUNT = 10
_DROP_ASCII_PUNCT = str.maketrans("", "", string.punctuation)


def _is_punctuation(char: str) -> bool:
    return char in string.punctuation or (
        not char.isascii() and unicodedata.category(char).startswith("P")
    )


def _strip_punctuation(word: str) -> str:
    if number := numeric_token(word):
        return number
    if word.isascii():
        return word.strip(string.punctuation)
    start, end = 0, len(word)
    while start < end and _is_punctuation(word[start]):
        start += 1
    while end > start and _is_punctuation(word[end - 1]):
        end -= 1
    return word[start:end]


def _clean_text(text: str) -> str:
    """Fold confusables and invisible characters, then strip punctuation.

    The delete reading and the space reading are equal when *text* has no
    soft characters. Callers that need both readings use :func:`_gram_readings`.
    """
    deleted, _spaced = match_keys(text)
    return " ".join(_reading_words(deleted))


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
    stored = float(round(Fraction(overlap, total), 4))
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
    return [word for word in map(_strip_punctuation, reading.split()) if word]


def _gram_readings(text: str, n: int) -> list[list[str]]:
    """N-grams from each distinct fold reading, preserving repeated grams."""
    return _grams_for_keys(match_keys(text), n)


def _grams_for_keys(keys: tuple[str, str], n: int) -> list[list[str]]:
    return [
        grams
        for reading in dict.fromkeys(keys)
        if (grams := _grams_from_words(_reading_words(reading), n))
    ]


def _word_ngrams(text: str, n: int) -> list[str]:
    """Return ordered word *n*-grams from cleaned *text* (may be empty)."""
    readings = _gram_readings(text, n)
    return readings[0] if readings else []


def _gram_in_layout(words: list[str], layout: FoldLayout) -> bool:
    """Check whether the row can emit these words consecutively.

    A hard gap can split words, and a soft gap can split them or disappear.
    Edge punctuation and standalone punctuation tokens are discarded,
    just as they are in the global readings.
    """
    chars, gaps = layout

    def has_boundary(index: int) -> bool:
        return any(gaps[index])

    first = words[0]
    start = chars.find(first)
    while start >= 0:
        left = start
        while left > 0 and not has_boundary(left) and _is_punctuation(chars[left - 1]):
            left -= 1
        if left == 0 or has_boundary(left):
            cursor = start
            for index, word in enumerate(words):
                end = cursor + len(word)
                if not chars.startswith(word, cursor) or any(
                    hard for hard, _ in gaps[cursor + 1 : end]
                ):
                    break
                # Numeric affixes belong to the gram when attached directly.
                # A hard or chosen soft boundary leaves standalone punctuation.
                left_edge, last = cursor, end
                while (
                    left_edge > 0
                    and not has_boundary(left_edge)
                    and _is_punctuation(chars[left_edge - 1])
                ):
                    left_edge -= 1
                while last < len(chars) and not has_boundary(last) and _is_punctuation(chars[last]):
                    last += 1
                if (number := numeric_token(chars[left_edge:last])) and number != word:
                    break
                cursor = end
                boundary = has_boundary(cursor)
                next_word = words[index + 1] if index + 1 < len(words) else None
                while cursor < len(chars) and _is_punctuation(chars[cursor]):
                    # A sign or decimal point can start the next numeric word.
                    if boundary and next_word is not None and chars.startswith(next_word, cursor):
                        break
                    cursor += 1
                    boundary |= has_boundary(cursor)
                if cursor < len(chars) and not boundary:
                    break
            else:
                return True
        start = chars.find(first, start + 1)
    return False


class _NgramIndex:
    """Index the global readings and check mixed training readings on demand."""

    def __init__(self, texts: list[str], n: int, show_progress: bool) -> None:
        self.n = n
        self.parts = [
            fold_parts(text)
            for text in tqdm(texts, desc="N-gram train", disable=not show_progress, leave=False)
        ]
        self.global_rows: dict[str, set[int]] = defaultdict(set)
        for index, parts in enumerate(self.parts):
            for grams in _grams_for_keys((parts.deleted, parts.spaced), n):
                for gram in set(grams):
                    self.global_rows[gram].add(index)
        self.has_soft = any(parts.has_soft for parts in self.parts)
        self.layout = lru_cache(maxsize=256)(lambda index: fold_layout(texts[index]))
        self.postings = lru_cache(maxsize=8192)(self._postings)

    def _anchors(self, skeleton: str) -> Iterator[str]:
        chars = skeleton.translate(_DROP_ASCII_PUNCT)
        if not chars.isascii():
            chars = "".join(char for char in chars if not _is_punctuation(char))
        size = min(self.n, 5)
        return (chars[i : i + size] for i in range(len(chars) - size + 1))

    @cached_property
    def _by_anchor(self) -> dict[str, set[int]]:
        # Every n-gram contains at least n characters besides punctuation.
        # These shorter anchors narrow the search without choosing any gaps.
        index: dict[str, set[int]] = defaultdict(set)
        for row, parts in enumerate(self.parts):
            for anchor in set(self._anchors(parts.skeleton)):
                index[anchor].add(row)
        return index

    def _postings(self, gram: str) -> set[int]:
        rows = self.global_rows.get(gram, set())
        if not self.has_soft:
            return rows
        decomposed = unicodedata.normalize("NFD", gram)
        anchors = self._anchors(decomposed.replace(" ", ""))
        candidates = min((self._by_anchor.get(anchor, set()) for anchor in anchors), key=len)
        words = decomposed.split()
        return rows | {
            index
            for index in candidates - rows
            if self.parts[index].has_soft and _gram_in_layout(words, self.layout(index))
        }

    def readings(self, text: str) -> Iterator[tuple[int | None, list[str]]]:
        parts = fold_parts(text)
        keys = (parts.deleted, parts.spaced)
        for grams in _grams_for_keys(keys, self.n):
            yield None, grams
        if not parts.has_soft or not self.parts:
            return
        candidates: set[int] = set()
        for anchor in set(self._anchors(parts.skeleton)):
            candidates.update(self._by_anchor.get(anchor, ()))
        layout = fold_layout(text)
        for index in sorted(candidates):
            readings = {right for _, right in aligned_readings(self.layout(index), layout)}
            for reading in sorted(readings.difference(keys)):
                grams = _grams_from_words(_reading_words(reading), self.n)
                if grams:
                    yield index, grams


def _capped_eval_indexes(
    train_texts: list[str], eval_texts: list[str], n: int, max_count: int
) -> set[int]:
    if len(train_texts) < max_count:
        return set()
    index = _NgramIndex(train_texts, n, show_progress=False)
    flagged: set[int] = set()
    for eval_idx, text in enumerate(eval_texts):
        for train_idx, grams in index.readings(text):
            if any(
                len(rows := index.postings(gram)) >= max_count
                and (train_idx is None or train_idx in rows)
                for gram in set(grams)
            ):
                flagged.add(eval_idx)
                break
    return flagged


def _validate_ngram_parameters(n: int, max_count: int) -> tuple[int, int]:
    if isinstance(n, (bool, np.bool_, np.timedelta64)) or not isinstance(n, Integral):
        raise TypeError("n must be an integer.")
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    if isinstance(max_count, (bool, np.bool_, np.timedelta64)) or not isinstance(max_count, Integral):
        raise TypeError("max_count must be an integer.")
    if max_count < 1:
        raise ValueError(f"max_count must be >= 1, got {max_count}")
    return int(n), int(max_count)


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
    n-gram windows that also appear in that train document's retained set
    (overlap ratio in ``[0, 1]``). Each occurrence counts in this fraction.
    """
    n, max_count = _validate_ngram_parameters(n, max_count)
    if isinstance(min_collisions, (bool, np.bool_, np.timedelta64)) or not isinstance(min_collisions, Integral):
        raise TypeError("min_collisions must be an integer.")
    if min_collisions < 1:
        raise ValueError(f"min_collisions must be >= 1, got {min_collisions}")
    min_collisions = int(min_collisions)

    if not eval_texts or len(train_texts) == 0 or max_count == 1:
        return []
    index = _NgramIndex(train_texts, n, show_progress)
    matches: list[MatchRecord] = []
    for eval_idx, eval_text in enumerate(
        tqdm(eval_texts, desc="N-gram scan", disable=not show_progress, leave=False)
    ):
        best: dict[int, float] = {}
        for restricted_row, grams in index.readings(eval_text):
            overlap: Counter[int] = Counter()
            counts = Counter(grams)
            for gram, occurrences in counts.items():
                rows = index.postings(gram)
                if len(rows) >= max_count:
                    continue
                if restricted_row is not None:
                    rows = {restricted_row} if restricted_row in rows else set()
                for train_idx in rows:
                    overlap[train_idx] += occurrences
            for train_idx, count in overlap.items():
                if count >= min_collisions:
                    score = _stored_overlap(count, len(grams))
                    best[train_idx] = max(best.get(train_idx, 0.0), score)

        for train_idx, score in sorted(best.items()):
            matches.append(
                MatchRecord(
                    eval_index=eval_idx,
                    train_index=train_idx,
                    eval_text=eval_text,
                    train_text=train_texts[train_idx],
                    score=score,
                    method="ngram",
                )
            )
    return matches
