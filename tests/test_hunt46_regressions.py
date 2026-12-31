"""Regression coverage for the VeraScan 0.7.37 hunt46 findings.

More marks hid a copy from the default scan. The spacing acute ``´`` (the
Latin-1 apostrophe in ``don´t``) and the small tilde ``˜`` (partner of
``ˆ``) are turned by NFKC into a space and a combining mark, which split
the word, so they map to ``'`` and ``~`` before NFKC. NFKC leaves the
mathematical diagonals ``⟋`` ``⟍`` (beside ``⧸`` ``⧹``), the reversed
tilde ``∽`` (beside ``∼``), and the vertical lines ``∣`` and ``│`` (and
halfwidth ``￨``, which NFKC turns into ``│``) in place.
"""

from __future__ import annotations

import pytest

import verascan
from verascan.engines.ngram import find_ngram_matches
from verascan.normalize import match_keys

_ROWS = {
    "'": "Don't stop: it's what we're told before you report the state of the three final values today.",
    "~": "Expect ~5 and ~8 before you report the rough size of the three final values in the table.",
    "/": "Divide a/b and c/d before you report the ratio of the three final values in the table.",
    "\\": "Open the dir C:\\temp\\logs before you report the path of the three final values today.",
    "|": "Pipe a | b and c | d before you report the output of the three final values today.",
}
_VARIANTS = [
    ("'", {"'": "´"}, "spacing acute accent"),
    ("~", {"~": "˜"}, "small tilde"),
    ("~", {"~": "∽"}, "reversed tilde"),
    ("/", {"/": "⟋"}, "mathematical rising diagonal"),
    ("\\", {"\\": "⟍"}, "mathematical falling diagonal"),
    ("|", {"|": "∣"}, "divides"),
    ("|", {"|": "│"}, "box drawings light vertical"),
    ("|", {"|": "￨"}, "halfwidth light vertical"),
]


def _swap(text: str, table: dict[str, str]) -> str:
    return text.translate(str.maketrans(table))


@pytest.mark.parametrize(("row", "table"), [v[:2] for v in _VARIANTS], ids=[v[2] for v in _VARIANTS])
def test_h46_lookalike_copy_matches_every_core_method(row, table):
    train = _ROWS[row]
    evaluation = _swap(train, table)
    assert evaluation != train
    assert match_keys(evaluation) == match_keys(train)
    report = verascan.check([train], [evaluation], show_progress=False)
    assert report.contamination_rate == 1.0
    assert [(m.method, m.score) for m in report.matches] == [("exact", 1.0)]
    assert (report.matches[0].train_text, report.matches[0].eval_text) == (train, evaluation)
    assert find_ngram_matches([train], [evaluation], n=5, show_progress=False)[0].score == 1.0


def test_h46_spacing_accents_no_longer_split_the_word():
    assert match_keys("don´t") == match_keys("don't")
    assert match_keys("a˜b") == match_keys("a~b")
    assert match_keys("don´t") != match_keys("don t")


def test_h46_marks_stay_distinct_from_each_other():
    assert match_keys("a⟋b") != match_keys("a⟍b")
    assert match_keys("a∣b") != match_keys("a/b")
    assert match_keys("a´b") != match_keys("a˜b")
    assert match_keys("a∽b") != match_keys("a-b")


def test_h46_different_words_do_not_match_exactly():
    train = _ROWS["'"]
    evaluation = _swap(train, {"'": "´"}).replace("state", "count")
    report = verascan.check([train], [evaluation], show_progress=False)
    assert all(m.method != "exact" for m in report.matches)


@pytest.mark.parametrize(("row", "table"), [("'", {"'": "´"}), ("~", {"~": "˜"}), ("|", {"|": "∣"})])
def test_h46_split_keeps_variants_on_one_side(row, table):
    train = _ROWS[row]
    evaluation = _swap(train, table)
    rows = [train, evaluation, *(f"distinct filler row {i} with several more words" for i in range(8))]
    for seed in range(6):
        train_rows, eval_rows = verascan.split(rows, eval_size=0.5, seed=seed)
        assert (train in train_rows) == (evaluation in train_rows)
        assert (train in eval_rows) == (evaluation in eval_rows)
