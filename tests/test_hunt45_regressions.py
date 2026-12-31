"""Regression coverage for the VeraScan 0.7.36 hunt45 findings.

More marks that NFKC leaves in place hid a copy from the default scan. Each
is the missing partner of a mark already folded: the mathematical double
angle brackets ``⟪⟫`` (beside ``⟨⟩`` and ``《》``), the caret ``‸`` and
caret insertion point ``⁁`` (beside ``ˆ`` and ``˄``), the reversed question
mark ``⸮`` (beside ``؟``), the tortoise shell brackets ``❲❳`` ``⟬⟭`` ``⦗⦘``
(beside ``〔〕`` and ``〘〙``), and the heavy low comma quotation ornaments
``❟`` and ``❠`` (beside ``‚`` ``❛❜`` and ``„`` ``❝❞``).
"""

from __future__ import annotations

import pytest

import verascan
from verascan.engines.ngram import find_ngram_matches
from verascan.normalize import match_keys

_ROWS = {
    "<": "Check that x < y and y > z before you report the order of the three final values.",
    "^": "Compute 2^8 and then 3^4 before you report the power of the two values in the table.",
    "?": "Is it true? Is it done? Ask before you report the state of the three final values today.",
    "[": "Read items [a] and [b] before you report the list of the three final values in the table.",
    "'": "Write 'alpha' and 'beta' before you report the name of the three final values today.",
    '"': 'Write "alpha" and "beta" before you report the name of the three final values today.',
}
_VARIANTS = [
    ("<", {"<": "⟪", ">": "⟫"}, "mathematical double angle brackets"),
    ("^", {"^": "‸"}, "caret"),
    ("^", {"^": "⁁"}, "caret insertion point"),
    ("?", {"?": "⸮"}, "reversed question mark"),
    ("[", {"[": "❲", "]": "❳"}, "light tortoise shell bracket ornaments"),
    ("[", {"[": "⟬", "]": "⟭"}, "mathematical white tortoise shell brackets"),
    ("[", {"[": "⦗", "]": "⦘"}, "black tortoise shell brackets"),
    ("'", {"'": "❟"}, "heavy low single comma quotation mark ornament"),
    ('"', {'"': "❠"}, "heavy low double comma quotation mark ornament"),
]


def _swap(text: str, table: dict[str, str]) -> str:
    return text.translate(str.maketrans(table))


@pytest.mark.parametrize(("row", "table"), [v[:2] for v in _VARIANTS], ids=[v[2] for v in _VARIANTS])
def test_h45_lookalike_copy_matches_every_core_method(row, table):
    train = _ROWS[row]
    evaluation = _swap(train, table)
    assert evaluation != train
    assert match_keys(evaluation) == match_keys(train)
    report = verascan.check([train], [evaluation], show_progress=False)
    assert report.contamination_rate == 1.0
    assert [(m.method, m.score) for m in report.matches] == [("exact", 1.0)]
    assert (report.matches[0].train_text, report.matches[0].eval_text) == (train, evaluation)
    assert find_ngram_matches([train], [evaluation], n=5, show_progress=False)[0].score == 1.0


def test_h45_marks_stay_distinct_from_each_other():
    assert match_keys("a⟪b") != match_keys("a⟫b")
    assert match_keys("a❲b") != match_keys("a❳b")
    assert match_keys("a❟b") != match_keys("a❠b")
    assert match_keys("a‸b") != match_keys("a?b")


def test_h45_different_words_do_not_match_exactly():
    train = _ROWS["["]
    evaluation = _swap(train, {"[": "⦗", "]": "⦘"}).replace("list", "count")
    report = verascan.check([train], [evaluation], show_progress=False)
    assert all(m.method != "exact" for m in report.matches)


@pytest.mark.parametrize(("row", "table"), [("<", {"<": "⟪", ">": "⟫"}), ("^", {"^": "‸"}), ("'", {"'": "❟"})])
def test_h45_split_keeps_variants_on_one_side(row, table):
    train = _ROWS[row]
    evaluation = _swap(train, table)
    rows = [train, evaluation, *(f"distinct filler row {i} with several more words" for i in range(8))]
    for seed in range(6):
        train_rows, eval_rows = verascan.split(rows, eval_size=0.5, seed=seed)
        assert (train in train_rows) == (evaluation in train_rows)
        assert (train in eval_rows) == (evaluation in eval_rows)
