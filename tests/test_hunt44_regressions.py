"""Regression coverage for the VeraScan 0.7.35 hunt44 findings.

More marks that NFKC leaves in place hid a copy from the default scan. Each
is the missing partner of a mark already folded: the white curly brackets
``⦃⦄`` (beside ``⦅⦆`` and ``⟦⟧``), the modifier letter arrowheads ``˂˃``
(beside ``˄``), the reverse solidus operator ``⧵`` and big reverse solidus
``⧹`` (beside ``∖`` and ``⧸``), the modifier letter plus ``˖`` and minus
``˗``, and the modifier letter raised colon ``˸`` and Hebrew sof pasuq
``׃`` (beside ``꞉`` and ``։``).
"""

from __future__ import annotations

import pytest

import verascan
from verascan.engines.ngram import find_ngram_matches
from verascan.normalize import match_keys

_ROWS = {
    "{": "Set s = {a, b} and t = {c, d} before you report the union of the two final sets.",
    "<": "Check that x < y and y < z before you report the order of the three final values.",
    ">": "Check that x > y and y > z before you report the order of the three final values.",
    "\\": "Open C:\\data\\train and C:\\data\\eval before you report the size of the final folders.",
    "+": "Compute a+b and then c+d before you report the sum of the four values in the table.",
    "-": "Compute a-b and then c-d before you report the gap of the four values in the table.",
    ":": "Note: the ratio was 3:1 and the answer: four before you report the final values today.",
}
_VARIANTS = [
    ("{", {"{": "⦃", "}": "⦄"}, "white curly brackets"),
    ("<", {"<": "˂"}, "modifier letter left arrowhead"),
    (">", {">": "˃"}, "modifier letter right arrowhead"),
    ("\\", {"\\": "⧵"}, "reverse solidus operator"),
    ("\\", {"\\": "⧹"}, "big reverse solidus"),
    ("+", {"+": "˖"}, "modifier letter plus sign"),
    ("-", {"-": "˗"}, "modifier letter minus sign"),
    (":", {":": "˸"}, "modifier letter raised colon"),
    (":", {":": "׃"}, "hebrew sof pasuq"),
]


def _swap(text: str, table: dict[str, str]) -> str:
    return text.translate(str.maketrans(table))


@pytest.mark.parametrize(("row", "table"), [v[:2] for v in _VARIANTS], ids=[v[2] for v in _VARIANTS])
def test_h44_lookalike_copy_matches_every_core_method(row, table):
    train = _ROWS[row]
    evaluation = _swap(train, table)
    assert evaluation != train
    assert match_keys(evaluation) == match_keys(train)
    report = verascan.check([train], [evaluation], show_progress=False)
    assert report.contamination_rate == 1.0
    assert [(m.method, m.score) for m in report.matches] == [("exact", 1.0)]
    assert (report.matches[0].train_text, report.matches[0].eval_text) == (train, evaluation)
    assert find_ngram_matches([train], [evaluation], n=5, show_progress=False)[0].score == 1.0


def test_h44_modifier_minus_keeps_the_sign():
    assert match_keys("it was ˗25 degrees") == match_keys("it was -25 degrees")
    assert match_keys("it was ˗25 degrees") != match_keys("it was 25 degrees")
    assert match_keys("a˖b") != match_keys("a˗b")


def test_h44_different_words_do_not_match_exactly():
    train = _ROWS["{"]
    evaluation = _swap(train, {"{": "⦃", "}": "⦄"}).replace("union", "overlap")
    report = verascan.check([train], [evaluation], show_progress=False)
    assert all(m.method != "exact" for m in report.matches)


@pytest.mark.parametrize(("row", "table"), [("{", {"{": "⦃", "}": "⦄"}), ("\\", {"\\": "⧵"}), (":", {":": "׃"})])
def test_h44_split_keeps_variants_on_one_side(row, table):
    train = _ROWS[row]
    evaluation = _swap(train, table)
    rows = [train, evaluation, *(f"distinct filler row {i} with several more words" for i in range(8))]
    for seed in range(6):
        train_rows, eval_rows = verascan.split(rows, eval_size=0.5, seed=seed)
        assert (train in train_rows) == (evaluation in train_rows)
        assert (train in eval_rows) == (evaluation in eval_rows)
