"""Regression coverage for the VeraScan 0.7.34 hunt43 findings.

More marks that NFKC leaves in place hid a copy from every core method: the
Arabic question mark for ``?``, the Arabic decimal and thousands separators
for ``.`` and ``,`` (so ``٣٫١٤`` still differed from ``3.14`` after digit
folding), the Arabic five pointed star for ``*``, and the modifier letter
circumflex / up arrowhead for ``^`` (``ˆ`` is cp1252 byte 0x88).
"""

from __future__ import annotations

import pytest

import verascan
from verascan.engines.ngram import find_ngram_matches
from verascan.normalize import match_keys

_ROWS = {
    "?": "Is it true? Can we check? Why did the long run fail again in the final report?",
    ".": "The value of pi is 3.14 and e is 2.71 in the table of the final report today.",
    ",": "The population was 1,250,000 and then 2,500,000 in the census of the region today.",
    "*": "See note* and note** in the appendix before you report the product of the values.",
    "^": "Compute 2^8 and then 3^4 before you report the power of the four values today.",
}
_VARIANTS = [
    ("?", "؟", "arabic question mark"),
    (".", "٫", "arabic decimal separator"),
    (",", "٬", "arabic thousands separator"),
    ("*", "٭", "arabic five pointed star"),
    ("^", "ˆ", "modifier letter circumflex"),
    ("^", "˄", "modifier letter up arrowhead"),
]


@pytest.mark.parametrize(("mark", "variant"), [v[:2] for v in _VARIANTS], ids=[v[2] for v in _VARIANTS])
def test_h43_lookalike_copy_matches_every_core_method(mark, variant):
    train = _ROWS[mark]
    evaluation = train.replace(mark, variant)
    assert evaluation != train
    assert match_keys(evaluation) == match_keys(train)
    report = verascan.check([train], [evaluation], show_progress=False)
    assert report.contamination_rate == 1.0
    assert [(m.method, m.score) for m in report.matches] == [("exact", 1.0)]
    assert (report.matches[0].train_text, report.matches[0].eval_text) == (train, evaluation)
    assert find_ngram_matches([train], [evaluation], n=5, show_progress=False)[0].score == 1.0


def test_h43_arabic_indic_number_with_arabic_separators_matches_ascii():
    train = _ROWS["."]
    evaluation = train.replace("3.14", "٣٫١٤").replace("2.71", "٢٫٧١")
    assert match_keys(evaluation) == match_keys(train)
    report = verascan.check([train], [evaluation], show_progress=False)
    assert [(m.method, m.score) for m in report.matches] == [("exact", 1.0)]
    big = "The population was 1,250,000 in the census of the region in the final report."
    arabic = big.replace("1,250,000", "١٬٢٥٠٬٠٠٠")
    assert match_keys(arabic) == match_keys(big)


def test_h43_decimal_and_thousands_separators_stay_distinct():
    # The decimal separator folds to ".", the thousands separator to ",":
    # they must not merge with each other or with a different number.
    assert match_keys("pi is 3٫14") != match_keys("pi is 3,14")
    assert match_keys("pi is 3٬14") != match_keys("pi is 3.14")
    train = _ROWS["."]
    evaluation = train.replace(".", "٫").replace("3٫14", "3٫15")
    report = verascan.check([train], [evaluation], show_progress=False)
    assert all(m.method != "exact" for m in report.matches)


@pytest.mark.parametrize("mark", ["?", ".", "^"])
def test_h43_split_keeps_variants_on_one_side(mark):
    variant = {"?": "؟", ".": "٫", "^": "ˆ"}[mark]
    train = _ROWS[mark]
    evaluation = train.replace(mark, variant)
    rows = [train, evaluation, *(f"distinct filler row {i} with several more words" for i in range(8))]
    for seed in range(6):
        train_rows, eval_rows = verascan.split(rows, eval_size=0.5, seed=seed)
        assert (train in train_rows) == (evaluation in train_rows)
        assert (train in eval_rows) == (evaluation in eval_rows)
