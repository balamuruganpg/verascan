"""Regression coverage for the VeraScan 0.7.33 hunt42 findings.

Punctuation lookalikes that NFKC leaves in place hid a copy from every core
method: the minus sign and hyphen bullet for ``-``, the Armenian full stop,
ratio and modifier-letter colon for ``:``, the asterisk operator and low
asterisk for ``*``, the tilde operator, wave dash and swung dash for ``~``,
Hebrew geresh / gershayim and the Armenian apostrophe for quotes, and the set
minus for ``\\``.
"""

from __future__ import annotations

import pytest

import verascan
from verascan.engines.ngram import find_ngram_matches
from verascan.normalize import comparison_token, match_keys

_ROWS = {
    "-": "The overnight low fell to -5 degrees and then -12 degrees on the plateau before dawn.",
    ":": "Note: the ratio was 3:1 and the answer: forty two in the final report.",
    "*": "Compute a*b and then c*d before you report the product of the four values.",
    "~": "Assume x~N(0,1) and y~N(0,1) are independent draws for the whole question.",
    "'": "He didn't know and she wasn't sure what the committee's answer would be today.",
    '"': 'He said "yes" and then "no" before the committee closed the long session today.',
    "\\": "Open C:\\data\\train and C:\\data\\eval before you run the whole scan again.",
}
_VARIANTS = [
    ("-", "\u2212", "minus sign"),
    ("-", "\u2043", "hyphen bullet"),
    (":", "\u0589", "armenian full stop"),
    (":", "\u2236", "ratio"),
    (":", "\ua789", "modifier letter colon"),
    ("*", "\u2217", "asterisk operator"),
    ("*", "\u204e", "low asterisk"),
    ("~", "\u223c", "tilde operator"),
    ("~", "\u301c", "wave dash"),
    ("~", "\u2053", "swung dash"),
    ("'", "\u05f3", "hebrew geresh"),
    ("'", "\u055a", "armenian apostrophe"),
    ('"', "\u05f4", "hebrew gershayim"),
    ("\\", "\u2216", "set minus"),
]


@pytest.mark.parametrize(("mark", "variant"), [v[:2] for v in _VARIANTS], ids=[v[2] for v in _VARIANTS])
def test_h42_punctuation_lookalike_copy_matches_every_core_method(mark, variant):
    train = _ROWS[mark]
    evaluation = train.replace(mark, variant)
    assert evaluation != train
    assert match_keys(evaluation) == match_keys(train)
    report = verascan.check([train], [evaluation], show_progress=False)
    assert report.contamination_rate == 1.0
    assert [(m.method, m.score) for m in report.matches] == [("exact", 1.0)]
    # Match records keep the source text, not the folded key.
    assert (report.matches[0].train_text, report.matches[0].eval_text) == (train, evaluation)
    assert find_ngram_matches([train], [evaluation], n=5, show_progress=False)[0].score == 1.0


def test_h42_minus_sign_number_keeps_its_sign():
    assert comparison_token("−25") == comparison_token("-25") == "-25"
    assert comparison_token("−25") != comparison_token("25")
    row = "alpha beta {} gamma delta epsilon zeta eta theta iota kappa lambda mu"
    assert find_ngram_matches([row.format("-25")], [row.format("−25")], show_progress=False)[0].score == 1.0
    assert find_ngram_matches([row.format("25")], [row.format("−25")], show_progress=False) == []


def test_h42_unrelated_rows_stay_clean():
    # Folding a mark must not merge rows whose words differ.
    train = _ROWS["~"]
    evaluation = train.replace("~", "\u223c").replace("independent", "correlated")
    report = verascan.check([train], [evaluation], show_progress=False)
    assert all(m.method != "exact" for m in report.matches)


@pytest.mark.parametrize("mark", ["-", ":", "'"])
def test_h42_split_keeps_variants_on_one_side(mark):
    variant = {"-": "\u2212", ":": "\u2236", "'": "\u05f3"}[mark]
    train = _ROWS[mark]
    evaluation = train.replace(mark, variant)
    rows = [train, evaluation, *(f"distinct filler row {i} with several more words" for i in range(8))]
    for seed in range(6):
        train_rows, eval_rows = verascan.split(rows, eval_size=0.5, seed=seed)
        assert (train in train_rows) == (evaluation in train_rows)
        assert (train in eval_rows) == (evaluation in eval_rows)
