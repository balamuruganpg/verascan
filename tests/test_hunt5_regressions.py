"""Regression coverage for the VeraScan 0.6.7 containment and similarity hunt."""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path

import pytest

import verascan
from tests.test_review5_regressions import semantic_stub  # noqa: F401
from verascan.engines.exact import find_exact_matches
from verascan.engines.fuzzy import find_fuzzy_matches
from verascan.engines.ngram import find_ngram_matches
from verascan.engines.semantic import find_semantic_matches
from verascan.pdf_report import _diff
from verascan.report import ContaminationReport, MatchRecord, _word_diff_html

_PHRASE = "amber violin meadow silver lantern river"
_PAD = " ".join(f"word{i}" for i in range(40))


def _host(passage: str) -> str:
    return f"{_PAD} {passage} {_PAD}"


def _semantic(train: str, evaluation: str, threshold: float = 0.85) -> list[float]:
    return [
        m.score
        for m in find_semantic_matches(
            [train], [evaluation], threshold=threshold, show_progress=False
        )
    ]


def _line(word: str) -> str:
    return " ".join(word if i == 6 else f"w{i}" for i in range(13))


@pytest.mark.usefixtures("semantic_stub")
def test_hunt5_1_nonadjacent_word_swaps():
    for query in (
        "meadow violin amber silver lantern river",
        "river violin meadow silver lantern amber",
    ):
        assert _semantic(_host(_PHRASE), query) == [0.95]
    assert _semantic(_host(_PHRASE), _PHRASE) == [0.9999]
    assert _semantic(_host(_PHRASE), query, 1.0) == []


@pytest.mark.usefixtures("semantic_stub")
def test_hunt5_2_two_blocks_can_exchange_places():
    query = "silver lantern river amber violin meadow"
    for train in (_PHRASE, _host(_PHRASE)):
        assert _semantic(train, query) == [0.95]
    assert _semantic(_host(_PHRASE), "silver meadow river amber violin lantern") == []


@pytest.mark.usefixtures("semantic_stub")
def test_hunt5_3_wrapper_and_short_comment():
    for query in (f"({_PHRASE})", f"{_PHRASE} # note"):
        assert _semantic(_host(_PHRASE), query) == [0.95]
        assert _semantic(query, _host(_PHRASE)) == [0.95]
    short = "amber violin meadow silver lantern"
    assert _semantic(_host(short), f"({short})") == []


@pytest.mark.usefixtures("semantic_stub")
def test_hunt5_4_semantic_identifier_separator():
    joined = "compute total_value now please stop here"
    split = "compute total value now please stop here"
    assert _semantic(_host(joined), split) == [0.95]
    assert _semantic(_host(split), joined) == [0.95]
    assert (
        _semantic(
            _host("compute total_value now please stop"), "compute total value now please stop"
        )
        == []
    )


def test_hunt5_4_fuzzy_identifier_separator():
    joined = "compute total_value now please stop here"
    split = "compute total value now please stop here"
    assert find_fuzzy_matches([joined], [split], show_progress=False)[0].score >= 0.85


def test_hunt5_5_greek_capital_nu_folds_to_n():
    report = verascan.check([_line("NOTE"), _line("VOTE")], [_line("ΝOTE")], show_progress=False)
    assert [(m.train_index, m.method, m.score) for m in report.matches] == [(0, "exact", 1.0)]
    assert find_exact_matches(["V", "ν"], ["Ν"], show_progress=False) == []


@pytest.mark.parametrize(
    ("ascii_word", "variant"),
    [("don't", "don’t"), ("well-known", "well‑known"), ("well-known", "well–known")],
)
def test_hunt5_6_typographic_punctuation_in_words(ascii_word: str, variant: str):
    train, evaluation = _line(ascii_word), _line(variant)
    assert verascan.check([train], [evaluation], show_progress=False).contamination_rate == 1.0
    assert find_ngram_matches([train], [evaluation], show_progress=False)[0].score == 1.0


@pytest.mark.parametrize("suffix", ["-", "."])
def test_hunt5_7_trailing_numeric_punctuation_in_overlap_and_diffs(suffix: str):
    train = "I paid 25 dollars for the same small replacement part in town yesterday afternoon."
    evaluation = train.replace("25", "25" + suffix)
    assert all(
        m.score < 1.0 for m in find_ngram_matches([train], [evaluation], show_progress=False)
    )
    assert f"<ins>25{suffix}</ins>" in _word_diff_html(train, evaluation)
    assert f">25{suffix}</" in _diff(train, evaluation)


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ("İstanbul", unicodedata.normalize("NFD", "İstanbul")),
        ("Istanbul", unicodedata.normalize("NFD", "İstanbul")),
        ("κόσμοσ", "ΚΌΣΜΟΣ"),
        ("straße", "STRASSE"),
    ],
)
def test_hunt5_8_canonical_caseless_keys(left: str, right: str):
    for engine in (find_exact_matches, find_ngram_matches):
        assert engine([_line(left)], [_line(right)], show_progress=False)[0].score == 1.0
    assert "<del>" not in _word_diff_html(_line(left), _line(right))


@pytest.mark.usefixtures("semantic_stub")
def test_hunt5_9_repetitive_tail_preserves_split_cover():
    train = [
        "amber violin padA0 padA1 padA2 padA3 padA4 padA5",
        "meadow silver lantern river padB0 padB1 padB2 padB3 padB4 padB5",
        *([" ".join(["noise"] * 100)] * 8),
    ]
    matches = find_semantic_matches(train, [_PHRASE + " noise" * 100], show_progress=False)
    assert {m.train_index: m.score for m in matches} == {
        0: 0.9,
        1: 0.9,
        **dict.fromkeys(range(2, 10), 0.9999),
    }


def test_hunt5_10_ngram_score_counts_eval_windows():
    train = " ".join(f"s{i}" for i in range(13))
    block = " ".join(f"z{i}" for i in range(13))
    evaluation = " ".join([train] + [block] * 40)
    matches = find_ngram_matches([train], [evaluation], show_progress=False)
    assert [m.score for m in matches] == [round(1 / 521, 4)]
    assert not find_ngram_matches([train], [evaluation], min_collisions=2, show_progress=False)


@pytest.mark.parametrize(
    "engine",
    [find_exact_matches, find_fuzzy_matches, verascan.check],
)
def test_hunt5_11_library_reports_invalid_text(engine):
    with pytest.raises(ValueError, match=r"unpaired surrogate U\+D800"):
        engine(["a\ud800b"], ["a\ud800b"], show_progress=False)


@pytest.mark.parametrize("extension", ["json", "html"])
def test_hunt5_11_reports_can_export_legacy_surrogates(tmp_path: Path, extension: str):
    text = "a\ud800b"
    report = ContaminationReport(
        train_size=1,
        eval_size=1,
        matches=[MatchRecord(0, 0, text, text, 1.0, "exact")],
        methods_used=["exact"],
    )
    output = tmp_path / f"report.{extension}"
    getattr(report, f"to_{extension}")(str(output))
    rendered = output.read_text(encoding="utf-8")
    if extension == "json":
        assert json.loads(rendered)["matches"][0]["eval_text"] == text
    else:
        assert "a[U+D800 omitted]b" in rendered
