"""Regression coverage for findings X1–X15 from the VeraScan 0.6.6 hunt."""

from __future__ import annotations

import json
from math import nextafter
from pathlib import Path
from typing import Any

from typer.testing import CliRunner

from verascan import ContaminationReport, check
from verascan.cli import app
from verascan.dashboard import load_report
from verascan.dashboard_style import match_table_html
from verascan.pdf_report import _diff
from verascan.report import _word_diff_html

from .test_review5_regressions import semantic_stub as semantic_stub

_PHRASE = "amber violin meadow silver lantern river"
_TEXT = (
    "The committee published the quarterly contamination report on Tuesday "
    "after reviewing the results and updating the public records."
)


def _padding(count: int, start: int = 0) -> str:
    return " ".join(f"word{i}" for i in range(start, start + count))


def _scan(
    train: list[str], evaluation: list[str], method: str, **kwargs: Any
) -> ContaminationReport:
    return check(train, evaluation, methods=[method], show_progress=False, **kwargs)


def _scores(train: str, evaluation: str, method: str, **kwargs: Any) -> list[float]:
    return [m.score for m in _scan([train], [evaluation], method, **kwargs).matches]


def _wordpieces(text: str) -> list[str]:
    pieces = {
        "uncharacteristically": ["un", "##cha", "##rac", "##ter", "##istic", "##ally"],
        "antidisestablishmentarianism": [
            "anti",
            "##dis",
            "##est",
            "##ab",
            "##lish",
            "##ment",
            "##arian",
            "##ism",
        ],
    }
    words = text.replace("\u200b", "").replace("\u2060", "").lower().split()
    return [piece for word in words for piece in pieces.get(word, [word])]


def _split_summary(path: Path, rows: list[str], eval_size: int, seed: int) -> str:
    path.write_text("".join(json.dumps({"text": row}) + "\n" for row in rows), encoding="utf-8")
    result = CliRunner().invoke(
        app,
        [
            "split",
            "--input",
            str(path),
            "--eval-size",
            str(eval_size),
            "--methods",
            "ngram",
            "--seed",
            str(seed),
            "--no-progress",
        ],
    )
    assert result.exit_code == 0, result.output
    return result.stdout


def _short_rows() -> list[str]:
    return [" ".join([*(f"shortgram{i}" for i in range(11)), f"U{j}"]) for j in range(12)]


def _capped_rows(count: int, separator: str = " ") -> list[str]:
    prefix = separator.join(f"capword{i}" for i in range(13))
    return [prefix + " " + " ".join(f"row{j}tail{i}" for i in range(20)) for j in range(count)]


def test_x1_ignored_or_punctuation_only_word_does_not_enable_containment(
    semantic_stub: dict[str, object],
) -> None:
    semantic_stub["tokenize"] = _wordpieces
    for pad in (15, 80, 270):
        host = _padding(pad) + " uncharacteristically ."
        for query in (
            "uncharacteristically",
            "uncharacteristically \u200b",
            "uncharacteristically .",
        ):
            assert _scores(host, query, "semantic") == []
        phrase = "unique uncharacteristically"
        assert _scores(_padding(pad) + " " + phrase, phrase, "semantic") == [0.9999]


def test_x2_one_edit_uses_wordpiece_eligibility_and_tokenizer_equality(
    semantic_stub: dict[str, object],
) -> None:
    semantic_stub["tokenize"] = _wordpieces
    wordpiece_passage = "amber violin antidisestablishmentarianism"
    for pad in (40, 270):
        host = f"{_padding(pad)} {wordpiece_passage} {_padding(40, pad)}"
        assert _scores(host, wordpiece_passage, "semantic") == [0.9999]
        edited = "amber stone violin antidisestablishmentarianism"
        assert _scores(host, edited, "semantic") == [0.95]
        assert _scores(host, edited, "semantic", threshold=0.9999) == [0.9999]
        assert _scores(host, edited, "semantic", threshold=nextafter(0.9999, 1)) == []
        host = f"{_padding(pad)} {_PHRASE} {_padding(40, pad)}"
        assert _scores(host, "amber violin meadow silver lan\u2060tern stone", "semantic") == [0.95]
        for short in ("amber violin meadow silver lantern", "violin meadow silver lantern river"):
            assert _scores(host, short, "semantic") == []


def test_x3_valid_split_cover_is_independent_of_training_row_order(
    semantic_stub: dict[str, object],
) -> None:
    right = f"meadow silver lantern river {_padding(20, 20)}"
    both = (
        f"{_padding(20, 40)} amber violin interruption obstacle filler "
        f"meadow silver lantern river {_padding(20, 60)}"
    )
    expected = {right: 0.90, both: 0.90}
    for train in ([right, both], [both, right]):
        hits = _scan(train, [_PHRASE], "semantic").matches
        assert {train[m.train_index]: m.score for m in hits} == expected


def test_x4_additional_lookalikes_match_in_all_lexical_engines() -> None:
    cabinet = "The marketing team kept the key records in a locked cabinet and looked back weekly."
    for source, letter, lookalike in (
        (_TEXT, "o", "\u0585"),
        (_TEXT, "n", "\u0578"),
        (_TEXT, "o", "\u1d0f"),
        (_TEXT, "c", "\u03f2"),
        (_TEXT, "c", "\u03f9"),
        (cabinet, "k", "\u03ba"),
    ):
        variant = source.replace(letter, lookalike)
        for method in ("exact", "fuzzy", "ngram"):
            assert _scores(source, variant, method) == [1.0]


def test_x5_invisible_combining_marks_can_have_both_separator_roles() -> None:
    for char in ("\u034f", "\ufe0f", "\U000e0100"):
        marked = _TEXT.replace(" ", char).replace("published", f"pub{char}lished")
        for train, evaluation in ((_TEXT, marked), (marked, _TEXT)):
            for method in ("exact", "fuzzy", "ngram"):
                assert _scores(train, evaluation, method) == [1.0]


def test_x6_accent_recomposes_after_invisible_separator_is_deleted() -> None:
    for method in ("exact", "fuzzy", "ngram"):
        for clean, marked in (("café", "cafe\u200b\u0301"), ("cafe\u200b\u0301", "café")):
            assert _scores(" ".join([clean] * 13), " ".join([marked] * 13), method) == [1.0]
    assert _word_diff_html("café", "cafe\u200b\u0301") == "café"


def test_x7_mixed_separator_resolution_survives_a_substantive_edit() -> None:
    plain = " ".join(f"sharedword{i}" for i in range(20))
    changed = plain.replace("word19", "change")
    mixed = changed.replace(" ", "\u2063").replace("shared", "sha\u2063red")
    for method, expected in (("fuzzy", [0.9375]), ("ngram", [0.875])):
        assert _scores(plain, changed, method) == expected
        assert _scores(plain, mixed, method) == expected
    assert _scores(plain, mixed, "exact") == []

    repeated = " ".join(["sharedword"] * 40)
    changed = repeated.replace("sharedword", "variant", 1)
    mixed = changed.replace(" ", "\u2063").replace("shared", "sha\u2063red")
    # Only the first of 28 evaluation windows contains the changed word.
    for method, expected in (("fuzzy", [0.6016]), ("ngram", [round(27 / 28, 4)])):
        assert _scores(repeated, changed, method, threshold=0) == expected
        assert _scores(repeated, mixed, method, threshold=0) == expected


def test_x8_mixed_ngrams_match_in_both_directions_without_a_third_row() -> None:
    plain = " ".join([*(f"left{i}" for i in range(6)), "middle", *(f"right{i}" for i in range(6))])
    mixed = plain.replace(" ", "\u200b").replace("middle", "mid\u200bdle")
    longer = plain + " extra"
    assert _scores(plain, mixed, "ngram") == [1.0]
    assert _scores(mixed, plain, "ngram") == [1.0]
    assert _scores(longer, mixed, "ngram") == [1.0]
    assert _scores(mixed, longer, "ngram") == [0.5]
    hits = _scan([longer, plain], [mixed], "ngram").matches
    assert {m.train_index: m.score for m in hits} == {0: 1.0, 1: 1.0}
    assert _scan([longer, plain], [mixed], "ngram", ngram_max_count=2).matches == []


def test_x9_punctuation_only_token_does_not_hide_short_row_residual(tmp_path: Path) -> None:
    rows = [row + " ---" for row in _short_rows()]
    summary = _split_summary(tmp_path / "punct.jsonl", rows, eval_size=5, seed=1)
    assert (
        "100.0% near-duplicate overlap remains; ngram cannot compare rows shorter than 13 words"
        in summary
    )


def test_x10_residual_checks_capped_grams_in_the_spaced_reading(tmp_path: Path) -> None:
    for separator in (" ", "\u2063"):
        summary = _split_summary(
            tmp_path / "cap.jsonl", _capped_rows(15, separator), eval_size=5, seed=1
        )
        assert (
            "100.0% n-gram overlap remains; ngram dropped grams appearing in at least 10 training rows"
            in summary
        )


def test_x11_cap_and_short_near_duplicate_residuals_are_both_reported(tmp_path: Path) -> None:
    rows = _short_rows() + _capped_rows(12)
    summary = _split_summary(tmp_path / "mixed.jsonl", rows, eval_size=4, seed=2)
    assert (
        "50.0% n-gram overlap remains; ngram dropped grams appearing in at least 10 training rows"
        in summary
    )
    assert (
        "50.0% near-duplicate overlap remains; ngram cannot compare rows shorter than 13 words"
        in summary
    )


def test_x12_review_diffs_keep_insertions_in_place() -> None:
    edited = _TEXT.replace("reviewing", "carefully reviewing")
    assert "after <ins>carefully</ins> reviewing" in _word_diff_html(_TEXT, edited)
    pdf = _diff(_TEXT, edited)
    assert pdf.index("after") < pdf.index("carefully") < pdf.index("reviewing")
    assert (
        _word_diff_html("first second third first", "first second first third first")
        == "first second <ins>first</ins> third first"
    )
    for source, variant in (
        ("ALPHA the the", "the ALPHA the EXTRA"),
        ("aa bb aa bb aa bb", "bb aa bb aa bb aa EXTRA"),
    ):
        rendered = _word_diff_html(source, variant)
        assert "<del>" not in rendered
        assert rendered.count("<ins>") == 1
        assert rendered.endswith("<ins>EXTRA</ins>")


def test_x13_review_diffs_show_the_sign_of_a_number() -> None:
    train = "I paid 25 dollars for the same small replacement part in town yesterday afternoon."
    evaluation = train.replace("25", "-25")
    assert _scores(train, evaluation, "exact") == []
    assert _scores(train, evaluation, "fuzzy") == [0.9297]
    assert "<del>25</del> <ins>-25</ins>" in _word_diff_html(train, evaluation)
    pdf = _diff(train, evaluation)
    assert "<strike>25</strike>" in pdf
    assert ">-25</font>" in pdf


def test_x14_fuzzy_report_filters_at_the_same_cutoff_as_rescan(tmp_path: Path) -> None:
    train = "The committee published the quarterly contamination report on Tuesday."
    evaluation = train.replace("Tuesday", "wednesday")
    raw = 109 / 128
    # Default check remaps the fuzzy index after exact matching, even with no exact hits.
    report = check([train], [evaluation], show_progress=False)
    assert [(m.score, m.raw_score) for m in report.matches] == [(0.8516, raw)]
    for cutoff in (raw, nextafter(raw, 1), 0.8516):
        rescanned = _scores(train, evaluation, "fuzzy", threshold=cutoff)
        assert [m.score for m in report.flagged(min_score=cutoff)] == rescanned

    path = tmp_path / "report.json"
    report.to_json(str(path))
    row = load_report(str(path))["matches"][0]
    assert row["score"] == 0.8516 and row["raw_score"] == raw


def test_x15_positive_dashboard_bar_is_never_empty() -> None:
    tokens = [f"g{i}" for i in range(262)]
    evaluation = tokens[:13] + [f"distinct{i}" for i in range(249)]
    report = _scan([" ".join(tokens)], [" ".join(evaluation)], "ngram")
    rows = [dict(row, benchmark="custom") for row in report.to_dict()["matches"]]
    assert [row["score"] for row in rows] == [0.004]
    assert 'style="width:1%"' in match_table_html(rows)
    for score, width in ((0.0, 0), (0.0049, 1), (0.005, 1), (0.9999, 99), (1.0, 100)):
        assert f'style="width:{width}%"' in match_table_html([dict(rows[0], score=score)])
