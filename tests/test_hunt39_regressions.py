"""Regression coverage for the VeraScan 0.7.30 hunt39 punctuation findings.

Grok review rounds 1, 3, 4, 6 and 7 (2026-12-29) found that typographic and
script-specific punctuation with no NFKC decomposition hid a copied row from
the default scan: double quotes and guillemets, lenticular and tortoise-shell
brackets, ornate parentheses, mathematical angle brackets, Arabic and
ideographic commas, Arabic semicolons, ideographic and Arabic full stops,
fraction slash, prime and modifier-letter apostrophes, em and figure dashes,
Hebrew maqaf, Armenian hyphen, and the Arabic percent sign.
"""

from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

import verascan
from verascan.cli import app
from verascan.engines.exact import find_exact_matches
from verascan.engines.ngram import find_ngram_matches
from verascan.normalize import comparison_token, match_keys

_QUOTED = "The committee said {0}the quarterly contamination report is now public{1} on Tuesday afternoon after the review."
_BRACKETED = "Note {0}the quarterly contamination report is now public{1} on Tuesday afternoon after review."
_CLAUSES = "The committee{0} after the independent review{0} published the quarterly contamination report on Tuesday afternoon today."
_SENTENCES = "The committee published the quarterly report{0} The independent review finished on Tuesday afternoon{0}"
_SLASH = "See train{0}eval overlap in the quarterly contamination report on Tuesday afternoon after review."
_CONTRACTION = "The committee didn{0}t publish the quarterly contamination report on Tuesday afternoon after review."
_COMPOUND = "The committee published the quarterly{0}contamination report on Tuesday{0}afternoon after the independent review."
_HYPHENS = "The well{0}known state{0}of{0}the{0}art contamination report was published on Tuesday afternoon after review."
_PERCENT = "The score was 12{0} and 18{0} on the quarterly contamination report after review on Tuesday."

# (ASCII row, variant row) pairs from the round 1-7 repros, plus siblings of
# each glyph family. Some rows are 12 words, so n-gram runs at n=5.
_PAIRS = {
    "curly double quotes": (_QUOTED.format('"', '"'), _QUOTED.format("“", "”")),
    "low-9 double quotes": (_QUOTED.format('"', '"'), _QUOTED.format("„", "“")),
    "reversed double quotes": (_QUOTED.format('"', '"'), _QUOTED.format("‟", "”")),
    "guillemets": (_QUOTED.format('"', '"'), _QUOTED.format("«", "»")),
    "cjk double prime quotes": (_QUOTED.format('"', '"'), _QUOTED.format("〝", "〞")),
    "single guillemets": (_QUOTED.format("'", "'"), _QUOTED.format("‹", "›")),
    "low-9 single quotes": (_QUOTED.format("'", "'"), _QUOTED.format("‚", "‛")),
    "lenticular brackets": (_BRACKETED.format("[", "]"), _BRACKETED.format("【", "】")),
    "tortoise shell brackets": (_BRACKETED.format("[", "]"), _BRACKETED.format("〔", "〕")),
    "white square brackets": (_BRACKETED.format("[", "]"), _BRACKETED.format("⟦", "⟧")),
    "ornate parentheses": (_BRACKETED.format("(", ")"), _BRACKETED.format("❨", "❩")),
    "flattened parentheses": (_BRACKETED.format("(", ")"), _BRACKETED.format("⟮", "⟯")),
    "ornate curly brackets": (_BRACKETED.format("{", "}"), _BRACKETED.format("❴", "❵")),
    "mathematical angles": (_BRACKETED.format("<", ">"), _BRACKETED.format("⟨", "⟩")),
    "cjk angles": (_BRACKETED.format("<", ">"), _BRACKETED.format("〈", "〉")),
    "deprecated angles": (_BRACKETED.format("<", ">"), _BRACKETED.format("〈", "〉")),
    "cjk double angles": (_BRACKETED.format("<", ">"), _BRACKETED.format("《", "》")),
    "arabic commas": (_CLAUSES.format(","), _CLAUSES.format("،")),
    "ideographic commas": (_CLAUSES.format(","), _CLAUSES.format("、")),
    "armenian commas": (_CLAUSES.format(","), _CLAUSES.format("՝")),
    "arabic semicolons": (_CLAUSES.format(";"), _CLAUSES.format("؛")),
    "ideographic full stops": (_SENTENCES.format("."), _SENTENCES.format("。")),
    "halfwidth ideographic full stops": (_SENTENCES.format("."), _SENTENCES.format("｡")),
    "arabic full stops": (_SENTENCES.format("."), _SENTENCES.format("۔")),
    "devanagari danda": (_SENTENCES.format("."), _SENTENCES.format("।")),
    "fraction slash": (_SLASH.format("/"), _SLASH.format("⁄")),
    "division slash": (_SLASH.format("/"), _SLASH.format("∕")),
    "prime apostrophe": (_CONTRACTION.format("'"), _CONTRACTION.format("′")),
    "modifier letter apostrophe": (_CONTRACTION.format("'"), _CONTRACTION.format("ʼ")),
    "turned comma apostrophe": (_CONTRACTION.format("'"), _CONTRACTION.format("ʻ")),
    "em dash": (_COMPOUND.format("-"), _COMPOUND.format("—")),
    "figure dash": (_COMPOUND.format("-"), _COMPOUND.format("‒")),
    "horizontal bar": (_COMPOUND.format("-"), _COMPOUND.format("―")),
    "hebrew maqaf": (_HYPHENS.format("-"), _HYPHENS.format("־")),
    "armenian hyphen": (_HYPHENS.format("-"), _HYPHENS.format("֊")),
    "arabic percent": (_PERCENT.format("%"), _PERCENT.format("٪")),
}


@pytest.mark.parametrize(("train", "evaluation"), list(_PAIRS.values()), ids=list(_PAIRS))
def test_h39_typographic_punctuation_copy_matches_every_core_method(train, evaluation):
    report = verascan.check([train], [evaluation], show_progress=False)
    assert report.contamination_rate == 1.0
    assert [(m.method, m.score) for m in report.matches] == [("exact", 1.0)]
    # Match records keep the source text, not the folded key.
    assert (report.matches[0].train_text, report.matches[0].eval_text) == (train, evaluation)
    assert find_ngram_matches([train], [evaluation], n=5, show_progress=False)[0].score == 1.0


def test_h39_short_quoted_row_matches_below_the_ngram_length():
    # Twelve words: n-gram at n=13 cannot help, so exact must see the copy.
    train = 'The committee said "the quarterly contamination report is public" on Tuesday afternoon.'
    evaluation = train.replace('"', "“", 1).replace('"', "”", 1)
    report = verascan.check([train], [evaluation], show_progress=False)
    assert report.contamination_rate == 1.0
    assert find_ngram_matches([train], [evaluation], show_progress=False) == []


def test_h39_arabic_percent_number_is_the_same_token():
    assert verascan.check(["18%"], ["18٪"], show_progress=False).contamination_rate == 1.0
    assert comparison_token("18٪") == comparison_token("18%") == "18%"
    # The percent sign still separates a rate from a bare number.
    assert find_exact_matches(["18"], ["18٪"], show_progress=False) == []


def test_h39_fold_keeps_ascii_quote_kinds_and_other_marks_distinct():
    single = "say 'hello there' now and then again later today"
    double = 'say "hello there" now and then again later today'
    assert find_exact_matches([single], [double], show_progress=False) == []
    assert match_keys("a — b")[0] == "a - b"
    assert match_keys("a — b")[0] != match_keys("a = b")[0]
    assert match_keys("½ cup") == match_keys("1/2 cup")


def test_h39_cleaned_export_drops_the_curly_quote_copy(tmp_path):
    train, evaluation = _PAIRS["curly double quotes"]
    keep = "An unrelated evaluation row about something else entirely, with no copied text."
    train_path, eval_path = tmp_path / "train.jsonl", tmp_path / "eval.jsonl"
    cleaned = tmp_path / "cleaned.jsonl"
    train_path.write_text(json.dumps({"text": train}) + "\n", encoding="utf-8")
    eval_path.write_text(
        "".join(json.dumps({"text": text}) + "\n" for text in (evaluation, keep)), encoding="utf-8"
    )
    result = CliRunner().invoke(
        app,
        [
            "check", "--train", str(train_path), "--eval", str(eval_path), "--no-progress",
            "--fail-above", "0", "--output-cleaned", str(cleaned),
        ],
    )
    assert result.exit_code == 1, result.output
    assert "1 / 2 eval samples (50.0%)" in result.output
    assert [json.loads(line)["text"] for line in cleaned.read_text("utf-8").splitlines()] == [keep]


@pytest.mark.parametrize("name", ["guillemets", "ideographic commas", "em dash", "hebrew maqaf"])
def test_h39_split_keeps_punctuation_variants_on_one_side(name):
    train, evaluation = _PAIRS[name]
    rows = [train, evaluation, *(f"distinct filler row {i} with several more words" for i in range(8))]
    for seed in range(6):
        train_rows, eval_rows = verascan.split(rows, eval_size=0.5, seed=seed)
        assert (train in train_rows) == (evaluation in train_rows)
        assert (train in eval_rows) == (evaluation in eval_rows)
