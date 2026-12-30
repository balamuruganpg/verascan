"""Regression coverage for the VeraScan 0.7.31 hunt40 findings.

Grok review rounds 2, 3, 4, 6 and 7 (2026-12-29) found copies that every core
method missed: DataFrame ``bytes`` cells scored as their ``repr``, decimal
digits that NFKC leaves in place (Arabic-Indic, Eastern Arabic, Devanagari),
Latin small capitals, Coptic and Lisu lookalike letters, negative circled
letters, Arabic tatweel and harakat, and combining overlay, underline and
enclosing marks.
"""

from __future__ import annotations

import json
import string
import unicodedata

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

import verascan
from verascan.cli import app
from verascan.engines.exact import find_exact_matches
from verascan.engines.ngram import find_ngram_matches
from verascan.loaders import load_texts
from verascan.normalize import comparison_token, match_keys

_ROW = (
    "The committee published the quarterly contamination report on Tuesday "
    "afternoon after the independent review."
)
_DIGITS = "The score was 12 out of 20 on the quarterly contamination report after review on Tuesday."
_ARABIC = (
    "اللجنة نشرت تقرير التلوث الفصلي يوم الثلاثاء بعد الظهر بعد المراجعة المستقلة "
    "اليوم مساء اللجنة نشرت"
)
_ARABIC_LONG = _ARABIC + " التقرير"
_HARAKAT = (
    "اللَّجْنَةُ نَشَرَتْ تَقْرِيرَ التَّلَوُّثِ الْفَصْلِيِّ يَوْمَ الثُّلَاثَاءِ بَعْدَ الظُّهْرِ "
    "بَعْدَ الْمُرَاجَعَةِ الْمُسْتَقِلَّةِ الْيَوْمَ مَسَاءً اللَّجْنَةُ نَشَرَتِ التَّقْرِيرَ"
)
_SMALL_CAPS = (
    "Tʜᴇ ᴄᴏᴍᴍɪᴛᴛᴇᴇ ᴘᴜʙʟɪꜱʜᴇᴅ ᴛʜᴇ ꞯᴜᴀʀᴛᴇʀʟʏ ᴄᴏɴᴛᴀᴍɪɴᴀᴛɪᴏɴ ʀᴇᴘᴏʀᴛ ᴏɴ Tᴜᴇꜱᴅᴀʏ "
    "ᴀꜰᴛᴇʀɴᴏᴏɴ ᴀꜰᴛᴇʀ ᴛʜᴇ ɪɴᴅᴇᴘᴇɴᴅᴇɴᴛ ʀᴇᴠɪᴇᴡ."
)
_NEGATIVE_CIRCLED = (
    "🅣🅗🅔 🅒🅞🅜🅜🅘🅣🅣🅔🅔 🅟🅤🅑🅛🅘🅢🅗🅔🅓 🅣🅗🅔 🅠🅤🅐🅡🅣🅔🅡🅛🅨 🅒🅞🅝🅣🅐🅜🅘🅝🅐🅣🅘🅞🅝 "
    "🅡🅔🅟🅞🅡🅣 🅞🅝 🅣🅤🅔🅢🅓🅐🅨 🅐🅕🅣🅔🅡🅝🅞🅞🅝 🅐🅕🅣🅔🅡 🅣🅗🅔 🅘🅝🅓🅔🅟🅔🅝🅓🅔🅝🅣 🅡🅔🅥🅘🅔🅦."
)
# Round 6 Lisu row: every letter is a Latin capital lookalike except ``ꓤ``
# (LISU LETTER ZA) standing in for ``q``.
_LISU = (
    "ꓔꓧꓰ ꓚꓳꓟꓟꓲꓔꓔꓰꓰ ꓑꓴꓐꓡꓲꓢꓧꓰꓓ ꓔꓧꓰ ꓤꓴꓮꓣꓔꓰꓣꓡꓬ ꓚꓳꓠꓔꓮꓟꓲꓠꓮꓔꓲꓳꓠ ꓣꓰꓑꓳꓣꓔ ꓳꓠ "
    "ꓔꓴꓰꓢꓓꓮꓬ ꓮꓝꓔꓰꓣꓠꓳꓳꓠ ꓮꓝꓔꓰꓣ ꓔꓧꓰ ꓲꓠꓓꓰꓑꓰꓠꓓꓰꓠꓔ ꓣꓰꓦꓲꓰꓪ."
)
# Coptic letters that UTS #39 lists as Latin lookalikes, used as a homoglyph
# attack would use them: only where the shape matches.
_COPTIC = _ROW.translate(
    str.maketrans(
        {
            "T": "Ⲧ", "b": "ⲃ", "c": "ⲥ", "e": "ⲉ", "h": "ⲏ", "i": "ⲓ", "k": "ⲕ", "m": "ⲙ",
            "n": "ⲛ", "o": "ⲟ", "p": "ⲣ", "r": "ⲅ", "t": "ⲧ", "x": "ⲭ", "y": "ⲩ", "z": "ⲍ",
        }
    )
)
_NEGATIVE_SQUARED = "".join(
    chr(0x1F170 + string.ascii_lowercase.index(c)) if c in string.ascii_lowercase else c
    for c in _ROW.lower()
)


def _marked(text: str, mark: str, word: str | None = None) -> str:
    if word is not None:
        return text.replace(word, "".join(char + mark for char in word), 1)
    return "".join(char + mark if char.isalpha() else char for char in text)


_PAIRS = {
    "arabic-indic digits": (_DIGITS, _DIGITS.replace("12", "١٢").replace("20", "٢٠")),
    "eastern arabic digits": (_DIGITS, _DIGITS.replace("12", "۱۲").replace("20", "۲۰")),
    "devanagari digits": (_DIGITS, _DIGITS.replace("12", "१२").replace("20", "२०")),
    "bengali and thai digits": (_DIGITS, _DIGITS.replace("12", "১২").replace("20", "๒๐")),
    "latin small capitals": (_ROW, _SMALL_CAPS),
    "coptic lookalikes": (_ROW, _COPTIC),
    "negative circled letters": (_ROW, _NEGATIVE_CIRCLED),
    "negative squared letters": (_ROW, _NEGATIVE_SQUARED),
    "arabic tatweel": (_ARABIC, _ARABIC.replace("تقرير", "تقـرير", 1)),
    "arabic harakat": (_ARABIC_LONG, _HARAKAT),
    "long stroke overlay on one word": (_ROW, _marked(_ROW, "̶", "report")),
    "long stroke overlay on every letter": (_ROW, _marked(_ROW, "̶")),
    "low line on every letter": (_ROW, _marked(_ROW, "̲")),
    "enclosing circle on one word": (_ROW, _marked(_ROW, "⃝", "report")),
    "enclosing circle on every letter": (_ROW, _marked(_ROW, "⃝")),
    "enclosing square on every letter": (_ROW, _marked(_ROW, "⃞")),
}


@pytest.mark.parametrize(("train", "evaluation"), list(_PAIRS.values()), ids=list(_PAIRS))
def test_h40_variant_copy_matches_every_core_method(train, evaluation):
    report = verascan.check([train], [evaluation], show_progress=False)
    assert report.contamination_rate == 1.0
    assert [(m.method, m.score) for m in report.matches] == [("exact", 1.0)]
    # Match records keep the source text, not the folded key.
    assert (report.matches[0].train_text, report.matches[0].eval_text) == (train, evaluation)
    assert find_ngram_matches([train], [evaluation], n=5, show_progress=False)[0].score == 1.0


def test_h40_lisu_row_matches_the_default_scan():
    # Only ``ꓤ`` (no Latin shape) differs after the fold, so fuzzy flags the row.
    report = verascan.check([_ROW], [_LISU], show_progress=False)
    assert report.contamination_rate == 1.0
    assert report.matches[0].method == "fuzzy"
    assert report.matches[0].score >= 0.9
    lookalikes = _LISU.replace("ꓤ", "Q")
    assert find_exact_matches([_ROW], [lookalikes], show_progress=False)[0].score == 1.0


@pytest.mark.parametrize("digits", ["١٨", "۱۸", "१८", "১৮"])
def test_h40_short_numeric_answer_matches_in_any_decimal_script(digits):
    report = verascan.check(["18"], [digits], show_progress=False)
    assert report.contamination_rate == 1.0
    assert comparison_token(digits) == "18"
    assert comparison_token(f"{digits}٪") == comparison_token("18%") == "18%"
    assert find_exact_matches(["81"], [digits], show_progress=False) == []


def test_h40_every_unicode_decimal_digit_reads_as_ascii():
    digits = [chr(code) for code in range(0x110000) if unicodedata.category(chr(code)) == "Nd"]
    assert len(digits) > 600
    for digit in digits:
        assert match_keys(digit)[0] == str(unicodedata.decimal(digit)), f"U+{ord(digit):04X}"


def test_h40_fold_tables_follow_the_unicode_names():
    for code in (0x1D00, 0x0299, 0x1D04, 0x1D05, 0x1D07, 0xA730, 0x0262, 0x029C, 0x026A, 0x1D0A,
                 0x1D0B, 0x029F, 0x1D0D, 0x0274, 0x1D0F, 0x1D18, 0xA7AF, 0x0280, 0xA731, 0x1D1B,
                 0x1D1C, 0x1D20, 0x1D21, 0x028F, 0x1D22):
        name = unicodedata.name(chr(code))
        assert name.startswith("LATIN LETTER SMALL CAPITAL "), name
        assert match_keys(chr(code))[0] == name[-1].lower(), name
    for base in (0x1F150, 0x1F170):
        for offset, letter in enumerate(string.ascii_uppercase):
            char = chr(base + offset)
            assert unicodedata.name(char).endswith(f"LATIN CAPITAL LETTER {letter}")
            assert match_keys(char)[0] == letter.lower()


def test_h40_fold_keeps_meaningful_marks_and_letters_distinct():
    # The long solidus overlay composes canonically into negated signs.
    assert match_keys("a ≠ b") == match_keys("a ≠ b")
    assert match_keys("a ≠ b") != match_keys("a = b")
    assert match_keys("x̸") != match_keys("x")
    # Latin accents and Arabic hamza still change the word.
    assert match_keys("café") != match_keys("cafe")
    assert match_keys("أحمد") != match_keys("احمد")
    # Presentation forms lose the same marks as the plain spelling.
    assert match_keys("ﳲ")[0] == ""


def test_h40_cleaned_export_drops_variant_copies(tmp_path):
    copies = [
        _PAIRS["long stroke overlay on one word"][1],
        _PAIRS["arabic harakat"][1],
        _SMALL_CAPS,
        "١٨",
    ]
    keep = "An unrelated evaluation row about something else entirely, with no copied text."
    train_path, eval_path = tmp_path / "train.jsonl", tmp_path / "eval.jsonl"
    cleaned = tmp_path / "cleaned.jsonl"
    train_path.write_text(
        "".join(json.dumps({"text": text}) + "\n" for text in (_ROW, _ARABIC_LONG, "18")),
        encoding="utf-8",
    )
    eval_path.write_text(
        "".join(json.dumps({"text": text}) + "\n" for text in (*copies, keep)), encoding="utf-8"
    )
    result = CliRunner().invoke(
        app,
        [
            "check", "--train", str(train_path), "--eval", str(eval_path), "--no-progress",
            "--fail-above", "0", "--output-cleaned", str(cleaned),
        ],
    )
    assert result.exit_code == 1, result.output
    assert "4 / 5 eval samples (80.0%)" in result.output
    assert [json.loads(line)["text"] for line in cleaned.read_text("utf-8").splitlines()] == [keep]


@pytest.mark.parametrize(
    "name",
    ["arabic-indic digits", "latin small capitals", "negative circled letters", "arabic tatweel",
     "arabic harakat", "long stroke overlay on every letter"],
)
def test_h40_split_keeps_variants_on_one_side(name):
    train, evaluation = _PAIRS[name]
    rows = [train, evaluation, *(f"distinct filler row {i} with several more words" for i in range(8))]
    for seed in range(6):
        train_rows, eval_rows = verascan.split(rows, eval_size=0.5, seed=seed)
        assert (train in train_rows) == (evaluation in train_rows)
        assert (train in eval_rows) == (evaluation in eval_rows)


@pytest.mark.parametrize(
    "cell",
    [b"18", bytearray(b"18"), memoryview(b"__18")[2:], np.bytes_(b"18")],
    ids=["bytes", "bytearray", "memoryview", "numpy-bytes"],
)
def test_h40_dataframe_bytes_text_is_scored_decoded(cell):
    frame = pd.DataFrame({"text": [cell]})
    assert load_texts(frame) == ["18"]
    report = verascan.check(frame, ["18"], show_progress=False)
    assert report.contamination_rate == 1.0
    assert [(m.method, m.train_text) for m in report.matches] == [("exact", "18")]


def test_h40_dataframe_bytes_sentence_reports_the_decoded_text():
    sentence = "The capital of France is Paris."
    report = verascan.check(pd.DataFrame({"text": [sentence.encode()]}), [sentence],
                            show_progress=False)
    assert [(m.method, m.score, m.train_text) for m in report.matches] == [
        ("exact", 1.0, sentence)
    ]


def test_h40_dataframe_invalid_utf8_text_is_rejected():
    with pytest.raises(ValueError, match=r"'text' at row 2 of the DataFrame is not valid UTF-8"):
        load_texts(pd.DataFrame({"text": [b"ok", b"\xff\xfe"]}))


@pytest.mark.parametrize("suffix", ["csv", "json", "jsonl"])
def test_h40_bytes_eval_exports_reload_as_the_scored_text(tmp_path, suffix):
    frame = pd.DataFrame({"text": [b"18", "keep this row".encode()], "id": [1, 2]})
    report = verascan.check(["18"], frame, show_progress=False)
    assert report.contamination_rate == 0.5
    cleaned = tmp_path / f"cleaned.{suffix}"
    report.to_cleaned(str(cleaned))
    assert load_texts(str(cleaned)) == ["keep this row"]
    flagged = tmp_path / f"flagged.{suffix}"
    report.to_contaminated(str(flagged))
    assert load_texts(str(flagged)) == ["18"]
