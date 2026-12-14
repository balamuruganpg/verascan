"""Regression coverage for the VeraScan 0.6.8 verification hunt."""

from __future__ import annotations

import json
import re

import pytest

import verascan
from tests.test_hunt6_regressions import _check, _run, _user_error
from tests.test_review5_regressions import _pdf_text
from tests.test_review5_regressions import semantic_stub as semantic_stub
from tests.test_review7_regressions import _Batch, _WordPieceTokenizer
from verascan import AuditReport, MatchRecord
from verascan.pdf_report import _diff
from verascan.report import _word_diff_html


def _matches(train, evaluation, method, *, threshold=0.85):
    return verascan.check(
        train, evaluation, methods=[method], threshold=threshold, show_progress=False
    ).matches


def _number_row(token):
    return f"w0 w1 w2 w3 w4 w5 {token} w7 w8 w9 w10 w11 w12"


@pytest.mark.parametrize("reverse", [False, True])
def test_hunt7_1_insertion_with_equal_row_lengths(semantic_stub, reverse):
    rows = [
        "prefix amber violin meadow silver lantern river",
        "amber violin meadow extra silver lantern river",
    ]
    if reverse:
        rows.reverse()
    matches = _matches(rows[:1], rows[1:], "semantic")
    assert len(matches) == 1
    assert 0.85 <= matches[0].score <= 0.9999

    short = "amber violin meadow silver lantern"
    assert not _matches([f"prefix {short}"], ["amber violin extra meadow silver lantern"], "semantic")


@pytest.mark.parametrize("reverse", [False, True])
def test_hunt7_2_two_word_trailing_comment(semantic_stub, reverse):
    rows = [
        "prefix amber violin meadow silver lantern river suffix spare filler",
        "amber violin meadow silver lantern river # short note",
    ]
    if reverse:
        rows.reverse()
    matches = _matches(rows[:1], rows[1:], "semantic")
    assert len(matches) == 1
    assert 0.85 <= matches[0].score <= 0.9999

    assert not _matches(
        ["prefix amber violin meadow silver lantern suffix"],
        ["amber violin meadow silver lantern # short note"],
        "semantic",
    )


class _UnknownIdTokenizer(_WordPieceTokenizer):
    unk_token_id = 0

    def __call__(self, text, **kwargs):
        batch = _Batch()
        for index, match in enumerate(re.finditer(r"\S+", text)):
            batch["input_ids"].append(self.unk_token_id if not match[0].isascii() else match[0])
            batch["offset_mapping"].append(match.span())
            batch.groups.append(index)
        return batch


@pytest.mark.parametrize("fast", [False, True])
def test_hunt7_3_unknown_ids_do_not_match_different_words(semantic_stub, fast):
    if fast:
        semantic_stub["tokenizer"] = _UnknownIdTokenizer()
    else:
        semantic_stub["tokenize"] = lambda text: [
            word if word.isascii() else "[UNK]" for word in text.split()
        ]
    train = ["prefix მზე მთვარე meadow silver lantern river suffix"]
    assert not _matches(train, ["კატა ძაღლი meadow silver lantern river"], "semantic")
    same = _matches(train, ["მზე მთვარე meadow silver lantern river"], "semantic")
    assert [match.score for match in same] == [0.9999]


@pytest.mark.parametrize("reverse", [False, True])
def test_hunt7_4_split_cover_uses_model_token_floor(semantic_stub, reverse):
    semantic_stub["tokenizer"] = _WordPieceTokenizer()
    train = ["prefix north word1 word2 tail east", "prefix south word3 word4 tail west"]
    if reverse:
        train.reverse()
    matches = _matches(train, ["word1 word2 word3 word4"], "semantic")
    assert {match.train_index: match.score for match in matches} == {0: 0.9, 1: 0.9}
    assert not _matches(
        ["prefix north word1 alpha tail", "south beta gamma tail"],
        ["word1 alpha beta gamma"],
        "semantic",
    )


@pytest.mark.parametrize("method", ["exact", "fuzzy", "ngram"])
def test_hunt7_5_dotted_i_fold_after_optional_separator(method):
    train, evaluation = _number_row("İstanbul"), _number_row("I\u200b\u0307stanbul")
    assert [match.score for match in _matches([train], [evaluation], method)] == [1.0]


def test_hunt7_5_dotted_i_diff_is_unmarked():
    train, evaluation = _number_row("İstanbul"), _number_row("I\u200b\u0307stanbul")
    assert "<del>" not in _word_diff_html(train, evaluation)
    assert "<strike>" not in _diff(train, evaluation)


def test_hunt7_6_fuzzy_identifier_and_mixed_separators_compose():
    mixed = "my\u200bfi\u200ble"
    for identifier in ("my_file", "my_\u200bfile"):
        for train, evaluation in [(identifier, mixed), (mixed, identifier)]:
            assert [match.score for match in _matches([train], [evaluation], "fuzzy")] == [1.0]


def test_hunt7_7_mixed_ngram_lookup_keeps_signed_tokens_and_document_frequency():
    for number in ("-25", "+25", "−25", ".25", "«-25»"):
        plain = f"alpha beta {number} gamma delta epsilon zeta eta theta iota kappa lambda mu"
        mixed = plain.replace("alpha beta", "al\u200bpha\u200bbeta")
        for train, evaluation in [(mixed, plain), (plain, mixed)]:
            assert [match.score for match in _matches([train], [evaluation], "ngram")] == [1.0]
        assert not _matches([mixed] * 9 + [plain], [plain], "ngram")
        assert not _matches([mixed], [plain.replace(number, "25")], "ngram")


@pytest.mark.parametrize("suffix", ["-", "."])
def test_hunt7_8_unicode_quotes_preserve_numeric_punctuation(suffix):
    train = [_number_row("«25»")]
    assert not _matches(train, [_number_row(f"«25{suffix}»")], "ngram")
    assert [match.score for match in _matches(train, [_number_row("25")], "ngram")] == [1.0]


@pytest.fixture
def train_file(tmp_path):
    path = tmp_path / "train.jsonl"
    path.write_text('{"text":"same"}\n', encoding="utf-8")
    return path


def _write_eval(tmp_path, suffix, record):
    path = tmp_path / f"eval.{suffix}"
    path.write_text(f"[{record}]" if suffix == "json" else f"{record}\n", encoding="utf-8")
    return path


@pytest.mark.parametrize("literal", ["Infinity", "-Infinity", "NaN"])
@pytest.mark.parametrize("suffix", ["json", "jsonl"])
def test_hunt7_9_non_json_literals_fail_before_the_gate(tmp_path, train_file, suffix, literal):
    evaluation = _write_eval(tmp_path, suffix, f'{{"text":"same","weight":[{literal}]}}')
    output = tmp_path / "report.json"
    output.write_bytes(b"sentinel")
    result = _check((train_file, evaluation), "--fail-above", "0", "--output", output)
    _user_error(result, "Invalid JSON", evaluation.name, literal)
    assert "Contamination rate" not in result.output
    assert output.read_bytes() == b"sentinel"


@pytest.mark.parametrize("suffix", ["json", "jsonl"])
@pytest.mark.parametrize(
    "record",
    [r'{"text":"bad \uD800","text":"same"}', r'{"text":"same","meta":{"key":["\uD800"],"key":null}}'],
)
def test_hunt7_10_duplicate_members_cannot_hide_surrogates(tmp_path, train_file, suffix, record):
    evaluation = _write_eval(tmp_path, suffix, record)
    result = _check((train_file, evaluation), "--fail-above", "0")
    _user_error(result, evaluation.name, "row 1" if suffix == "json" else "line 1", "U+D800")
    assert "Contamination rate" not in result.output


@pytest.mark.parametrize("suffix", ["json", "jsonl"])
@pytest.mark.parametrize("command", ["check", "split"])
def test_hunt7_11_json_exports_preserve_metadata_precision(tmp_path, train_file, suffix, command):
    evaluation = tmp_path / "eval.jsonl"
    rows = [
        {"text": "unseen", "weight": 0.1234567890123456, "metadata": {"weights": [2.25e-37]}},
        {"text": "other", "weight": None, "metadata": None},
    ]
    evaluation.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    destination = tmp_path / f"export.{suffix}"
    if command == "check":
        result = _check((train_file, evaluation), "--output-cleaned", destination)
    else:
        result = _run(
            "split", "--input", evaluation, "--methods", "exact", "--eval-size", "0",
            "--output-train", destination,
        )
    assert result.exit_code == 0, result.output
    content = destination.read_text(encoding="utf-8")
    exported = json.loads(content) if suffix == "json" else list(map(json.loads, content.splitlines()))
    assert sorted(exported, key=lambda row: row["text"]) == sorted(rows, key=lambda row: row["text"])


@pytest.mark.parametrize("char", ["\ud800", "\0"])
def test_hunt7_12_html_benchmark_filters_display_visible_labels(tmp_path, char):
    label = f"bench{char}"
    report = AuditReport(
        train_size=1,
        eval_size=1,
        methods_used=["exact"],
        benchmarks=[label],
        eval_records=[{"benchmark": label}],
        matches=[MatchRecord(0, 0, "same", "same", 1.0, "exact")],
    )
    output = tmp_path / "report.html"
    output.write_text("sentinel", encoding="utf-8")
    report.to_html(str(output))
    rendered = output.read_text(encoding="utf-8")
    assert char not in rendered
    visible = f"bench[U+{ord(char):04X} omitted]"
    assert f"{visible} <span class='count-chip'>1</span>" in rendered
    assert re.findall(r"data-benchmark='([^']*)'", rendered) == ["0", "0"]
    assert report.benchmarks == [label]


def test_hunt7_13_diffs_keep_shared_words_next_to_mixed_separator():
    train = "amber alpha beta gamma red green blue orchard violin"
    for joined in ("alpha\u200bbeta", "al\u200bpha\u200bbeta"):
        evaluation = f"amber {joined} delta red green blue orchard violin"
        for left, right, deleted, inserted in [
            (train, evaluation, "gamma", "delta"),
            (evaluation, train, "delta", "gamma"),
        ]:
            html_diff = _word_diff_html(left, right)
            assert re.findall(r"<del>(.*?)</del>", html_diff) == [deleted]
            assert re.findall(r"<ins>(.*?)</ins>", html_diff) == [inserted]
            pdf_diff = _diff(left, right)
            assert re.findall(r"<strike>(.*?)</strike>", pdf_diff) == [deleted]
            assert re.findall(r'backColor="#dcfce7">(.*?)</font>', pdf_diff) == [inserted]


def test_hunt7_14_pdf_names_tab_in_whitespace_only_row(tmp_path):
    report = verascan.check(["\t"], ["\t"], methods=["exact"], show_progress=False)
    output = tmp_path / "report.pdf"
    report.to_pdf(str(output))
    assert "[U+0009 omitted]" in _pdf_text(output)
    assert "<strike>" not in _diff("\t", "\t")
