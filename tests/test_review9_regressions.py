"""Regression coverage for the VeraScan 0.7.0 verification hunt."""

import csv
import re

import pandas as pd
import pytest

import verascan
from tests.test_hunt6_regressions import _check, _user_error
from tests.test_review5_regressions import _pdf_text
from tests.test_review5_regressions import semantic_stub as semantic_stub
from tests.test_review7_regressions import _WordPieceTokenizer
from verascan.pdf_report import _diff


def _scan(train, evaluation, method, **options):
    return verascan.check([train], [evaluation], methods=[method], show_progress=False, **options)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("method", ["ngram", "fuzzy"])
def test_hunt9_1_shared_boundary_and_in_word_separator(method, reverse):
    plain = ("banana orange plum pear peach", "banana orange plum pear apricot")
    mixed = ("banana\u200borange plum pear peach", "banana\u200borange plum pear a\u200bpricot")
    for pair in (plain, mixed):
        train, evaluation = pair[::-1] if reverse else pair
        if method == "ngram":
            assert [m.score for m in _scan(train, evaluation, method, ngram_n=4).matches] == [0.5]
        else:
            cutoff = 0.6328125
            assert [m.raw_score for m in _scan(train, evaluation, method, threshold=0).matches] == [
                cutoff
            ]
            matches = _scan(train, evaluation, method, threshold=cutoff).matches
            assert [m.raw_score for m in matches] == [cutoff]


@pytest.mark.parametrize("method", ["exact", "fuzzy", "ngram"])
def test_hunt9_2_dotted_i_across_a_second_combining_mark(method):
    train, evaluation = "\u0130\u200b\u0323stanbul", "I\u0323\u200b\u0307stanbul"
    for remove_separator in (True, False):
        left, right = (train, evaluation)
        if remove_separator:
            left, right = (text.replace("\u200b", "") for text in (left, right))
        assert [m.score for m in _scan(left, right, method, threshold=1, ngram_n=1).matches] == [1.0]


def test_hunt9_3_ngram_ignores_sentence_period_after_numeric_quote():
    train, evaluation = "alpha «25-». omega", "alpha «25-» omega"
    assert [m.score for m in _scan(train, evaluation, "ngram", ngram_n=3).matches] == [1.0]
    assert not _scan(train, "alpha «25» omega", "ngram", ngram_n=3).matches


def test_hunt9_3_diffs_ignore_sentence_period_after_numeric_quote(tmp_path):
    train, evaluation = "alpha «25-». omega", "alpha «25-» omega"
    report = _scan(train, evaluation, "fuzzy", threshold=0)
    html, pdf = tmp_path / "report.html", tmp_path / "report.pdf"
    report.to_html(str(html))
    report.to_pdf(str(pdf))
    assert "<div class='diff-content'>alpha «25-». omega</div>" in html.read_text(encoding="utf-8")
    assert "<strike>" not in _diff(train, evaluation)
    assert 'backColor="#dcfce7"' not in _diff(train, evaluation)
    assert _pdf_text(pdf).splitlines()[-1] == "alpha «25-». omega"


@pytest.mark.parametrize("fast", [False, True])
def test_hunt9_4_punctuation_does_not_make_an_ignored_word_lexical(semantic_stub, fast):
    tokenizer = _WordPieceTokenizer()
    tokenizer.is_fast = fast
    semantic_stub["tokenizer"] = tokenizer
    assert tokenizer.encode("მზე.") == ["."]
    supported = "uncharacteristically amber."
    assert [m.score for m in _scan(f"prefix [{supported}] suffix", supported, "semantic").matches]
    passage = "uncharacteristically მზე."
    assert not _scan(f"prefix [{passage}] suffix", passage, "semantic", threshold=0.85).matches


@pytest.mark.parametrize("operation", ["cleaned", "contaminated", "split"])
def test_hunt9_5_repeated_metadata_labels_preserve_values_by_position(tmp_path, operation):
    rows = [["first", 9007199254740993, None], ["second", None, 7]]
    frame = pd.DataFrame(rows, columns=["text", "id", "id"], dtype=object)
    options = {"methods": ["exact"], "show_progress": False}
    if operation == "split":
        outputs = verascan.split(frame, eval_size=1, seed=42, **options)
        subsets = [[rows[0]], [rows[1]]]
    else:
        train = [] if operation == "cleaned" else ["first", "second"]
        report = verascan.check(train, frame, **options)
        outputs = [getattr(report, f"{operation}_eval")()]
        subsets = [rows]
    for output, expected in zip(outputs, subsets):
        assert output.columns.tolist() == ["text", "id", "id"]
        assert output.to_numpy().tolist() == expected
    if operation == "cleaned":
        csv_path = tmp_path / "cleaned.csv"
        report.to_cleaned(str(csv_path))
        with csv_path.open(newline="", encoding="utf-8") as source:
            assert list(csv.reader(source)) == [
                ["text", "id", "id"],
                ["first", "9007199254740993", ""],
                ["second", "", "7"],
            ]
        json_path = tmp_path / "cleaned.json"
        with pytest.raises(ValueError, match="columns must be unique"):
            report.to_cleaned(str(json_path))
        assert not json_path.exists()


def test_hunt9_6_diffs_mark_only_the_word_between_mixed_separators(tmp_path):
    train = "keep ba\u200bnana\u200borange\u200bplum pear"
    evaluation = "keep banana\u200btangerine\u200bplum pear"
    report = _scan(train, evaluation, "fuzzy", threshold=0)
    html, pdf = tmp_path / "report.html", tmp_path / "report.pdf"
    report.to_html(str(html))
    report.to_pdf(str(pdf))
    assert "keep ba\u200bnana <del>orange</del> <ins>tangerine</ins> plum pear" in html.read_text(
        encoding="utf-8"
    )
    rendered = _diff(train, evaluation)
    assert re.findall(r"<strike>(.*?)</strike>", rendered) == ["orange"]
    assert re.findall(r'backColor="#dcfce7">(.*?)</font>', rendered) == ["tangerine"]
    assert _pdf_text(pdf).splitlines()[-1] == "keep ba\u200bnana orange tangerine plum pear"


@pytest.mark.parametrize(
    ("train", "evaluation"),
    [
        ("alpha beta gamma", "alpha\u200bbeta\tgamma"),
        ("alpha\u200bbeta\tgamma", "alpha beta\tgamma"),
    ],
)
def test_hunt9_7_pdf_tab_stays_in_the_aligned_gap(tmp_path, train, evaluation):
    report = _scan(train, evaluation, "exact")
    assert [m.score for m in report.matches] == [1.0]
    output = tmp_path / "report.pdf"
    report.to_pdf(str(output))
    assert _pdf_text(output).splitlines()[-1] == "alpha beta [U+0009 omitted] gamma"


def test_hunt9_8_explicitly_empty_json_sidecar_is_a_user_error(tmp_path, monkeypatch):
    from verascan import core

    scan = core.check
    calls = []

    def record_scan(**options):
        calls.append(options)
        return scan(**options)

    monkeypatch.setattr(core, "check", record_scan)
    train, evaluation = tmp_path / "train.jsonl", tmp_path / "eval.jsonl"
    train.write_text('{"text":"alpha"}\n', encoding="utf-8")
    evaluation.write_text('{"text":"beta"}\n', encoding="utf-8")
    output = tmp_path / "report.html"
    result = _check((train, evaluation), "--output", output, "--output-json", "")
    _user_error(result, "--output-json must end in .json.")
    assert not calls
    assert not output.exists()
