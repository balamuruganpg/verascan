"""Regression coverage for the VeraScan 0.7.0 verification hunt."""

from __future__ import annotations

import csv
import json
import re
from html.parser import HTMLParser
from numbers import Integral

import pytest

import verascan
from tests.test_hunt6_regressions import _check, _run, _user_error
from tests.test_review5_regressions import _pdf_text
from tests.test_review5_regressions import semantic_stub as semantic_stub
from tests.test_review7_regressions import _Batch, _WordPieceTokenizer
from verascan import AuditReport, MatchRecord
from verascan.pdf_report import _diff


def _scan(train, evaluation, method, **kwargs):
    return verascan.check([train], [evaluation], methods=[method], show_progress=False, **kwargs)


def _both_ways(left, right):
    return [(left, right), (right, left)]


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("method", ["ngram", "fuzzy"])
def test_hunt8_1_mixed_separators_keep_shared_passage(method, reverse):
    mixed = (
        "b\u200banana\u200borange\u200bplum\u200bpear\u200bpeach",
        "ba\u200bnana orange\u200bplum\u200bpear\u200bapricot",
    )
    explicit = ("banana orange plum pear peach", "banana orange plum pear apricot")
    kwargs = {"ngram_n": 4} if method == "ngram" else {"threshold": 0.6}
    expected = 0.5 if method == "ngram" else 0.6328125
    for rows in (explicit, mixed):
        train, evaluation = rows[::-1] if reverse else rows
        matches = _scan(train, evaluation, method, **kwargs).matches
        assert len(matches) == 1
        match = matches[0]
        assert (match.raw_score if method == "fuzzy" else match.score) == expected


@pytest.mark.parametrize("method", ["exact", "fuzzy", "ngram"])
def test_hunt8_2_combining_accent_keeps_lookalike_mapping(method):
    for evaluation in ("cr\u0435\u200b\u0300me", "cr\u0435\u0300me", "cr\u0450me"):
        assert [m.score for m in _scan("crème", evaluation, method, ngram_n=1).matches] == [1.0]


@pytest.mark.parametrize(("before", "after"), [("¡25-!", "¡25!"), ("¿25.?", "¿25?")])
def test_hunt8_3_inverted_punctuation_keeps_numeric_changes(tmp_path, before, after):
    train, evaluation = (f"alpha {token} omega" for token in (before, after))
    report = _scan(train, evaluation, "fuzzy", threshold=0)
    output = tmp_path / "report.html"
    report.to_html(str(output))
    rendered = output.read_text(encoding="utf-8")
    assert f"<del>{before}</del> <ins>{after}</ins>" in rendered
    assert f"<strike>{before}</strike>" in _diff(train, evaluation)
    assert f'backColor="#dcfce7">{after}</font>' in _diff(train, evaluation)
    pdf = tmp_path / "report.pdf"
    report.to_pdf(str(pdf))
    assert f"alpha {before} {after} omega" in _pdf_text(pdf)
    assert not _scan(train, evaluation, "ngram", ngram_n=3).matches
    assert not _scan("alpha «25-» omega", "alpha «25» omega", "ngram", ngram_n=3).matches


class _PunctuationTokenizer(_WordPieceTokenizer):
    def __call__(self, text, **kwargs):
        batch = _Batch()
        for index, token in enumerate(re.finditer(r"[A-Za-z0-9]+|[^\w\s]", text)):
            batch["input_ids"].append(token[0].lower())
            batch["offset_mapping"].append(token.span())
            batch.groups.append(index)
        return batch


def test_hunt8_4_two_word_comment_with_attached_marker(semantic_stub):
    semantic_stub["tokenizer"] = _PunctuationTokenizer()
    passage = "amber violin meadow silver lantern river"
    host = f"prefix {passage} suffix spare filler"
    for comment in ("# note here", "#note here"):
        for left, right in _both_ways(host, f"{passage} {comment}"):
            assert [(m.score, m.raw_score) for m in _scan(left, right, "semantic").matches] == [
                (0.95, 0.95)
            ]


def test_hunt8_5_brackets_do_not_count_tokenizer_ignored_word(semantic_stub):
    semantic_stub["tokenizer"] = _WordPieceTokenizer()
    passage = "uncharacteristically მზე"
    for host in (f"prefix {passage} suffix", f"prefix [{passage}] suffix"):
        for left, right in _both_ways(host, passage):
            assert not _scan(left, right, "semantic").matches
    supported = "uncharacteristically amber"
    assert [m.score for m in _scan(f"prefix [{supported}] suffix", supported, "semantic").matches]


@pytest.fixture
def nullable_integer_rows(tmp_path):
    path = tmp_path / "rows.jsonl"
    rows = [{"text": "first", "id": 9007199254740993}, {"text": "second", "id": None}]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path, rows


@pytest.mark.parametrize("operation", ["cleaned", "contaminated", "split"])
def test_hunt8_6_returned_rows_keep_exact_integer_and_null(nullable_integer_rows, operation):
    path, rows = nullable_integer_rows
    if operation == "split":
        frames = verascan.split(path, eval_size=1, methods=["exact"], seed=42, show_progress=False)
    else:
        train = ["absent"] if operation == "cleaned" else ["first", "second"]
        report = verascan.check(train, path, methods=["exact"], show_progress=False)
        frames = [report.cleaned_eval() if operation == "cleaned" else report.contaminated_eval()]
    by_text = {text: value for frame in frames for text, value in zip(frame["text"], frame["id"])}
    assert isinstance(by_text["first"], Integral)
    assert by_text == {row["text"]: row["id"] for row in rows}
    if operation == "contaminated":
        one = verascan.check(["first"], path, methods=["exact"], show_progress=False)
        assert one.contaminated_eval().to_dict(orient="records") == rows[:1]


def test_hunt8_7_exported_long_csv_field_can_be_reloaded(tmp_path):
    limit = csv.field_size_limit()
    row = "a" * 131_073
    report = verascan.check([], [row], methods=["exact"], show_progress=False)
    output = tmp_path / "clean.csv"
    report.to_cleaned(str(output))
    reloaded = verascan.check([], output, methods=["exact"], show_progress=False)
    assert reloaded.eval_texts == [row]
    assert csv.field_size_limit() == limit


def test_hunt8_8_word_diff_keeps_beta_unmarked(tmp_path):
    train, evaluation = "keep alpha alpha beta", "keep alpha beta delta"
    output = tmp_path / "report.html"
    report = _scan(train, evaluation, "fuzzy", threshold=0)
    report.to_html(str(output))
    assert "keep alpha <del>alpha</del> beta <ins>delta</ins>" in output.read_text(encoding="utf-8")
    rendered = _diff(train, evaluation)
    assert re.findall(r"<strike>(.*?)</strike>", rendered) == ["alpha"]
    assert re.findall(r'backColor="#dcfce7">(.*?)</font>', rendered) == ["delta"]
    assert "</font> beta <font " in rendered
    pdf = tmp_path / "report.pdf"
    report.to_pdf(str(pdf))
    assert "keep alpha alpha beta delta" in _pdf_text(pdf)


@pytest.mark.parametrize(
    ("train", "evaluation"),
    [
        ("\talpha", "\talpha"),
        ("alpha\t", "alpha"),
        ("alpha beta", "alpha\tbeta"),
        ("alpha\tbeta", "alpha beta"),
    ],
)
def test_hunt8_9_pdf_names_tabs_on_either_side(tmp_path, train, evaluation):
    output = tmp_path / "report.pdf"
    report = _scan(train, evaluation, "exact")
    assert [m.score for m in report.matches] == [1.0]
    report.to_pdf(str(output))
    assert _pdf_text(output).count("[U+0009 omitted]") == 1
    rendered = _diff(train, evaluation)
    assert "<strike>" not in rendered
    assert "backColor=" not in rendered


class _BenchmarkFilters(HTMLParser):
    def __init__(self):
        super().__init__()
        self.buttons = []
        self.cards = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        benchmark = attrs.get("data-benchmark")
        classes = attrs.get("class", "").split()
        if "benchmark-btn" in classes and benchmark is not None:
            self.buttons.append(benchmark)
        if "match-card" in classes:
            self.cards.append((benchmark, attrs["data-eval-idx"]))


def test_hunt8_10_omission_marker_cannot_merge_benchmark_filters(tmp_path):
    labels = ["bench\0", "bench[U+0000 omitted]"]
    report = AuditReport(
        train_size=2,
        eval_size=2,
        methods_used=["exact"],
        benchmarks=labels,
        eval_records=[{"benchmark": name} for name in labels],
        matches=[
            MatchRecord(0, 0, "one", "one", 1.0, "exact"),
            MatchRecord(1, 1, "two", "two", 1.0, "exact"),
        ],
    )
    output = tmp_path / "audit.html"
    report.to_html(str(output))
    rendered = output.read_text(encoding="utf-8")
    assert "\0" not in rendered
    assert rendered.count("bench[U+0000 omitted]") >= 2
    parsed = _BenchmarkFilters()
    parsed.feed(rendered)
    assert [[idx for key, idx in parsed.cards if key == button] for button in parsed.buttons] == [
        ["0"],
        ["1"],
    ]


def test_hunt8_11_invalid_json_sidecar_fails_before_report_write(tmp_path, monkeypatch):
    import verascan.gpu

    def unexpected_cuda(device):
        pytest.fail("Sidecar suffix validation must precede CUDA setup")

    monkeypatch.setattr(verascan.gpu, "cuda_info", unexpected_cuda)
    train, evaluation = tmp_path / "train.jsonl", tmp_path / "eval.jsonl"
    train.write_text('{"text":"alpha"}\n', encoding="utf-8")
    evaluation.write_text('{"text":"beta"}\n', encoding="utf-8")
    output, sidecar = tmp_path / "report.pdf", tmp_path / "sidecar.txt"
    result = _check((train, evaluation), "--output", output, "--output-json", sidecar)
    _user_error(result, "--output-json", ".json")
    assert not output.exists()
    assert not sidecar.exists()
    for command in ("audit", "gpu"):
        result = _run(command, "--train", train, "--output", output, "--output-json", sidecar)
        _user_error(result, "--output-json", ".json")
        assert not output.exists()
        assert not sidecar.exists()
