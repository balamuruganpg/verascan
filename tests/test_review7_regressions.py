"""Regression probes from the round-four verification report (Y1–Y15)."""

from __future__ import annotations

import importlib.util
import json
import re
from math import nextafter
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pypdf import PdfReader
from typer.testing import CliRunner

import verascan
from verascan import ContaminationReport, check
from verascan.cli import app
from verascan.dashboard_style import match_table_html
from verascan.pdf_report import _diff

from .test_review5_regressions import semantic_stub as semantic_stub

TEXT = (
    "The committee published the quarterly contamination report on Tuesday "
    "after reviewing the results and updating the public records."
)
PHRASE = "amber violin meadow silver lantern river"
CAP_REASON = "ngram dropped grams appearing in at least 10 training rows"
SHORT_REASON = "ngram cannot compare rows shorter than 13 words"


def scan(train, evaluation, method, threshold=0.85, **kwargs):
    return check(
        train, evaluation, methods=[method], threshold=threshold, show_progress=False, **kwargs
    )


def scores(train, evaluation, method, threshold=0.85, **kwargs):
    return [m.score for m in scan(train, evaluation, method, threshold, **kwargs).matches]


def lexical(a, b):
    return (scores([a], [b], "exact"), scores([a], [b], "fuzzy", 0), scores([a], [b], "ngram"))


def pad(start, stop):
    return [f"word{i}" for i in range(start, stop)]


def host(n, passage):
    return " ".join(pad(0, n // 2) + [passage] + pad(n // 2, n))


def row(piece, start):
    return " ".join(pad(start, start + 18) + piece + pad(start + 18, start + 36))


def hits(train, evaluation, method, threshold=0.85, **kwargs):
    return [
        (m.eval_index, m.train_index, m.score)
        for m in scan(train, evaluation, method, threshold, **kwargs).matches
    ]


class _Batch(dict):
    def __init__(self):
        super().__init__(input_ids=[], offset_mapping=[])
        self.groups = []

    def word_ids(self):
        return self.groups


class _WordPieceTokenizer:
    """MiniLM-style groups and offsets for the report's offline semantic fixtures."""

    is_fast = True
    _pieces = {"uncharacteristically": ["un", "##cha", "##rac", "##ter", "##istic", "##ally"]}

    def __call__(self, text, **kwargs):
        batch = _Batch()
        for index, match in enumerate(re.finditer(r"[A-Za-z0-9]+|[,.]", text)):
            token = match[0].lower()
            if token.startswith("word") and token[4:].isdigit():
                pieces = ["word", "##" + token[4:]]
            else:
                pieces = self._pieces.get(token, [token])
            for piece in pieces:
                batch["input_ids"].append(piece)
                batch["offset_mapping"].append(match.span())
                batch.groups.append(index)
        return batch

    def encode(self, text, **kwargs):
        return self(text)["input_ids"]

    def decode(self, ids):
        return " ".join(ids)

    def num_special_tokens_to_add(self, pair=False):
        return 2


@pytest.fixture
def wordpiece_model(semantic_stub: dict[str, Any]) -> dict[str, Any]:
    semantic_stub["tokenizer"] = _WordPieceTokenizer()
    return semantic_stub


def test_semantic_verbatim_boundary_stays_at_six_tokens(wordpiece_model):
    five = "piano marble forest copper walnut"
    suffixes = ("", " \u00ad", " \u061c", " \u200d", " \ufeff", " \ufe0e", " \x00")
    for n in (16, 160):
        for query in (
            five,
            "uncharacteristically .",
            *("uncharacteristically" + s for s in suffixes),
        ):
            assert scores([host(n, query)], [query], "semantic") == []
        for query in (five + " candle", five + " candle kettle", "unique uncharacteristically"):
            a = host(n, query)
            assert scores([a], [query], "semantic", 0.9999) == [0.9999]
            assert scores([a], [query], "semantic", nextafter(0.9999, 1)) == []


def test_y1_one_edit_survives_tokenizer_equivalent_comma_spacing(wordpiece_model):
    source = "amber, violin meadow silver lantern river"
    queries = [
        "amber,violin meadow silver lantern river",
        "amber, violin meadow silver lantern stone",
        "amber,violin meadow silver lantern stone",
        "amber,\u00adviolin meadow silver lantern stone",
    ]
    for n in (80, 160):
        a = host(n, source)
        for b, expected in zip(queries, (0.9999, 0.95, 0.95, 0.95)):
            for left, right in ((a, b), (b, a)):
                for cutoff in (0, 0.85):
                    assert scores([left], [right], "semantic", cutoff) == [expected]


def test_y2_ignored_mark_does_not_make_a_two_word_piece(wordpiece_model):
    w = PHRASE.split()

    def encode(texts):
        return np.asarray(
            [[0.2, 0.98] if len(text.split()) < 10 else [1, 0] for text in texts],
            dtype=np.float32,
        )

    wordpiece_model["encode"] = encode
    for ch in ("\u00ad", "\u061c", "\ufe0e"):
        b = PHRASE.replace("amber ", f"amber {ch} ")
        train = [row(["amber", ch], 0), row(w[1:3], 36), row(w[3:], 72)]
        for rows in (train, train[::-1]):
            assert sorted(hits(rows, [PHRASE, b], "semantic", 0)) == [
                (i, j, 0.2) for i in range(2) for j in range(3)
            ]
            assert hits(rows, [PHRASE, b], "semantic", 0.85) == []


def test_y3_split_cover_survives_a_repetitive_evaluation_row(wordpiece_model):
    w = PHRASE.split()
    repeat = " ".join(["noise"] * 130)
    train = [row(w[:2], 0), row(w[2:], 36), repeat, repeat, repeat]
    for evaluation in ([PHRASE, repeat], [repeat, PHRASE]):
        assert {
            (evaluation[i], j, score) for i, j, score in hits(train, evaluation, "semantic")
        } == {(PHRASE, 0, 0.9), (PHRASE, 1, 0.9), *((repeat, j, 1.0) for j in (2, 3, 4))}


def write_jsonl(directory, name, rows):
    path = directory / f"{name}.jsonl"
    path.write_text("".join(json.dumps({"text": x}) + "\n" for x in rows), encoding="utf-8")
    return path


def _check_cli(tmp_path, name, variant):
    train = write_jsonl(tmp_path, f"{name}-train", [TEXT])
    evaluation = write_jsonl(tmp_path, f"{name}-eval", [variant])
    reply = CliRunner().invoke(
        app, ["check", "--train", str(train), "--eval", str(evaluation), "--no-progress"]
    )
    assert reply.exit_code == 0, reply.output
    assert "1 / 1 eval samples (100.0%)" in reply.stdout


def test_y4_additional_scripts_fold_in_all_lexical_engines(tmp_path):
    for old, new in (
        ("a", "\u13aa"),
        ("d", "\u13a0"),
        ("c", "\u13df"),
        ("o", "\u05e1"),
        ("c", "\u1455"),
    ):
        a = TEXT
        b = a.replace(old, new)
        assert lexical(a, b) == ([1.0], [1.0], [1.0])
        assert check([a], [b], show_progress=False).total_matches == 1
    _check_cli(tmp_path, "cherokee", TEXT.replace("a", "\u13aa"))


def test_y5_blank_fillers_can_have_both_separator_roles(tmp_path):
    for ch in ("\u115f", "\u1160", "\u3164", "\uffa0", "\u2800"):
        b = TEXT.replace(" ", ch).replace("published", "pub" + ch + "lished")
        assert lexical(TEXT, b) == lexical(b, TEXT) == ([1.0], [1.0], [1.0])
        assert check([TEXT], [b], show_progress=False).total_matches == 1
        if ch == "\u3164":
            _check_cli(tmp_path, "hangul", b)


def accented(word):
    return " ".join(f"{word}{i}" for i in range(18))


def test_y6_canonical_mark_order_with_mixed_separators():
    for clean, broken, ordered in (
        ("ḉ", "c\u0301\u2063\u0327", "c\u0327\u2063\u0301"),
        ("ậ", "a\u0302\u2063\u0323", "a\u0323\u2063\u0302"),
    ):
        a, inside = accented(clean), accented(broken)
        mixed = inside.replace(" ", "\u2063")
        control = accented(ordered).replace(" ", "\u2063")
        for b in (inside, mixed, control):
            assert lexical(a, b) == lexical(b, a) == ([1.0], [1.0], [1.0])


def test_y7_alignment_preserves_boundaries_at_word_and_punctuation_edits():
    ch = "\u180b"

    def mixed_all(text):
        return ch.join(w[:2] + ch + w[2:] if len(w) > 2 else w for w in text.split())

    a = TEXT
    word_edit = a.replace("results and updating", "results new updating")
    punct_edit = a.replace("Tuesday", "(Tuesday)")
    for left, right, expected in (
        (a, word_edit, (0.8984, 0.1667)),
        (a, mixed_all(word_edit), (0.8984, 0.1667)),
        (mixed_all(word_edit), a, (0.8984, 0.1667)),
        (a, punct_edit, (0.8906, 1.0)),
        (mixed_all(a), punct_edit, (0.8906, 1.0)),
        (punct_edit, mixed_all(a), (0.8906, 1.0)),
    ):
        fuzzy, ngram = expected
        assert lexical(left, right) == ([], [fuzzy], [ngram])
        assert check([left], [right], show_progress=False).total_matches == 1


def test_y8_ngram_reads_parentheses_and_mixed_separators_symmetrically():
    plain = " ".join([*(f"left{i}" for i in range(6)), "middle", *(f"right{i}" for i in range(6))])
    a = plain.replace("middle", "(middle)")
    for ch in ("\u180b", "\u2009"):
        b = plain.replace(" ", ch).replace("middle", f"mid{ch}dle")
        for train, ev in (
            ([plain], [a]),
            ([a], [b]),
            ([b], [a]),
            ([a + " extra", a], [b]),
            ([a, plain], [b]),
            ([plain, a], [b]),
        ):
            assert sorted((j, s) for _, j, s in hits(train, ev, "ngram")) == [
                (j, 1.0) for j in range(len(train))
            ]
        assert hits([a, plain], [b], "ngram", ngram_max_count=2) == []


def split_cli(directory, name, rows, size=5, seed=1):
    source = write_jsonl(directory, name, rows)
    tr, ev = (directory / f"{name}-{side}.jsonl" for side in ("train", "eval"))
    reply = CliRunner().invoke(
        app,
        [
            "split",
            "--input",
            str(source),
            "--eval-size",
            str(size),
            "--methods",
            "ngram",
            "--seed",
            str(seed),
            "--no-progress",
            "--output-train",
            str(tr),
            "--output-eval",
            str(ev),
        ],
    )
    assert reply.exit_code == 0, reply.output
    return reply.stdout, *(
        [json.loads(line)["text"] for line in p.read_text().splitlines()] for p in (tr, ev)
    )


short = [" ".join([*(f"shortgram{i}" for i in range(11)), f"U{j}"]) for j in range(12)]
prefix = "\u180b".join(
    [*(f"left{i}" for i in range(6)), "middle", *(f"right{i}" for i in range(6))]
)


def capped(count):
    return [prefix + " " + " ".join(f"row{j}tail{i}" for i in range(20)) for j in range(count)]


def test_y9_unicode_punctuation_only_tokens_do_not_hide_residual_leakage(tmp_path):
    for i, suffix in enumerate(("", " !?!", " []", " …", " —", " 。", " ※", " ¿")):
        summary, tr, ev = split_cli(tmp_path, f"punct-{i}", [text + suffix for text in short])
        assert (len(tr), len(ev)) == (7, 5)
        assert f"100.0% near-duplicate overlap remains; {SHORT_REASON}" in summary
        assert {i for i, _, _ in hits(tr, ev, "fuzzy")} == set(range(5))
        assert hits(tr, ev, "ngram") == []

    summary, tr, ev = split_cli(
        tmp_path, "unicode-short-and-cap", [x + " 。" for x in short] + capped(12), 4, 2
    )
    assert f"50.0% near-duplicate overlap remains; {SHORT_REASON}" in summary
    assert f"50.0% n-gram overlap remains; {CAP_REASON}" in summary
    assert {i for i, _, _ in hits(tr, ev, "fuzzy")} == set(range(4))
    raised_cap = hits(tr, ev, "ngram", ngram_max_count=11)
    assert len(raised_cap) == 20
    assert {(i, s) for i, _, s in raised_cap} == {(0, 0.0476), (3, 0.0476)}


def test_y10_capped_and_short_exact_rows_have_separate_rates(tmp_path):
    for name, long_rows in (("disjoint", capped(12)), ("subset", [capped(1)[0]] * 12)):
        summary, tr, ev = split_cli(tmp_path, name, ["tiny exact short"] * 12 + long_rows, 4, 2)
        assert (len(tr), len(ev)) == (20, 4)
        assert {i for i, _, _ in hits(tr, ev, "exact")} == (
            {1, 2} if name == "disjoint" else {0, 1, 2, 3}
        )
        raised_cap = hits(tr, ev, "ngram", ngram_max_count=11)
        expected = 0.0476 if name == "disjoint" else 1.0
        assert len(raised_cap) == 20
        assert {(i, s) for i, _, s in raised_cap} == {(0, expected), (3, expected)}
        kind = "n-gram" if name == "disjoint" else "verbatim"
        assert (
            f"Residual leakage: 50.0% verbatim overlap remains; {SHORT_REASON} | "
            f"50.0% {kind} overlap remains; {CAP_REASON}"
        ) in summary


def _dashboard(path):
    if importlib.util.find_spec("streamlit") is None:
        return None
    from streamlit import __version__ as streamlit_version
    from streamlit.testing.v1 import AppTest

    if tuple(map(int, streamlit_version.split(".")[:2])) < (1, 66):
        return None
    app_path = Path(verascan.__file__).with_name("dashboard_app.py")
    view = AppTest.from_string(
        f"import runpy, sys\nsys.argv = {[str(app_path), str(path)]!r}\n"
        f"runpy.run_path({str(app_path)!r}, run_name='__main__')"
    ).run(timeout=25)
    assert not view.exception
    return view


def surfaces(directory, name, report: ContaminationReport):
    html_path, pdf_path, json_path = (
        directory / f"{name}.{ext}" for ext in ("html", "pdf", "json")
    )
    report.to_html(str(html_path))
    report.to_pdf(str(pdf_path))
    report.to_json(str(json_path))
    html = html_path.read_text()
    pdf = "\n".join(page.extract_text() for page in PdfReader(pdf_path).pages)
    rows = json.loads(json_path.read_text())["matches"]
    return html, pdf, rows, _dashboard(json_path)


def _dashboard_html(view, css_class):
    return next(x.proto.body for x in view.get("html") if f'class="{css_class}"' in x.proto.body)


def _assert_dashboard_cutoffs(view, expected):
    if view is not None:
        for cutoff, keeps_pair in expected:
            view.slider(key="score").set_value(cutoff).run(timeout=25)
            assert not view.exception
            assert any(f"{int(keeps_pair)} of 1 matching pairs" in x.value for x in view.caption)


def test_y11_deletion_only_diff_marks_the_actual_repeated_word(tmp_path):
    for name, a in (
        ("delete-final", TEXT + " the"),
        ("delete-middle", TEXT.replace("updating", "the updating")),
    ):
        report = scan([a], [TEXT], "fuzzy")
        html, pdf, _, view = surfaces(tmp_path, name, report)
        expected = (
            "records. <del>the</del>" if name == "delete-final" else "and <del>the</del> updating"
        )
        assert expected in html
        assert re.findall(r"<del>(.*?)</del>", html) == ["the"]
        pdf_diff = _diff(a, TEXT)
        assert re.findall(r"<strike>(.*?)</strike>", pdf_diff) == ["the"]
        assert expected.replace("del>", "strike>") in re.sub(r"</?font[^>]*>", "", pdf_diff)
        assert "Word-level differences" in pdf
        if view is not None:
            assert expected in _dashboard_html(view, "vs-diff")


def test_y12_diff_retains_numeric_decimal_and_percent_punctuation(tmp_path):
    a = "I paid 25 dollars for the same small replacement part in town yesterday afternoon."
    for name, value in (("decimal", ".25"), ("percent", "25%")):
        b = a.replace("25", value)
        html, pdf, _, view = surfaces(tmp_path, name, scan([a], [b], "fuzzy"))
        change = f"I paid <del>25</del> <ins>{value}</ins> dollars"
        assert change in html
        assert f"25 {value}" in pdf.split("Word-level differences")[-1]
        assert "<strike>25</strike>" in _diff(a, b)
        if view is not None:
            assert change in _dashboard_html(view, "vs-diff")


def test_y13_label_shows_fuzzy_cutoff_value(tmp_path):
    a, b = TEXT, TEXT.replace("The", "A", 1)
    report = scan([a], [b], "fuzzy", num_perm=832)
    html, pdf, rows, view = surfaces(tmp_path, "fuzzy-slider", report)
    raw = report.matches[0].raw_score
    assert rows[0]["score"] == 0.97 and rows[0]["raw_score"] == raw == 807 / 832
    assert f"Score: {raw}" in html
    assert str(raw) in pdf.split("Word-level differences")[0]
    assert f'class="vs-score">{raw}</span>' in match_table_html([dict(rows[0], benchmark="custom")])
    if view is not None:
        assert f'class="vs-score">{raw}</span>' in _dashboard_html(view, "vs-match-table")
    _assert_dashboard_cutoffs(view, ((0.96, True), (0.97, False)))
    for cutoff in (raw, nextafter(raw, 1), 0.97):
        expected = int(cutoff == raw)
        assert len(report.flagged(min_score=cutoff)) == expected
        assert len(scores([a], [b], "fuzzy", cutoff, num_perm=832)) == expected

    path = tmp_path / "fuzzy-legacy.json"
    data = report.to_dict()
    del data["matches"][0]["raw_score"]
    path.write_text(json.dumps(data))
    _assert_dashboard_cutoffs(_dashboard(path), ((0.97, True),))


def test_y14_semantic_report_filter_preserves_the_raw_cosine(semantic_stub, tmp_path):
    a, b = TEXT, TEXT.replace("the ", "a ", 1)
    raw = 0.9973956942558289
    semantic_stub["encode"] = lambda texts: np.asarray(
        [[raw, 0.0721] if text == b else [1.0, 0.0] for text in texts], dtype=np.float32
    )
    report = scan([a], [b], "semantic")
    html, pdf, rows, view = surfaces(tmp_path, "semantic-rounded", report)
    assert rows[0]["score"] == 0.9974 and rows[0]["raw_score"] == raw
    assert f"Score: {raw}" in html
    assert str(raw) in pdf.split("Word-level differences")[0]
    _assert_dashboard_cutoffs(view, ((0.99, True), (1.0, False)))
    for cutoff in (0.9973956942558289, 0.99739575, 0.9974):
        expected = int(cutoff == raw)
        assert len(report.flagged(min_score=cutoff)) == expected
        assert len(scores([a], [b], "semantic", cutoff)) == expected
    remapped = check([a], [a, b], methods=["exact", "semantic"], show_progress=False)
    assert [(m.eval_index, m.raw_score) for m in remapped.matches] == [(0, None), (1, raw)]


def test_y15_identical_semantic_pair_passes_the_perfect_cutoff(semantic_stub, tmp_path):
    a = "The specimen was measured and recorded in cabinet number 14."
    vector = np.ones(2, dtype=np.float32)
    vector /= np.linalg.norm(vector)
    assert 0.9999999 <= vector @ vector < 1.0
    semantic_stub["encode"] = lambda texts: np.stack([vector for _ in texts])
    report = scan([a], [a], "semantic")
    html, pdf, rows, view = surfaces(tmp_path, "semantic-perfect", report)
    assert rows[0]["score"] == rows[0]["raw_score"] == 1.0
    assert "Score: 1.0000" in html and "1.0000" in pdf
    _assert_dashboard_cutoffs(view, ((0.99, True), (1.0, True)))
    for cutoff in (0.9999, 0.9999998, 0.9999999, 1.0):
        assert scores([a], [a], "semantic", cutoff) == [1.0]
    assert len(report.flagged(min_score=1.0)) == 1
    assert scores([a], [a + " extra"], "semantic", 1.0) == []
