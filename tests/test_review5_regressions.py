"""Regression coverage for the VeraScan 0.6.5 near-variant hunt.

Each test pins one finding from that hunt. Semantic cases inject a fake
encoder so they run without the optional extras.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from pypdf import PdfReader
from typer.testing import CliRunner

import verascan
from verascan.cli import app
from verascan.dashboard_style import match_table_html
from verascan.engines.ngram import find_ngram_matches
from verascan.engines.semantic import find_semantic_matches
from verascan.pdf_report import _diff
from verascan.report import _word_diff_html, format_match_score, stored_similarity

runner = CliRunner()

_TUESDAY = "The committee published the quarterly contamination report on Tuesday."
_PHRASE = "unique contamination phrase alpha beta gamma"


def _pad(count: int, prefix: str = "word") -> str:
    return " ".join(f"{prefix}{index}" for index in range(count))


def _jsonl(path: Path, texts: list[str]) -> Path:
    path.write_text("".join(json.dumps({"text": text}) + "\n" for text in texts), encoding="utf-8")
    return path


def _pdf_text(path: Path) -> str:
    return "\n".join(page.extract_text() or "" for page in PdfReader(str(path)).pages)


def _orthogonal(texts: list[str]) -> np.ndarray:
    rows = []
    for text in texts:
        digest = hashlib.sha256(text.encode()).digest()
        vector = np.empty(len(digest) * 8, dtype=np.float32)
        for index, byte in enumerate(digest):
            for bit in range(8):
                vector[index * 8 + bit] = 1.0 if byte & (1 << bit) else -1.0
        vector /= np.linalg.norm(vector)
        rows.append(vector)
    return np.vstack(rows)


class _IndexFlatIP:
    def __init__(self, dim: int) -> None:
        self.vectors = np.zeros((0, dim), dtype=np.float32)

    def add(self, vectors: np.ndarray) -> None:
        self.vectors = np.asarray(vectors, dtype=np.float32)

    def search(self, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        queries = np.asarray(queries, dtype=np.float32)
        scores = queries @ self.vectors.T
        k = min(int(k), scores.shape[1])
        order = np.argsort(-scores, axis=1)[:, :k]
        top = np.take_along_axis(scores, order, axis=1)
        return top.astype(np.float32), order.astype(np.int64)


@pytest.fixture
def semantic_stub(monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    import verascan.engines.semantic as semantic

    state: dict[str, object] = {"encode": _orthogonal, "tokenize": None}
    transformers = ModuleType("sentence_transformers")
    faiss_mod = ModuleType("faiss")
    faiss_mod.IndexFlatIP = _IndexFlatIP  # type: ignore[attr-defined]

    class _Tokenizer:
        def encode(self, text: str, add_special_tokens: bool = False) -> list[str]:
            del add_special_tokens
            hook = state.get("tokenize")
            if callable(hook):
                return hook(text)
            return text.split()

        def decode(self, tokens: list[str]) -> str:
            return " ".join(tokens)

        def num_special_tokens_to_add(self, pair: bool = False) -> int:
            del pair
            return 2

    class SentenceTransformer:
        def __init__(self, name: str) -> None:
            self.name = name
            self.max_seq_length = 256
            self.tokenizer = state.get("tokenizer", _Tokenizer())

        def encode(self, texts: list[str], **_kwargs: object) -> np.ndarray:
            encoder = state["encode"]
            assert callable(encoder)
            return encoder(list(texts))

    transformers.SentenceTransformer = SentenceTransformer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", transformers)
    monkeypatch.setitem(sys.modules, "faiss", faiss_mod)
    monkeypatch.setattr(semantic, "_PROBED", False)
    monkeypatch.setattr(semantic, "_SEMANTIC_ERROR", None)
    return state


def _host(passage: str, pad_count: int = 40) -> str:
    return _pad(pad_count) + " " + passage


def _exact_score(train: str, evaluation: str) -> float | None:
    report = verascan.check([train], [evaluation], methods=["exact"], show_progress=False)
    if not report.matches:
        return None
    return report.matches[0].score


def test_one_ordinary_word_is_not_a_six_token_passage(semantic_stub: dict[str, object]) -> None:
    def tokenize(text: str) -> list[str]:
        pieces = {
            "uncharacteristically": ["un", "char", "act", "er", "ist", "ically"],
            "antidisestablishmentarianism": [
                "anti",
                "dis",
                "establish",
                "ment",
                "arian",
                "ism",
                "xx",
                "yy",
            ],
        }
        ids: list[str] = []
        for word in text.split():
            ids.extend(pieces.get(word, [word]))
        return ids

    semantic_stub["tokenize"] = tokenize
    for word in ("uncharacteristically", "antidisestablishmentarianism"):
        probed = find_semantic_matches([_host(word)], [word], threshold=0, show_progress=False)
        assert probed
        assert probed[0].score != pytest.approx(0.9999)
        assert probed[0].score < 0.85
        assert find_semantic_matches([_host(word)], [word], show_progress=False) == []

    six_copies = " ".join(["alpha"] * 6)
    contained = find_semantic_matches([_host(six_copies)], [six_copies], show_progress=False)
    assert contained[0].score == pytest.approx(0.9999)
    phrase = find_semantic_matches([_host(_PHRASE)], [_PHRASE], show_progress=False)
    assert phrase[0].score == pytest.approx(0.9999)
    five = " ".join(_PHRASE.split()[:5])
    assert find_semantic_matches([_host(five)], [five], show_progress=False) == []
    assert find_semantic_matches([_host("budget")], ["budget"], show_progress=False) == []


def test_one_word_edit_of_a_contained_passage_stays_above_the_threshold(
    semantic_stub: dict[str, object],
) -> None:
    del semantic_stub
    phrase_words = _PHRASE.split()
    passage = " ".join(f"sharedsentence{index}" for index in range(40))
    passage_words = passage.split()

    def edited(words: list[str], kind: str, index: int) -> str:
        changed = words.copy()
        if kind == "delete":
            del changed[index]
        elif kind == "insert":
            changed.insert(index, "EXTRA")
        elif kind == "swap":
            changed[index], changed[index + 1] = changed[index + 1], changed[index]
        else:
            changed[index] = "CHANGED"
        return " ".join(changed)

    def verbatim_subspan(query: str, host: str) -> bool:
        needle = query.lower().split()
        haystack = host.lower().split()
        span = len(needle)
        return any(
            haystack[start : start + span] == needle for start in range(len(haystack) - span + 1)
        )

    for words in (phrase_words, passage_words):
        host = _host(" ".join(words))
        for kind, index in (
            ("delete", 0),
            ("delete", len(words) // 2),
            ("delete", len(words) - 1),
            ("insert", 0),
            ("insert", len(words) // 2),
            ("insert", len(words)),
            ("swap", 0),
            ("swap", len(words) // 2),
            ("substitute", len(words) // 2),
        ):
            query = edited(words, kind, index)
            matches = find_semantic_matches([host], [query], show_progress=False)
            # An edge deletion leaves the other words in order. Six or more of
            # those tokens are a contained passage and keep 0.9999. Fewer are
            # the same pair as hosting that shorter text, which stays unmatched.
            if kind == "delete" and verbatim_subspan(query, host):
                if len(query.split()) >= 6:
                    assert len(matches) == 1
                    assert matches[0].score == pytest.approx(0.9999)
                else:
                    assert matches == []
                continue
            assert len(matches) == 1
            assert matches[0].score >= 0.95
            assert matches[0].score < 0.9999

    host = _host(_PHRASE)
    for query in (_PHRASE.replace("alpha", "alpah"), _PHRASE.replace("gamma", "gamma.")):
        matches = find_semantic_matches([host], [query], show_progress=False)
        assert len(matches) == 1
        assert matches[0].score >= 0.95
        assert matches[0].score < 0.9999

    doubled = phrase_words.copy()
    doubled[1] = "CHANGED"
    doubled[4] = "OTHER"
    assert find_semantic_matches([host], [" ".join(doubled)], show_progress=False) == []

    equal = " ".join(f"eq{index}" for index in range(40))
    equal_words = equal.split()
    equal_words[10] = "CHANGED"
    held = find_semantic_matches([equal], [" ".join(equal_words)], threshold=0, show_progress=False)
    assert held
    assert held[0].score < 0.85
    assert held[0].score != pytest.approx(0.95)


def test_two_word_piece_of_a_split_passage_clears_the_threshold(
    semantic_stub: dict[str, object],
) -> None:
    del semantic_stub
    words = _PHRASE.split()
    for cut in (2, 4):
        documents = [" ".join(words[:cut]), " ".join(words[cut:])]
        matches = find_semantic_matches(documents, [_PHRASE], show_progress=False)
        assert {match.train_index for match in matches} == {0, 1}
        assert all(0.90 <= match.score < 0.9999 for match in matches)

    passage = " ".join(f"longword{index}" for index in range(40))
    parts = passage.split()
    covered = find_semantic_matches(
        [" ".join(parts[:2]), " ".join(parts[2:])], [passage], show_progress=False
    )
    assert {match.train_index for match in covered} == {0, 1}
    assert all(match.score >= 0.90 for match in covered)

    for documents in (
        [" ".join(words[:5]), words[5]],
        [words[0], " ".join(words[1:])],
    ):
        matches = find_semantic_matches(documents, [_PHRASE], show_progress=False)
        short_index = 0 if len(documents[0].split()) == 1 else 1
        assert all(match.train_index != short_index for match in matches)


def test_confusable_letters_outside_the_cyrillic_set_do_not_scan_clean() -> None:
    marked = _TUESDAY.replace("Tuesday.", "Tuesday afternoon, marked ok.")
    replacements = (
        (_TUESDAY, "e", "\u0454"),
        (_TUESDAY, "o", "\u03bf"),
        (_TUESDAY, "a", "\u0251"),
        (_TUESDAY, "i", "\u03b9"),
        (_TUESDAY, "i", "\u0131"),
        (_TUESDAY, "m", "\u043c"),
        (marked, "k", "\u043a"),
        (_TUESDAY, "n", "\u043f"),
        (_TUESDAY, "a", "\u0430"),
    )
    for source, letter, replacement in replacements:
        variant = source.replace(letter, replacement)
        assert variant != source
        report = verascan.check([source], [variant], show_progress=False)
        assert report.contamination_rate == 1.0
        assert _exact_score(source, variant) == 1.0

    plain = "The committee published it."
    turkish = "The comm\u0130ttee published it."
    assert verascan.check([plain], [turkish], show_progress=False).contamination_rate == 1.0
    assert _exact_score(plain, turkish) == 1.0


def test_format_character_used_inside_a_word_and_as_spaces_does_not_scan_clean() -> None:
    afternoon = _TUESDAY.replace("Tuesday.", "Tuesday afternoon.")
    for mark in ("\u200b", "\u2060"):
        mixed = _TUESDAY.replace(" ", mark).replace("published", f"pub{mark}lished")
        assert verascan.check([_TUESDAY], [mixed], show_progress=False).contamination_rate == 1.0
        assert _exact_score(_TUESDAY, mixed) == 1.0

    single_role = (
        (_TUESDAY, _TUESDAY.replace(" ", " \u200b")),
        (_TUESDAY, _TUESDAY.replace(" ", "\u200b")),
        (afternoon, afternoon.replace(" ", "\u2060")),
        (_TUESDAY, _TUESDAY.replace("published", "pub\u200blished")),
    )
    for source, variant in single_role:
        assert _exact_score(source, variant) == 1.0

    for train, evaluation in (("the cat", "thecat"), ("ab c", "a bc"), ("published", "pub lished")):
        assert _exact_score(train, evaluation) is None


def test_no_break_space_inside_a_word_does_not_scan_clean() -> None:
    for mark in ("\u00a0", "\u202f", "\u2009", "\u200a", "\u2007", "\u3000"):
        variant = _TUESDAY.replace("published", f"pub{mark}lished")
        report = verascan.check([_TUESDAY], [variant], show_progress=False)
        assert report.contamination_rate == 1.0
        assert _exact_score(_TUESDAY, variant) == 1.0
    assert _exact_score(_TUESDAY, _TUESDAY.replace(" ", "\u00a0")) == 1.0


def test_twelve_word_near_copies_are_not_zero_residual(tmp_path: Path) -> None:
    rows = [
        " ".join([f"shortgram{index}" for index in range(11)] + [f"U{row}"]) for row in range(12)
    ]
    source = _jsonl(tmp_path / "twelve.jsonl", rows)
    result = runner.invoke(
        app,
        [
            "split",
            "--input",
            str(source),
            "--eval-size",
            "5",
            "--methods",
            "ngram",
            "--seed",
            "1",
            "--no-progress",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Residual leakage: 0.0%" not in result.stdout
    assert "near-duplicate overlap remains" in result.stdout
    assert "ngram cannot compare rows shorter than 13 words" in result.stdout

    train, evaluation = verascan.split(
        rows, eval_size=5, methods=["ngram"], seed=1, show_progress=False
    )
    assert (
        verascan.check(train, evaluation, methods=["ngram"], show_progress=False).total_matches == 0
    )
    assert (
        verascan.check(train, evaluation, methods=["fuzzy"], show_progress=False).total_matches > 0
    )


def test_short_exact_copy_does_not_hide_capped_long_near_copies(tmp_path: Path) -> None:
    rows = ["too short row"] * 12 + [
        " ".join([f"word{index}" for index in range(20)] + [f"tail{row}"]) for row in range(12)
    ]
    source = _jsonl(tmp_path / "mix.jsonl", rows)
    result = runner.invoke(
        app,
        [
            "split",
            "--input",
            str(source),
            "--eval-size",
            "4",
            "--methods",
            "ngram",
            "--seed",
            "2",
            "--no-progress",
        ],
    )
    assert result.exit_code == 0, result.output
    assert (
        "Residual leakage: 50.0% verbatim overlap remains; "
        "ngram cannot compare rows shorter than 13 words | "
        "50.0% n-gram overlap remains; ngram dropped grams appearing in at least 10 training rows"
    ) in result.stdout

    train, evaluation = verascan.split(
        rows, eval_size=4, methods=["ngram"], seed=2, show_progress=False
    )
    assert any(row == "too short row" for row in evaluation)
    assert any(len(row.split()) >= 13 for row in evaluation)
    assert (
        verascan.check(train, evaluation, methods=["ngram"], show_progress=False).total_matches == 0
    )


def test_almost_complete_ngram_overlap_is_not_stored_as_perfect() -> None:
    words = [f"g{index}" for index in range(20012)]
    train = " ".join(words)
    evaluation = " ".join([*words[:-1], "CHANGED"])
    changed = find_ngram_matches([train], [evaluation], show_progress=False)
    assert len(changed) == 1
    assert changed[0].score == pytest.approx(0.9999)
    assert changed[0].score < 1.0
    assert format_match_score(changed[0].score) == "0.9999"
    identical = find_ngram_matches([train], [train], show_progress=False)
    assert identical[0].score == 1.0
    assert format_match_score(identical[0].score) == "1.0000"


def test_stored_perfect_score_does_not_strike_folded_characters(tmp_path: Path) -> None:
    folded = (
        _TUESDAY.replace("a", "\u0430"),
        _TUESDAY.replace("published", "pub\u200blished"),
        "caf\u00e9",
    )
    trains = (_TUESDAY, _TUESDAY, "cafe\u0301")
    for train, evaluation in zip(trains, folded):
        assert _exact_score(train, evaluation) == 1.0
        html = _word_diff_html(train, evaluation)
        pdf = _diff(train, evaluation)
        assert "<del>" not in html
        assert "<ins>" not in html
        assert "<strike>" not in pdf

    words = [f"alpha{index}" for index in range(13)]
    train = " ".join(words)
    evaluation = " ".join([*words[:-1], "alpha12,"])
    matches = find_ngram_matches([train], [evaluation], show_progress=False)
    assert len(matches) == 1
    assert matches[0].score == 1.0
    assert "<del>" not in _word_diff_html(train, evaluation)
    assert "<strike>" not in _diff(train, evaluation)
    report = verascan.check([train], [evaluation], methods=["ngram"], show_progress=False)
    html_path = tmp_path / "comma.html"
    report.to_html(str(html_path))
    assert "Score: 1.0000" in html_path.read_text(encoding="utf-8")


def test_match_label_is_not_below_the_admitting_threshold(
    semantic_stub: dict[str, object], tmp_path: Path
) -> None:
    requested = {"score": 0.99990005}

    def encode(texts: list[str]) -> np.ndarray:
        value = float(np.float32(requested["score"]))
        rows = [[value, 0.0] if text == "query" else [1.0, 0.0] for text in texts]
        return np.asarray(rows, dtype=np.float32)

    semantic_stub["encode"] = encode
    first_label = ""
    for cosine in (0.99990005, 0.9999001, 0.99990015, 0.9999002):
        requested["score"] = cosine
        threshold = float(np.float32(cosine))
        report = verascan.check(
            ["doc"],
            ["query"],
            methods=["semantic"],
            threshold=threshold,
            show_progress=False,
        )
        assert report.matches
        assert report.matches[0].score == pytest.approx(threshold)
        assert report.flagged(min_score=threshold)
        label = format_match_score(report.matches[0].score)
        assert label != "0.9999"
        assert float(label) >= report.matches[0].score
        assert not label.startswith("1")
        if cosine == 0.99990005:
            first_label = label

    requested["score"] = 0.99990005
    report = verascan.check(
        ["doc"],
        ["query"],
        methods=["semantic"],
        threshold=float(np.float32(0.99990005)),
        show_progress=False,
    )
    html_path = tmp_path / "label.html"
    report.to_html(str(html_path))
    assert f"Score: {first_label}" in html_path.read_text(encoding="utf-8")
    pdf_path = tmp_path / "label.pdf"
    report.to_pdf(str(pdf_path))
    assert first_label in _pdf_text(pdf_path)

    assert stored_similarity(0.99994, 0.99994) == pytest.approx(0.99994)
    assert format_match_score(stored_similarity(0.99994, 0.99994)) != "0.9999"
    assert float(format_match_score(0.99994)) >= 0.99994
    held = stored_similarity(0.999991, 0.999991)
    assert held == pytest.approx(0.999991)
    assert float(format_match_score(held)) >= held
    assert format_match_score(0.99995) != "1.0000"
    assert format_match_score(1.0) == "1.0000"
    assert format_match_score(0.95) == "0.9500"
    assert format_match_score(0.9999) == "0.9999"


def test_extra_word_does_not_strike_a_copy_both_sides_contain() -> None:
    cases = (
        ("ALPHA the the", "the ALPHA the EXTRA", "EXTRA"),
        ("aa bb aa bb aa bb", "bb aa bb aa bb aa EXTRA", "EXTRA"),
        (" ".join(["aa", "bb"] * 600), " ".join(["bb", "aa"] * 600) + " zz", "zz"),
    )
    for train, evaluation, extra in cases:
        html = _word_diff_html(train, evaluation)
        pdf = _diff(train, evaluation)
        assert "<del>" not in html
        assert f"<ins>{extra}</ins>" in html
        assert "<strike>" not in pdf
        assert extra in pdf

    replaced = _word_diff_html("red red blue red", "red blue red green")
    assert replaced.count("<del>") == 1
    assert "<del>red</del>" in replaced
    assert "<ins>green</ins>" in replaced
    assert "<strike>red</strike>" in _diff("red red blue red", "red blue red green")

    for train, evaluation in (
        ("ALPHA the the", "the ALPHA the"),
        ("aa bb aa bb aa bb", "bb aa bb aa bb aa"),
        ("red red blue red", "red blue red red"),
    ):
        assert "<del>" not in _word_diff_html(train, evaluation)
        assert "<ins>" not in _word_diff_html(train, evaluation)
        assert "<strike>" not in _diff(train, evaluation)

    emoji = _word_diff_html("alpha beta", "alpha beta\U0001f600")
    assert emoji.count("<del>") == 1
    assert "<del>beta</del>" in emoji
    assert "<ins>beta\U0001f600</ins>" in emoji


def test_lexical_rescue_rises_with_the_threshold(semantic_stub: dict[str, object]) -> None:
    del semantic_stub
    words = _PHRASE.split()
    words[3] = "CHANGED"
    edited = " ".join(words)
    host = _host(_PHRASE)
    documents = [" ".join(_PHRASE.split()[:3]), " ".join(_PHRASE.split()[3:])]
    for threshold in (0.85, 0.90, 0.95, 0.96, 0.9999):
        verbatim = find_semantic_matches(
            [host], [_PHRASE], threshold=threshold, show_progress=False
        )
        assert len(verbatim) == 1
        assert verbatim[0].score == pytest.approx(0.9999)
        one_edit = find_semantic_matches([host], [edited], threshold=threshold, show_progress=False)
        assert len(one_edit) == 1
        assert one_edit[0].score == pytest.approx(max(0.95, threshold))
        assert one_edit[0].score < 1.0
        split = find_semantic_matches(
            documents, [_PHRASE], threshold=threshold, show_progress=False
        )
        assert len(split) == 2
        assert all(match.score == pytest.approx(max(0.90, threshold)) for match in split)
        assert all(match.score < 1.0 for match in split)

    for threshold in (0.9999000000000001, 1.0):
        assert (
            find_semantic_matches([host], [_PHRASE], threshold=threshold, show_progress=False) == []
        )
        assert (
            find_semantic_matches([host], [edited], threshold=threshold, show_progress=False) == []
        )
        assert (
            find_semantic_matches(documents, [_PHRASE], threshold=threshold, show_progress=False)
            == []
        )
        identical = find_semantic_matches([host], [host], threshold=threshold, show_progress=False)
        assert identical[0].score == 1.0


def test_ngram_folds_a_copy_exact_scores_at_one() -> None:
    plain = " ".join(f"sharedword{index}" for index in range(20))
    for variant in (plain.replace("a", "\u0430"), plain.replace(" ", "\u200b")):
        report = verascan.check([plain], [variant], show_progress=False)
        assert report.contamination_rate == 1.0
        assert _exact_score(plain, variant) == 1.0
        ngram = verascan.check([plain], [variant], methods=["ngram"], show_progress=False)
        assert ngram.contamination_rate == 1.0
        assert ngram.matches[0].score == 1.0

    folded = _TUESDAY.replace("a", "\u0430")
    assert len(_TUESDAY.split()) < 13
    assert (
        verascan.check([_TUESDAY], [folded], methods=["ngram"], show_progress=False).total_matches
        == 0
    )
    assert _exact_score(_TUESDAY, folded) == 1.0

    shared = " ".join(f"capword{index}" for index in range(13))
    train = [shared + f" d{index}" for index in range(10)]
    evaluation = (shared + " eval").replace("a", "\u0430")
    assert find_ngram_matches(train, [evaluation], max_count=10, show_progress=False) == []
    kept = find_ngram_matches(train, [evaluation], max_count=11, show_progress=False)
    # The folded gram is shared by every training row, so each row matches.
    assert len(kept) == len(train)
    assert {match.train_index for match in kept} == set(range(len(train)))
    assert all(match.score == pytest.approx(0.5) for match in kept)


def test_dashboard_score_bar_is_not_full_below_one() -> None:
    def bar(score: float) -> str:
        html = match_table_html(
            [
                {
                    "score": score,
                    "eval_index": 0,
                    "train_index": 1,
                    "method": "semantic",
                    "benchmark": "custom",
                    "train_text": "train",
                    "eval_text": "eval",
                }
            ]
        )
        return html

    assert "0.9949" in bar(0.9949) and "width:99%" in bar(0.9949)
    assert "0.9950" in bar(0.995) and "width:99%" in bar(0.995)
    assert "0.9999" in bar(0.9999) and "width:99%" in bar(0.9999)
    assert "1.0000" in bar(1.0) and "width:100%" in bar(1.0)
    assert "0.8500" in bar(0.85) and "width:85%" in bar(0.85)
    assert "width:100%" not in bar(0.995)
    assert "width:100%" not in bar(0.9999)
