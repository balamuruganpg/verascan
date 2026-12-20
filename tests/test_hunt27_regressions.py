"""Regression coverage for the five VeraScan 0.7.18 hunt27 findings."""

from __future__ import annotations

import math
import re
import sys
from decimal import Decimal, FloatOperation, Inexact, localcontext
from types import SimpleNamespace

import numpy as np
import pytest

from verascan import AuditReport, ContaminationReport, MatchRecord, check, split
from verascan.dashboard import load_report
from verascan.engines import semantic
from verascan.loaders import load_eval_payload
from verascan.split import _split_loaded


@pytest.mark.parametrize("chunk_size", [1, 4096])
@pytest.mark.parametrize("above_cutoff", [False, True])
def test_h27_01_semantic_window_identity_is_symmetric(monkeypatch, chunk_size, above_cutoff):
    cosine = np.float32("0.9995")
    if above_cutoff:
        cosine = np.nextafter(cosine, np.float32(1))
    c = float(cosine)

    class Tokenizer:
        def encode(self, text, **kwargs):
            return text.split()

        def decode(self, tokens):
            return " ".join(tokens)

    class Model:
        max_seq_length = 2
        tokenizer = Tokenizer()

        def __init__(self, *args, **kwargs):
            pass

        def encode(self, texts, **kwargs):
            return np.array([
                [c, math.sqrt(1 - c*c)] if text == "green yellow" else [1, 0]
                for text in texts
            ], dtype=np.float32)

    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=Model))
    monkeypatch.setitem(sys.modules, "faiss", SimpleNamespace())
    monkeypatch.setattr(semantic, "_PROBED", False)
    monkeypatch.setattr(semantic, "_SEMANTIC_ERROR", None)
    monkeypatch.setattr(semantic, "_SIM_CHUNK", chunk_size)

    long = "red blue green yellow"
    short = "orange purple"
    expected_score = 1.0 if above_cutoff else 0.9999
    options = dict(methods=["semantic"], show_progress=False)
    for train, evaluation in ((long, short), (short, long)):
        report = check([train], [evaluation], threshold=0.0, **options)
        assert [m.raw_score for m in report.matches] == [expected_score]
        assert [m.score for m in report.matches] == [expected_score]
        assert check([train], [evaluation], threshold=1.0, **options).total_matches == int(above_cutoff)
    for seed in (0, 1):
        train, evaluation = split([long, short], eval_size=1, threshold=1.0, seed=seed, **options)
        assert (len(train), len(evaluation)) == ((2, 0) if above_cutoff else (1, 1))


@pytest.mark.parametrize(
    ("num_perm", "score", "rate", "residual"),
    [
        (2, 0.5, 1.0, "100.0% near-duplicate overlap remains; ngram cannot compare rows shorter than 13 words"),
        (128, 0.25, 0.0, "0.0% with ngram on retained rows"),
    ],
)
def test_h27_02_ngram_residual_uses_configured_permutations(num_perm, score, rate, residual):
    rows = ["abcdefghij" + "Z" * 16, "abcdefghijklmnopqrstuvwxyz"]
    train, evaluation, summary = _split_loaded(
        load_eval_payload(rows), eval_size=1, methods=["ngram"], threshold=0.3,
        column="text", seed=0, move_to="train", output_train=None,
        output_eval=None, num_perm=num_perm,
    )
    assert (len(train), len(evaluation)) == (1, 1)
    options = dict(methods=["fuzzy"], num_perm=num_perm, show_progress=False)
    assert check(train, evaluation, threshold=0.0, **options).matches[0].raw_score == score
    assert check(train, evaluation, threshold=0.3, **options).contamination_rate == rate
    assert next(line.strip() for line in summary.summary().splitlines() if "Residual leakage" in line) == (
        f"Residual leakage: {residual}"
    )


@pytest.mark.parametrize("num_perm,error", [(1, ValueError), (2.5, TypeError)])
def test_h27_02_ngram_residual_validates_permutations_before_partition(num_perm, error):
    with pytest.raises(error, match="MinHash permutations|num_perm"):
        split(["alpha"], eval_size=1, methods=["ngram"], num_perm=num_perm)


@pytest.mark.parametrize("field", ["score", "raw_score"])
@pytest.mark.parametrize("literal", ["0.3", "0.3000", "1", "-0"])
def test_h27_03_decimal_match_score_roundtrip_preserves_membership(tmp_path, field, literal):
    cutoff = Decimal(literal)
    matches = []
    for index, value in enumerate((cutoff, float(cutoff))):
        fields = dict(eval_index=index, train_index=0, eval_text="alpha", train_text="beta",
                      method="fuzzy", score=0.3)
        fields[field] = value
        matches.append(MatchRecord(**fields))
    report = ContaminationReport(
        train_size=1, eval_size=2, methods_used=["fuzzy"], threshold=cutoff, matches=matches,
    )
    path = tmp_path / "report.json"
    with localcontext() as context:
        context.prec = 3
        context.traps[FloatOperation] = context.traps[Inexact] = True
        context.clear_flags()
        expected = [m.eval_index for m in report.flagged(min_score=cutoff)]
        assert expected == ([0] if literal in {"0.3", "0.3000"} else [0, 1])
        report.to_json(path)
        data = load_report(path)
        assert data["threshold"].as_tuple() == cutoff.as_tuple()
        assert data["matches"][0][field].as_tuple() == cutoff.as_tuple()
        assert type(data["matches"][1][field]) is float
        replay = ContaminationReport(
            train_size=data["train_size"], eval_size=data["eval_size"],
            threshold=data["threshold"], methods_used=data["methods_used"],
            matches=[MatchRecord(**row) for row in data["matches"]],
        )
        assert [m.eval_index for m in replay.flagged(min_score=replay.threshold)] == expected
        assert not any(context.flags.values())


@pytest.mark.parametrize("field", ["score", "raw_score"])
@pytest.mark.parametrize(
    ("value", "message"),
    [
        (Decimal("1e-400"), "underflows the supported JSON float range"),
        (Decimal("1.00000000000000001"), "between"),
        (Decimal("-1.00000000000000001"), "between"),
        (Decimal("sNaN"), "between"),
    ],
)
def test_h27_04_invalid_match_numbers_preserve_destination(tmp_path, field, value, message):
    path = tmp_path / "report.json"
    fields = dict(eval_index=0, train_index=0, eval_text="alpha", train_text="beta",
                  method="fuzzy", score=0.3)
    fields[field] = value
    report = ContaminationReport(
        train_size=1, eval_size=1, threshold=0, methods_used=["fuzzy"],
        matches=[MatchRecord(**fields)],
    )
    path.write_text("KEEP", encoding="utf-8")
    with localcontext() as context:
        context.prec = 3
        context.traps[FloatOperation] = context.traps[Inexact] = True
        context.clear_flags()
        with pytest.raises(ValueError, match=f"{field}.*{message}"):
            report.to_json(path)
        assert path.read_text(encoding="utf-8") == "KEEP"
        assert not any(context.flags.values())


@pytest.mark.parametrize("synthetic", [False, True])
def test_h27_05_benchmark_filter_badges_count_pairs(tmp_path, synthetic):
    report = AuditReport(
        train_size=2, eval_size=1, methods_used=["exact"], benchmarks=["gsm8k", "mmlu"],
        eval_records=[{"benchmark": "gsm8k", "synthetic": synthetic}],
        matches=[MatchRecord(0, i, "alpha", "alpha", 1.0, "exact") for i in range(2)],
    )
    label = "gsm8k (synthetic)" if synthetic else "gsm8k"
    path = tmp_path / "report.html"
    report.to_html(path)
    rendered = path.read_text(encoding="utf-8")
    assert report.benchmark_counts == {label: 1, "mmlu": 0}
    assert len(report.by_benchmark()[label]) == 2
    assert report.contamination_rate == 1.0
    assert f"<span class='badge badge-benchmark'>{label}: 1</span>" in rendered
    assert len(re.findall(r"class='match-card'[^>]*data-benchmark='0'", rendered)) == 2
    assert "All Benchmarks <span class='count-chip'>2</span>" in rendered
    assert f"{label} <span class='count-chip'>2</span>" in rendered
    assert "mmlu <span class='count-chip'>0</span>" in rendered
