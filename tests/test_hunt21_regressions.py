"""Regression coverage for the six VeraScan 0.7.12 hunt21 findings."""

from __future__ import annotations

import json
import sys
from decimal import Decimal, FloatOperation, Inexact, localcontext
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest
from typer.testing import CliRunner

from tests.test_hunt18_regressions import _write_jsonl
from tests.test_review4_regressions import _IndexFlatIP
from verascan import ContaminationReport, MatchRecord, check, gpu_audit, split
from verascan.cli import app
from verascan.dashboard import load_report, report_metrics

_TRAIN = ["atgwkfhhuomwvsnbmwsnyvwbfociwfoqprtyabpkj"]
_EVAL = ["atgwkfhhuomwvsnbmwsnyvwbfowiwfoqprtyabpkj"]
_FUZZY_OPTIONS = dict(methods=["fuzzy"], show_progress=False)


def test_h21_01_fractional_cutoff_replay_preserves_scores(tmp_path):
    cutoff = Fraction(27583646997718813, 36028797018963968)
    original = check(_TRAIN, _EVAL, threshold=cutoff, **_FUZZY_OPTIONS)
    assert original.total_matches == 1
    assert original.matches[0].raw_score == 0.765625
    assert original.matches[0].score >= cutoff
    path = tmp_path / "report.json"
    original.to_json(path)
    saved = load_report(path)["threshold"]
    assert type(saved) is float
    assert check(_TRAIN, _EVAL, threshold=saved, **_FUZZY_OPTIONS).matches == original.matches


def test_h21_01_decimal_and_cli_cutoffs_preserve_same_scores(tmp_path):
    literal = "0.765600000000000000001"
    with localcontext() as context:
        context.traps[FloatOperation] = True
        context.clear_flags()
        original = check(_TRAIN, _EVAL, threshold=Decimal(literal), **_FUZZY_OPTIONS)
        path = tmp_path / "report.json"
        result = CliRunner().invoke(
            app,
            [
                "check",
                "--train",
                _write_jsonl(tmp_path / "train.jsonl", _TRAIN),
                "--eval",
                _write_jsonl(tmp_path / "eval.jsonl", _EVAL),
                "--methods",
                "fuzzy",
                "--no-progress",
                f"--threshold={literal}",
                "--output-json",
                str(path),
            ],
        )
        assert result.exit_code == 0, result.output
        assert load_report(path)["matches"] == original.to_dict()["matches"]
        assert original.total_matches == 1
        assert not context.flags[FloatOperation]


@pytest.mark.parametrize(
    "size",
    [2**1022 + 2**967, 2**1022, 2**1022 - 2**967],
    ids=["subnormal-rounds-up", "smallest-normal", "above-normal"],
)
def test_h21_02_rate_uses_exact_normal_boundary(tmp_path, size):
    report = ContaminationReport(
        train_size=1,
        eval_size=size,
        methods_used=["exact"],
        matches=[MatchRecord(0, 0, "alpha", "alpha", 1.0, "exact")],
    )
    assert 1 / size == sys.float_info.min
    subnormal = Fraction(1, size) < Fraction(sys.float_info.min)
    expected = Decimal(1) / size if subnormal else 1 / size
    path = tmp_path / "report.json"
    with localcontext() as context:
        context.prec = 5
        context.Emin = -100
        context.traps[Inexact] = True
        context.traps[FloatOperation] = True
        assert type(report.contamination_rate) is type(expected)
        assert report.contamination_rate == expected
        report.to_json(path)
        data = load_report(path)
        assert type(data["contamination_rate"]) is type(expected)
        assert data["contamination_rate"] == expected
        assert report_metrics(data) == (1, expected, "Low")


@pytest.mark.parametrize("cutoff", [Decimal("-0"), Decimal("-0.0"), Decimal("-0E+12"), Decimal(0)])
def test_h21_03_decimal_zero_cutoff_roundtrip_preserves_sign(tmp_path, cutoff):
    original = check(["alpha"], ["beta"], threshold=cutoff, **_FUZZY_OPTIONS)
    path = tmp_path / "report.json"
    original.to_json(path)
    saved = load_report(path)["threshold"]
    assert isinstance(saved, Decimal) and saved.is_zero()
    assert saved.is_signed() == cutoff.is_signed()
    exported = json.loads(path.read_text(encoding="utf-8"), parse_float=Decimal)
    assert Decimal(exported["threshold"]).is_signed() == cutoff.is_signed()
    assert check(["alpha"], ["beta"], threshold=saved, **_FUZZY_OPTIONS).matches == original.matches


@pytest.fixture
def embedding_stub(monkeypatch):
    class Model:
        def __init__(self, *args, **kwargs):
            pass

        def encode(self, texts, *, batch_size, **kwargs):
            assert type(batch_size) is int
            return [[1.0, 0.0] for _ in texts]

    class BatchedIndex(_IndexFlatIP):
        def add(self, vectors):
            self.vectors = np.concatenate((self.vectors, np.asarray(vectors, dtype=np.float32)))

    monkeypatch.setitem(
        sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=Model)
    )
    monkeypatch.setitem(sys.modules, "faiss", SimpleNamespace(IndexFlatIP=BatchedIndex))
    monkeypatch.setattr("verascan.engines.semantic._PROBED", False)
    monkeypatch.setattr("verascan.engines.semantic._SEMANTIC_ERROR", None)
    monkeypatch.setattr("verascan.gpu.cuda_info", lambda device: {"index": 0})


@pytest.mark.parametrize("method", ["fuzzy", "semantic", "gpu"])
def test_h21_04_decimal_cutoff_works_with_float_operation_trap(method, embedding_stub):
    cutoff = Decimal("0.5")

    def scan(threshold):
        if method == "gpu":
            return gpu_audit(
                ["alpha"],
                benchmarks="gsm8k",
                synthetic=True,
                max_eval=1,
                threshold=threshold,
                show_progress=False,
            )
        return check(
            ["alpha"], ["alpha"], methods=[method], threshold=threshold, show_progress=False
        )

    expected = scan(cutoff)
    assert expected.total_matches == 1
    with localcontext() as context:
        context.traps[FloatOperation] = True
        context.clear_flags()
        report = scan(cutoff)
        assert report.matches == expected.matches
        assert report.flagged(min_score=cutoff) == report.matches
        assert not context.flags[FloatOperation]


def test_h21_04_decimal_cutoff_keeps_exact_score_order_under_trap():
    cutoff = Decimal("0.765625")
    stricter = Decimal("0.765625000000000000001")
    with localcontext() as context:
        context.traps[FloatOperation] = True
        context.clear_flags()
        report = check(_TRAIN, _EVAL, threshold=cutoff, **_FUZZY_OPTIONS)
        assert report.total_matches == 1
        assert report.flagged(min_score=cutoff) == report.matches
        assert report.flagged(min_score=stricter) == []
        assert check(_TRAIN, _EVAL, threshold=stricter, **_FUZZY_OPTIONS).matches == []
        assert not context.flags[FloatOperation]


@pytest.mark.parametrize("size", [True, False, np.bool_(True), np.bool_(False)])
def test_h21_05_split_rejects_boolean_eval_sizes(size):
    with pytest.raises(TypeError, match="eval_size must be float or int"):
        split(["alpha", "beta"], methods=["exact"], eval_size=size)


@pytest.mark.parametrize("size", [np.int64(1), np.uint64(1)])
def test_h21_06_gpu_accepts_numpy_integer_batch_sizes(size, embedding_stub):
    options = dict(benchmarks="gsm8k", synthetic=True, max_eval=1, show_progress=False)
    assert split(["alpha", "beta"], methods=["semantic"], eval_size=0, batch_size=size)[1] == []
    assert gpu_audit([], batch_size=size, **options).eval_size == 1
    expected = gpu_audit(["alpha", "beta"], batch_size=1, **options)
    report = gpu_audit(["alpha", "beta"], batch_size=size, **options)
    assert expected.total_matches == 2
    assert report.matches == expected.matches
    limited = gpu_audit(
        ["alpha", "beta"], batch_size=size, max_train=size, **{**options, "max_eval": size}
    )
    assert limited.train_size == limited.eval_size == limited.total_matches == 1


@pytest.mark.parametrize("size", [True, np.bool_(True), np.timedelta64(1, "ns"), 1.0, np.int64(0)])
def test_h21_06_gpu_rejects_invalid_batch_sizes_before_probe(size, monkeypatch):
    def unexpected_probe(device):
        pytest.fail(f"Unexpected CUDA probe for {device}")

    monkeypatch.setattr("verascan.gpu.cuda_info", unexpected_probe)
    with pytest.raises(ValueError, match="batch_size must be a positive integer"):
        gpu_audit([], batch_size=size, benchmarks="gsm8k", synthetic=True, show_progress=False)
