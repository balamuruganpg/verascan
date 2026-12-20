"""Regression coverage for the three VeraScan 0.7.21 hunt30 findings."""

from __future__ import annotations

import json
import sys
from decimal import Decimal, FloatOperation, Inexact, localcontext
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from tests.test_hunt18_regressions import _run_dashboard
from tests.test_review4_regressions import _IndexFlatIP
from verascan import AuditReport, ContaminationReport, MatchRecord, check, gpu_audit
from verascan.benchmarks import SYNTHETIC_BENCHMARKS
from verascan.dashboard import load_report, report_metrics
from verascan.engines import semantic
from verascan.report import format_contamination_rate


@pytest.mark.parametrize("cutoff", [0.85, 1.0])
def test_h30_01_gpu_identical_text_scores_one(monkeypatch, cutoff):
    vector = np.ones(2, dtype=np.float32)
    vector /= np.linalg.norm(vector)
    cosine = float(vector @ vector)
    assert 0.9999 < cosine < 1.0

    class Model:
        def __init__(self, *args, **kwargs):
            pass

        def encode(self, texts, **kwargs):
            return np.stack([vector for _ in texts])

    monkeypatch.setitem(
        sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=Model)
    )
    monkeypatch.setitem(sys.modules, "faiss", SimpleNamespace(IndexFlatIP=_IndexFlatIP))
    monkeypatch.setattr("verascan.gpu.cuda_info", lambda device: {"index": 0})
    monkeypatch.setattr(semantic, "_PROBED", False)
    monkeypatch.setattr(semantic, "_SEMANTIC_ERROR", None)

    text = SYNTHETIC_BENCHMARKS["gsm8k"][0]["text"]
    cpu = check([text], [text], methods=["semantic"], threshold=cutoff, show_progress=False)
    options = dict(
        benchmarks="gsm8k", synthetic=True, max_eval=1, threshold=cutoff, show_progress=False
    )
    gpu = gpu_audit([text], **options)
    for report in (cpu, gpu):
        assert [(m.score, m.raw_score, m.method) for m in report.matches] == [
            (1.0, 1.0, "semantic")
        ]
        assert report.contamination_rate == 1.0
        assert report.flagged(min_score=1.0) == report.matches
    assert gpu.benchmark_counts == {"gsm8k (synthetic)": 1}

    distinct = gpu_audit([text + " extra"], **options)
    assert [(m.score, m.raw_score) for m in distinct.matches] == (
        [(0.9999, cosine)] if cutoff < 1.0 else []
    )


@pytest.mark.parametrize(
    ("scale", "digits", "label"),
    [(24, 2345685, "2.34569e-16%"), (330, 1234565, "1.23457e-322%")],
)
def test_h30_02_exported_rate_preserves_scientific_rounding(tmp_path, scale, digits, label):
    size = 10**scale // digits
    boundary = Fraction(digits, 10**scale)
    assert Fraction(1, size) > boundary
    report = ContaminationReport(
        train_size=1,
        eval_size=size,
        methods_used=["exact"],
        matches=[MatchRecord(0, 0, "alpha", "alpha", 1.0, "exact")],
    )
    path = tmp_path / "report.json"
    with localcontext() as context:
        context.prec = 3
        context.traps[FloatOperation] = context.traps[Inexact] = True
        context.clear_flags()
        report.to_json(path)
        saved = load_report(path)
        flagged, rate, status = report_metrics(saved)
        exported = json.loads(path.read_text(encoding="utf-8"), parse_float=Decimal)
        assert (flagged, status) == (1, "Low")
        assert isinstance(rate, Decimal)
        assert Fraction(rate) > boundary
        assert saved["contamination_rate"] == exported["contamination_rate"] == rate
        assert report.contamination_rate == report.to_dict()["contamination_rate"] == rate
        assert report.formatted_contamination_rate == format_contamination_rate(rate) == label
        assert format_contamination_rate(saved["contamination_rate"]) == label
        assert not any(context.flags.values())


@pytest.mark.parametrize("dtype", ["bool", "boolean"])
def test_h30_03_dataframe_boolean_benchmark_labels(tmp_path, monkeypatch, dtype):
    frame = pd.DataFrame({
        "text": ["alpha", "beta"],
        "benchmark": ["gsm8k", "gsm8k"],
        "synthetic": pd.Series([False, True], dtype=dtype),
    })
    base = check(["alpha", "alpha", "beta"], frame, methods=["exact"], show_progress=False)
    report = AuditReport(
        train_size=base.train_size,
        eval_size=base.eval_size,
        methods_used=base.methods_used,
        matches=base.matches,
        eval_records=base.eval_records,
        benchmarks=["gsm8k"],
    )
    counts = {"gsm8k": 1, "gsm8k (synthetic)": 1}
    pairs = {"gsm8k": 2, "gsm8k (synthetic)": 1}
    assert report.benchmark_counts == counts
    assert {key: len(rows) for key, rows in report.by_benchmark().items()} == pairs
    path = tmp_path / "report.json"
    report.to_json(path)
    saved = load_report(path)
    assert saved["benchmark_counts"] == counts
    assert saved["synthetic"] is True
    assert saved["benchmarks"] == list(counts)
    assert [row["benchmark"] for row in saved["matches"]] == [
        "gsm8k", "gsm8k", "gsm8k (synthetic)"
    ]
    dashboard = _run_dashboard(path, monkeypatch)
    assert dashboard.multiselect.call_args_list[1].args == ("Benchmark", list(counts))


def test_h30_03_only_explicit_boolean_true_marks_synthetic():
    rows = [
        {"benchmark": "gsm8k", "synthetic": value}
        for value in (pd.NA, np.bool_(False), 1, "true", None)
    ]
    report = AuditReport(
        train_size=1, eval_size=len(rows), methods_used=["exact"],
        eval_records=rows, benchmarks=["gsm8k"],
    )
    assert report.benchmark_counts == {"gsm8k": 0}
    assert report.to_dict()["synthetic"] is False
