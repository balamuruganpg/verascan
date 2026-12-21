"""Regression coverage for the two VeraScan 0.7.22 hunt31 findings."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np
import pytest
from pypdf import PdfReader

from tests.test_hunt18_regressions import _run_dashboard
from tests.test_review4_regressions import _IndexFlatIP
from verascan import check, gpu_audit
from verascan.benchmarks import SYNTHETIC_BENCHMARKS
from verascan.dashboard import load_report, report_metrics
from verascan.engines import semantic
from verascan.loaders import load_eval_payload
from verascan.split import _split_loaded


@pytest.mark.parametrize(
    ("batch_size", "index_mode"), [(4, "cpu"), (256, "cpu"), (4, "gpu"), (4, "fallback")]
)
def test_h31_01_gpu_ranks_identical_text_before_neighbor_cap(
    tmp_path, monkeypatch, batch_size, index_mode
):
    def normalized(values):
        vector = np.array(values, dtype=np.float32)
        return vector / np.linalg.norm(vector)

    same = normalized([1, 6])
    other = normalized([1, 6.0001])
    assert float(same @ same) < float(same @ other) < 1.0
    text = SYNTHETIC_BENCHMARKS["gsm8k"][0]["text"]
    train = [f"other {i}" for i in range(10)] + [text]

    class Model:
        def __init__(self, *args, **kwargs):
            pass

        def encode(self, texts, **kwargs):
            return np.stack([same if row == text else other for row in texts])

    search_sizes = []

    class BatchedIndex(_IndexFlatIP):
        def add(self, vectors):
            self.vectors = np.concatenate((self.vectors, vectors))

        def search(self, queries, k):
            search_sizes.append(k)
            return super().search(queries, k)

    class BrokenGpuIndex(BatchedIndex):
        def search(self, queries, k):
            raise RuntimeError("GPU search failed")

    faiss = SimpleNamespace(IndexFlatIP=BatchedIndex)
    if index_mode != "cpu":
        faiss.StandardGpuResources = object
        faiss.index_cpu_to_gpu = (
            (lambda resources, device, index: BrokenGpuIndex(index.vectors.shape[1]))
            if index_mode == "fallback"
            else (lambda resources, device, index: index)
        )
    monkeypatch.setitem(
        sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=Model)
    )
    monkeypatch.setitem(sys.modules, "faiss", faiss)
    monkeypatch.setattr("verascan.gpu.cuda_info", lambda device: {"index": 0})
    monkeypatch.setattr(semantic, "_PROBED", False)
    monkeypatch.setattr(semantic, "_SEMANTIC_ERROR", None)

    cpu = check(train, [text], methods=["semantic"], threshold=1.0, show_progress=False)
    search_sizes.clear()
    options = dict(
        benchmarks="gsm8k", synthetic=True, max_eval=1, batch_size=batch_size, show_progress=False
    )
    gpu = gpu_audit(train, threshold=1.0, **options)
    control = gpu_audit(train[1:], threshold=1.0, **options)
    for report, index in ((cpu, 10), (gpu, 10), (control, 9)):
        assert [(m.train_index, m.score, m.raw_score) for m in report.matches] == [
            (index, 1.0, 1.0)
        ]
        assert report.contamination_rate == 1.0
        assert report.flagged(min_score=1.0) == report.matches
    assert gpu.benchmark_counts == {"gsm8k (synthetic)": 1}

    path = tmp_path / "gpu.json"
    gpu.to_json(path)
    saved = load_report(path)
    assert saved["benchmark_counts"] == {"gsm8k (synthetic)": 1}
    assert report_metrics(saved) == (1, 1.0, "High")
    dashboard = _run_dashboard(path, monkeypatch)
    metrics = dict(call.args for call in dashboard.metric.call_args_list)
    assert metrics["Matching pairs"] == "1"
    assert metrics["Contamination rate"] == "100.0%"

    broader = gpu_audit(train, threshold=0.85, **options)
    assert broader.total_matches == 10
    assert len({m.train_index for m in broader.matches}) == 10
    assert [(m.train_index, m.score) for m in broader.flagged(min_score=1.0)] == [(10, 1.0)]
    duplicates = gpu_audit(train + [text] * 10, threshold=1.0, **options)
    assert len({m.train_index for m in duplicates.matches}) == duplicates.total_matches == 10
    assert all(m.train_text == text and m.score == m.raw_score == 1.0 for m in duplicates.matches)
    assert duplicates.benchmark_counts == {"gsm8k (synthetic)": 1}
    assert search_sizes and max(search_sizes) == 10


@pytest.mark.parametrize(
    ("cutoff", "expected", "matches"),
    [(0.3, 0.3, 1), (np.float32("0.3"), 0.30000001192092896, 0)],
)
def test_h31_02_visible_threshold_preserves_admission(
    tmp_path, monkeypatch, cutoff, expected, matches
):
    train = ["abcdefghij" + "Z" * 16]
    evaluation = ["abcdefghijklmnopqrstuvwxyz"]
    options = dict(methods=["fuzzy"], num_perm=10, show_progress=False)
    assert check(train, evaluation, threshold=0, **options).matches[0].raw_score == 0.3

    report = check(train, evaluation, threshold=cutoff, **options)
    assert report.total_matches == matches
    def split_at(threshold):
        return _split_loaded(
            load_eval_payload(train + evaluation), eval_size=1, methods=["fuzzy"],
            threshold=threshold, num_perm=10, column="text", seed=0, move_to="train",
            output_train=None, output_eval=None,
        )

    training, remaining, summary = split_at(cutoff)
    assert (len(training), len(remaining)) == (1 + matches, 1 - matches)
    label = f"{expected} (fuzzy)"
    assert report.matching_criteria == [("Threshold", label)]
    assert label in report.summary()
    assert label in summary.summary()
    replayed = float(report.matching_criteria[0][1].split()[0])
    assert replayed == expected
    assert check(train, evaluation, threshold=replayed, **options).matches == report.matches
    assert split_at(replayed)[:2] == (training, remaining)

    report.to_json(tmp_path / "report.json")
    report.to_html(tmp_path / "report.html")
    report.to_pdf(tmp_path / "report.pdf")
    assert load_report(tmp_path / "report.json")["threshold"] == expected
    assert f"Threshold: {label}" in (tmp_path / "report.html").read_text(encoding="utf-8")
    assert label in "\n".join(
        page.extract_text() for page in PdfReader(tmp_path / "report.pdf").pages
    )
    dashboard = _run_dashboard(tmp_path / "report.json", monkeypatch)
    assert any(f"Threshold: {label}" in call.args[0] for call in dashboard.html.call_args_list)
