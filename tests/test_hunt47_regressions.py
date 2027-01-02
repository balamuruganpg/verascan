"""Claude burn 2027-01-02 regressions (0.7.38): Hugging Face-only options on local data.

A split or config only reaches Hugging Face ``load_dataset``. Files, lists,
DataFrames and Dataset objects never read one, so ``check()``, ``split()``,
``gpu_audit()`` and ``verascan gpu`` silently scanned every row, even for a
bound such as ``train[:1]``. ``audit`` (0.7.32) and the ``check`` CLI already
rejected this. The controls check that dataset names still receive both options.
"""

from __future__ import annotations

import importlib
import sys
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest
from typer.testing import CliRunner

import verascan
from verascan.cli import app
from verascan.loaders import is_hf_dataset_name

core = importlib.import_module("verascan.core")
split_module = importlib.import_module("verascan.split")
gpu = importlib.import_module("verascan.gpu")

runner = CliRunner()
ROW = '{"text":"row one"}\n{"text":"row two"}\n'


@pytest.fixture
def files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "train.jsonl").write_text(ROW, encoding="utf-8")
    (tmp_path / "eval.jsonl").write_text('{"text":"row one"}\n', encoding="utf-8")
    return tmp_path


@pytest.fixture
def fake_cuda(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """A CUDA-capable torch stand-in, and a recorder in place of the embedding search."""
    cuda = SimpleNamespace(
        is_available=lambda: True,
        device_count=lambda: 1,
        current_device=lambda: 0,
        get_device_name=lambda index: "NVIDIA Test",
        mem_get_info=lambda index: (4 * 1024**3, 8 * 1024**3),
    )
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            cuda=cuda,
            version=SimpleNamespace(cuda="12.6", hip=None),
            __spec__=ModuleSpec("torch", loader=None),
        ),
    )
    state = SimpleNamespace(train=None)

    def matches(train: list[str], eval_texts: list[str], **kwargs: Any) -> list[Any]:
        state.train = list(train)
        return []

    monkeypatch.setattr(gpu, "_gpu_matches", matches)
    return state


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("openai/gsm8k", True),
        ("squad", True),
        (Path("org") / "dataset", True),
        ("train.jsonl", False),
        ("./data", False),
        (["row"], False),
        (pd.DataFrame({"text": ["row"]}), False),
    ],
)
def test_h47_hf_dataset_name_classification(source: Any, expected: bool) -> None:
    assert is_hf_dataset_name(source) is expected


def test_h47_existing_local_file_is_not_a_dataset_name(files: Path) -> None:
    assert not is_hf_dataset_name("train.jsonl")
    assert not is_hf_dataset_name(files / "train.jsonl")


# --- check() -------------------------------------------------------------


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"train_split": "train[:1]"}, "train_split requires a Hugging Face dataset name for train"),
        ({"split": "train[:1]"}, "split requires a Hugging Face dataset name for train"),
        ({"eval_split": "test[:1]"}, "eval_split requires a Hugging Face dataset name for eval"),
        ({"train_config": "main"}, "train_config requires a Hugging Face dataset name for train"),
        ({"eval_config": "main"}, "eval_config requires a Hugging Face dataset name for eval"),
        ({"config": "main"}, "config requires a Hugging Face dataset name for train or eval"),
    ],
)
@pytest.mark.parametrize("kind", ["file", "path", "list", "frame"])
def test_h47_check_rejects_ignored_options_for_local_sources(
    files: Path, kind: str, kwargs: dict[str, str], message: str
) -> None:
    train: Any
    evaluation: Any
    if kind == "file":
        train, evaluation = "train.jsonl", "eval.jsonl"
    elif kind == "path":
        train, evaluation = files / "train.jsonl", files / "eval.jsonl"
    elif kind == "list":
        train, evaluation = ["row one", "row two"], ["row one"]
    else:
        train = pd.DataFrame({"text": ["row one", "row two"]})
        evaluation = pd.DataFrame({"text": ["row one"]})
    with pytest.raises(ValueError, match=message):
        verascan.check(train, evaluation, show_progress=False, **kwargs)


def test_h47_check_local_sources_without_options_still_run(files: Path) -> None:
    report = verascan.check("train.jsonl", "eval.jsonl", show_progress=False)
    assert (report.train_size, report.eval_size, report.total_matches) == (2, 1, 1)


def _record_loads(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Any, Any, Any]]:
    calls: list[tuple[Any, Any, Any]] = []
    real_texts, real_payload = core.load_texts, core.load_eval_payload

    def texts(source: Any, **kwargs: Any) -> list[str]:
        if not is_hf_dataset_name(source):
            return real_texts(source, **kwargs)
        calls.append((source, kwargs["split"], kwargs["config"]))
        return ["row one"]

    def payload(source: Any, **kwargs: Any) -> Any:
        if not is_hf_dataset_name(source):
            return real_payload(source, **kwargs)
        calls.append((source, kwargs["split"], kwargs["config"]))
        return real_payload(["row one"])

    monkeypatch.setattr(core, "load_texts", texts)
    monkeypatch.setattr(core, "load_eval_payload", payload)
    return calls


def test_h47_check_dataset_names_still_receive_split_and_config(
    files: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _record_loads(monkeypatch)
    report = verascan.check(
        "org/train",
        "org/eval",
        train_split="train[:5]",
        eval_split="test[:3]",
        config="main",
        methods=["exact"],
        show_progress=False,
    )
    assert report.total_matches == 1
    assert calls == [("org/train", "train[:5]", "main"), ("org/eval", "test[:3]", "main")]


@pytest.mark.parametrize(
    ("train", "evaluation", "expected"),
    [
        ("org/train", "eval.jsonl", [("org/train", None, "main")]),
        (["row one"], "org/eval", [("org/eval", None, "main")]),
    ],
)
def test_h47_shared_config_is_kept_when_one_side_is_a_dataset_name(
    files: Path,
    monkeypatch: pytest.MonkeyPatch,
    train: Any,
    evaluation: Any,
    expected: list[tuple[Any, Any, Any]],
) -> None:
    calls = _record_loads(monkeypatch)
    verascan.check(train, evaluation, config="main", methods=["exact"], show_progress=False)
    assert calls == expected


def test_h47_shared_config_overridden_on_the_only_dataset_side_is_rejected(files: Path) -> None:
    # eval_config replaces config for the dataset-name eval, and the train is a
    # local file, so the shared config would reach nothing.
    with pytest.raises(ValueError, match="config requires a Hugging Face dataset name"):
        verascan.check(
            "train.jsonl", "org/eval", config="main", eval_config="other", show_progress=False
        )


def test_h47_check_cli_messages_unchanged(files: Path) -> None:
    result = runner.invoke(
        app,
        ["check", "--train", "train.jsonl", "--eval", "eval.jsonl", "--train-split", "train[:1]",
         "--no-progress"],
    )
    assert result.exit_code == 2
    assert "--train-split requires a Hugging Face dataset name for --train." in result.output


def test_h47_audit_hf_train_split_and_config_still_reach_the_loader(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[Any, Any, Any]] = []

    def texts(source: Any, **kwargs: Any) -> list[str]:
        calls.append((source, kwargs["split"], kwargs["config"]))
        return ["unrelated"]

    monkeypatch.setattr(core, "load_texts", texts)
    verascan.audit(
        "org/dataset", ["gsm8k"], synthetic=True, split="train[:10]", config="main",
        methods=["exact"], show_progress=False,
    )
    assert calls == [("org/dataset", "train[:10]", "main")]


# --- split() -------------------------------------------------------------


@pytest.mark.parametrize("option", ["split", "config"])
@pytest.mark.parametrize("kind", ["file", "list", "frame"])
def test_h47_split_rejects_ignored_options_for_local_data(
    files: Path, kind: str, option: str
) -> None:
    data: Any = {
        "file": "train.jsonl",
        "list": ["row one", "row two"],
        "frame": pd.DataFrame({"text": ["row one", "row two"]}),
    }[kind]
    with pytest.raises(ValueError, match=f"{option} requires a Hugging Face dataset name for data"):
        verascan.split(data, eval_size=0.5, show_progress=False, **{option: "train[:1]"})
    assert sorted(path.name for path in files.iterdir()) == ["eval.jsonl", "train.jsonl"]


def test_h47_split_dataset_name_still_receives_split_and_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[Any, Any, Any]] = []
    real = split_module.load_eval_payload

    def payload(source: Any, **kwargs: Any) -> Any:
        calls.append((source, kwargs["split"], kwargs["config"]))
        return real(["row one", "row two"])

    monkeypatch.setattr(split_module, "load_eval_payload", payload)
    train, evaluation = verascan.split(
        "org/dataset", split="train[:2]", config="main", eval_size=0.5, show_progress=False
    )
    assert len(train) + len(evaluation) == 2
    assert calls == [("org/dataset", "train[:2]", "main")]


# --- gpu_audit() and verascan gpu ----------------------------------------


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"train_split": "train[:1]"}, "train_split requires a Hugging Face dataset name for train"),
        ({"train_split": "validation"}, "train_split requires a Hugging Face dataset name for train"),
        ({"config": "main"}, "config requires a Hugging Face dataset name for train"),
    ],
)
@pytest.mark.parametrize("kind", ["file", "list"])
def test_h47_gpu_audit_rejects_ignored_options_for_local_train(
    files: Path, fake_cuda: SimpleNamespace, kind: str, kwargs: dict[str, str], message: str
) -> None:
    train: Any = "train.jsonl" if kind == "file" else ["row one", "row two"]
    with pytest.raises(ValueError, match=message):
        verascan.gpu_audit(train, "gsm8k", synthetic=True, show_progress=False, **kwargs)
    assert fake_cuda.train is None


def test_h47_gpu_audit_rejects_before_probing_cuda(files: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # No torch stand-in: the option error comes first, even without a GPU.
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(ValueError, match="train_split requires a Hugging Face dataset name"):
        verascan.gpu_audit("train.jsonl", "gsm8k", train_split="train[:1]", synthetic=True)


def test_h47_gpu_audit_local_train_without_options_still_runs(
    files: Path, fake_cuda: SimpleNamespace
) -> None:
    report = verascan.gpu_audit("train.jsonl", "gsm8k", synthetic=True, show_progress=False)
    assert fake_cuda.train == ["row one", "row two"]
    assert report.train_size == 2


def test_h47_gpu_audit_dataset_name_still_receives_split_and_config(
    fake_cuda: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[Any, Any, Any]] = []

    def texts(source: Any, **kwargs: Any) -> list[str]:
        calls.append((source, kwargs["split"], kwargs["config"]))
        return ["row one"]

    monkeypatch.setattr(gpu, "load_texts", texts)
    verascan.gpu_audit(
        "imdb", "gsm8k", train_split="validation", config="plain_text", synthetic=True,
        show_progress=False,
    )
    assert calls == [("imdb", "validation", "plain_text")]


@pytest.mark.parametrize(
    ("option", "message"),
    [
        (["--train-split", "train[:1]"], "--train-split requires a Hugging Face dataset name for --train."),
        (["--config", "main"], "--config requires a Hugging Face dataset name for --train."),
    ],
)
def test_h47_gpu_cli_rejects_ignored_options_before_cuda(
    files: Path, monkeypatch: pytest.MonkeyPatch, option: list[str], message: str
) -> None:
    monkeypatch.setitem(sys.modules, "torch", None)
    result = runner.invoke(
        app,
        ["gpu", "--train", "train.jsonl", "--benchmarks", "gsm8k", "--synthetic",
         "--output", "r.json", "--no-progress", *option],
    )
    assert result.exit_code == 2
    assert message in result.output
    assert "CUDA" not in result.output
    assert not (files / "r.json").exists()
