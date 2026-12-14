"""Regression coverage for the VeraScan 0.7.4 finite-Decimal JSON export fix."""

from __future__ import annotations

import json
from decimal import Decimal

import pandas as pd
import pytest

import verascan
from verascan.engines.semantic import find_semantic_matches
from verascan.loaders import write_dataset

from .test_review5_regressions import _host, semantic_stub

_META = Decimal("1.0000000000000002")
_WEIGHT = Decimal("0.1234567890123456")
_EXTRA = Decimal("1.2345678901234567")
_TINY = Decimal("2.25e-37")


def _compact(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _expect(path, rows: list[dict[str, object]]) -> None:
    encoded = [_compact(row) for row in rows]
    if path.suffix == ".jsonl":
        expected = "".join(f"{row}\n" for row in encoded)
    else:
        expected = "[" + ",".join(encoded) + "]"
    assert path.read_text(encoding="utf-8") == expected


def _one_row() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "text": ["alpha"],
            "meta": [_META],
            "nested": [{"w": _WEIGHT, "xs": [_META, _EXTRA]}],
        },
        dtype=object,
    )


def _two_rows() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "text": ["alpha", "beta"],
            "weight": [_WEIGHT, _META],
            "nested": [{"w": _WEIGHT}, {"w": _TINY}],
        }
    )


def _one_row_json() -> dict[str, object]:
    return {
        "text": "alpha",
        "meta": float(_META),
        "nested": {"w": float(_WEIGHT), "xs": [float(_META), float(_EXTRA)]},
    }


def _two_row_json() -> list[dict[str, object]]:
    return [
        {"text": "alpha", "weight": float(_WEIGHT), "nested": {"w": float(_WEIGHT)}},
        {"text": "beta", "weight": float(_META), "nested": {"w": float(_TINY)}},
    ]


@pytest.mark.parametrize("suffix", ["json", "jsonl"])
def test_hunt12_write_dataset_keeps_finite_decimal_precision(tmp_path, suffix):
    frame = _one_row()
    path = tmp_path / f"one.{suffix}"
    write_dataset(frame, str(path), column="text")
    _expect(path, [_one_row_json()])
    assert frame["meta"].iloc[0] == _META
    assert isinstance(frame["meta"].iloc[0], Decimal)
    assert isinstance(frame["nested"].iloc[0]["xs"][0], Decimal)


@pytest.mark.parametrize("suffix", ["json", "jsonl"])
def test_hunt12_flagged_export_keeps_finite_decimal_precision(tmp_path, suffix):
    frame = _one_row()
    report = verascan.check(["alpha"], frame, methods=["exact"], show_progress=False)
    path = tmp_path / f"flagged.{suffix}"
    path.write_bytes(b"KEEP")
    report.to_contaminated(str(path))
    _expect(path, [_one_row_json()])
    stored = report.contaminated_eval()
    assert isinstance(stored["meta"].iloc[0], Decimal)
    assert stored["meta"].iloc[0] == _META
    assert stored["nested"].iloc[0]["xs"] == [_META, _EXTRA]


@pytest.mark.parametrize("suffix", ["json", "jsonl"])
def test_hunt12_cleaned_export_keeps_finite_decimal_precision(tmp_path, suffix):
    frame = _two_rows()
    report = verascan.check(["other"], frame, methods=["exact"], show_progress=False)
    path = tmp_path / f"cleaned.{suffix}"
    report.to_cleaned(str(path))
    _expect(path, _two_row_json())
    cleaned = report.cleaned_eval()
    assert [type(value) for value in cleaned["weight"]] == [Decimal, Decimal]
    assert list(cleaned["weight"]) == [_WEIGHT, _META]


@pytest.mark.parametrize("suffix", ["json", "jsonl"])
def test_hunt12_split_keeps_finite_decimal_precision(tmp_path, suffix):
    train = tmp_path / f"train.{suffix}"
    evaluation = tmp_path / f"eval.{suffix}"
    train.write_bytes(b"TRAIN-KEEP")
    evaluation.write_bytes(b"EVAL-KEEP")
    verascan.split(
        _two_rows(),
        eval_size=1,
        methods=["exact"],
        seed=0,
        output_train=str(train),
        output_eval=str(evaluation),
        show_progress=False,
    )
    _expect(train, [_two_row_json()[1]])
    _expect(evaluation, [_two_row_json()[0]])
    assert train.read_bytes() != b"TRAIN-KEEP"
    assert evaluation.read_bytes() != b"EVAL-KEEP"


def test_hunt12_float_metadata_still_round_trips(tmp_path):
    frame = pd.DataFrame(
        {
            "text": ["alpha", "beta"],
            "weight": [float(_WEIGHT), float(_META)],
        }
    )
    report = verascan.check(["other"], frame, methods=["exact"], show_progress=False)
    path = tmp_path / "cleaned.json"
    report.to_cleaned(str(path))
    _expect(
        path,
        [
            {"text": "alpha", "weight": float(_WEIGHT)},
            {"text": "beta", "weight": float(_META)},
        ],
    )


def test_hunt12_csv_keeps_original_decimal_text(tmp_path):
    path = tmp_path / "rows.csv"
    write_dataset(_two_rows(), str(path), column="text")
    assert path.read_text(encoding="utf-8") == (
        '"text","weight","nested"\n'
        '"alpha","0.1234567890123456","{\'w\': Decimal(\'0.1234567890123456\')}"\n'
        '"beta","1.0000000000000002","{\'w\': Decimal(\'2.25E-37\')}"\n'
    )


def test_hunt12_nonfinite_decimal_still_leaves_both_split_files(tmp_path):
    train = tmp_path / "train.json"
    evaluation = tmp_path / "eval.json"
    train.write_bytes(b"TRAIN-KEEP")
    evaluation.write_bytes(b"EVAL-KEEP")
    frame = pd.DataFrame(
        {"text": ["alpha", "beta"], "weight": [_WEIGHT, Decimal("NaN")]}
    )
    with pytest.raises(ValueError, match="is not a finite JSON number"):
        verascan.split(
            frame,
            eval_size=1,
            methods=["exact"],
            seed=0,
            output_train=str(train),
            output_eval=str(evaluation),
            show_progress=False,
        )
    assert train.read_bytes() == b"TRAIN-KEEP"
    assert evaluation.read_bytes() == b"EVAL-KEEP"


def test_hunt12_sub_six_token_passage_stays_off_containment_cap(semantic_stub):
    """A verbatim span under six model tokens does not take the identity cap."""
    del semantic_stub
    five = "alpha beta gamma delta epsilon"
    six = f"{five} zeta"
    probed = find_semantic_matches([_host(five)], [five], threshold=0, show_progress=False)
    assert probed
    assert probed[0].score != pytest.approx(0.9999)
    assert find_semantic_matches([_host(five)], [five], show_progress=False) == []
    contained = find_semantic_matches([_host(six)], [six], show_progress=False)
    assert contained[0].score == pytest.approx(0.9999)
