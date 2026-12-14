"""Regression coverage for the VeraScan 0.7.5 export hunt."""

from __future__ import annotations

import json
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

import verascan
from tests.test_hunt6_regressions import _run, _user_error
from verascan.engines.semantic import find_semantic_matches
from verascan.loaders import load_eval_payload, write_dataset

from .test_review5_regressions import _host, semantic_stub

_META = Decimal("1.0000000000000002")
_WEIGHT = Decimal("0.1234567890123456")
_FLOAT = 1.2345678901234567
_PRECISE = complex(1.2345678901234567, 0.1234567890123456)


def _compact(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _expect(path, rows: list[dict[str, object]]) -> None:
    encoded = [_compact(row) for row in rows]
    if path.suffix == ".jsonl":
        expected = "".join(f"{row}\n" for row in encoded)
    else:
        expected = "[" + ",".join(encoded) + "]"
    assert path.read_text(encoding="utf-8") == expected


def _keep(path, payload: bytes = b"KEEP") -> None:
    path.write_bytes(payload)


def _decimals() -> np.ndarray:
    return np.array([_META, _WEIGHT], dtype=object)


def _finding_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "text": ["alpha", "beta"],
            "meta": [_decimals(), [_META, _WEIGHT]],
            "raw": [bytearray(b"abc"), b"ok"],
        }
    )


def _full_meta() -> list[float]:
    return [float(_META), float(_WEIGHT)]


def _finding_rows() -> list[dict[str, object]]:
    return [
        {"text": "alpha", "meta": _full_meta(), "raw": "abc"},
        {"text": "beta", "meta": _full_meta(), "raw": "ok"},
    ]


def _nested_frame() -> pd.DataFrame:
    array = _decimals()
    return pd.DataFrame(
        {
            "text": ["alpha"],
            "meta": [{"w": array, "s": pd.Series([_META, _WEIGHT])}],
        }
    )


def _assert_original_cells(frame: pd.DataFrame) -> None:
    assert isinstance(frame["meta"].iloc[0], np.ndarray)
    assert list(frame["meta"].iloc[0]) == [_META, _WEIGHT]
    assert frame["meta"].iloc[1] == [_META, _WEIGHT]
    assert isinstance(frame["meta"].iloc[1][0], Decimal)
    assert frame["raw"].iloc[0] == bytearray(b"abc")
    assert isinstance(frame["raw"].iloc[0], bytearray)
    assert frame["raw"].iloc[1] == b"ok"


@pytest.mark.parametrize("suffix", ["json", "jsonl"])
def test_hunt13_object_array_and_series_keep_full_precision(tmp_path, suffix):
    frame = _finding_frame()
    path = tmp_path / f"rows.{suffix}"
    write_dataset(frame, str(path), column="text")
    _expect(path, _finding_rows())
    _assert_original_cells(frame)

    nested = _nested_frame()
    nested_path = tmp_path / f"nested.{suffix}"
    write_dataset(nested, str(nested_path), column="text")
    _expect(
        nested_path,
        [{"text": "alpha", "meta": {"w": _full_meta(), "s": _full_meta()}}],
    )
    assert isinstance(nested["meta"].iloc[0]["w"], np.ndarray)
    assert isinstance(nested["meta"].iloc[0]["s"], pd.Series)
    assert list(nested["meta"].iloc[0]["s"]) == [_META, _WEIGHT]


@pytest.mark.parametrize("suffix", ["json", "jsonl"])
def test_hunt13_flagged_cleaned_and_split_keep_full_precision(tmp_path, suffix):
    frame = _finding_frame()
    flagged = verascan.check(["alpha"], frame, methods=["exact"], show_progress=False)
    flagged_path = tmp_path / f"flagged.{suffix}"
    _keep(flagged_path)
    flagged.to_contaminated(str(flagged_path))
    _expect(flagged_path, [_finding_rows()[0]])
    stored = flagged.contaminated_eval()
    assert isinstance(stored["raw"].iloc[0], bytearray)
    assert isinstance(stored["meta"].iloc[0][0], Decimal)

    cleaned = verascan.check(["other"], frame, methods=["exact"], show_progress=False)
    cleaned_path = tmp_path / f"cleaned.{suffix}"
    cleaned.to_cleaned(str(cleaned_path))
    _expect(cleaned_path, _finding_rows())
    _assert_original_cells(cleaned.cleaned_eval())

    train = tmp_path / f"train.{suffix}"
    evaluation = tmp_path / f"eval.{suffix}"
    _keep(train, b"TRAIN-KEEP")
    _keep(evaluation, b"EVAL-KEEP")
    verascan.split(
        frame,
        eval_size=1,
        methods=["exact"],
        seed=0,
        output_train=str(train),
        output_eval=str(evaluation),
        show_progress=False,
    )
    _expect(train, [_finding_rows()[1]])
    _expect(evaluation, [_finding_rows()[0]])


def test_hunt13_object_float_keeps_digits_list_form_already_did(tmp_path):
    frame = pd.DataFrame(
        {
            "text": ["alpha", "beta"],
            "meta": [np.array([_FLOAT], dtype=object), [_FLOAT]],
        }
    )
    path = tmp_path / "rows.json"
    write_dataset(frame, str(path), column="text")
    _expect(
        path,
        [
            {"text": "alpha", "meta": [_FLOAT]},
            {"text": "beta", "meta": [_FLOAT]},
        ],
    )
    series = pd.DataFrame({"text": ["alpha"], "meta": [pd.Series([_FLOAT])]})
    series_path = tmp_path / "series.jsonl"
    write_dataset(series, str(series_path), column="text")
    _expect(series_path, [{"text": "alpha", "meta": [_FLOAT]}])


def test_hunt13_float_array_nonfinite_stays_null(tmp_path):
    frame = pd.DataFrame(
        {"text": ["alpha"], "meta": [np.array([_FLOAT, float("inf"), float("nan")])]}
    )
    path = tmp_path / "rows.json"
    write_dataset(frame, str(path), column="text")
    _expect(path, [{"text": "alpha", "meta": [_FLOAT, None, None]}])
    zero_d = tmp_path / "zero.json"
    write_dataset(
        pd.DataFrame({"text": ["alpha"], "n": [np.array(np.float64(_FLOAT))]}),
        str(zero_d),
        column="text",
    )
    _expect(zero_d, [{"text": "alpha", "n": _FLOAT}])


def test_hunt13_csv_keeps_original_decimal_and_bytearray_text(tmp_path):
    path = tmp_path / "rows.csv"
    write_dataset(_finding_frame(), str(path), column="text")
    assert path.read_text(encoding="utf-8") == (
        '"text","meta","raw"\n'
        "\"alpha\",\"[Decimal('1.0000000000000002') "
        "Decimal('0.1234567890123456')]\",\"bytearray(b'abc')\"\n"
        "\"beta\",\"[Decimal('1.0000000000000002'), "
        'Decimal(\'0.1234567890123456\')]",\"b\'ok\'"\n'
    )


def test_hunt13_nested_bytearray_matches_bytes(tmp_path):
    payload = "café\0suite".encode()
    frame = pd.DataFrame(
        {
            "text": ["alpha", "beta"],
            "raw": [[bytearray(payload)], [payload]],
        }
    )
    path = tmp_path / "rows.json"
    write_dataset(frame, str(path), column="text")
    _expect(
        path,
        [
            {"text": "alpha", "raw": ["café\0suite"]},
            {"text": "beta", "raw": ["café\0suite"]},
        ],
    )
    assert frame["raw"].iloc[0] == [bytearray(payload)]


@pytest.mark.parametrize("value", [b"\xff\x00", bytearray(b"\xff\x00")])
def test_hunt13_non_utf8_binary_leaves_the_destination(tmp_path, value):
    frame = pd.DataFrame({"text": ["alpha", "beta"], "raw": [value, b"ok"]})
    path = tmp_path / "rows.jsonl"
    _keep(path)
    with pytest.raises(UnicodeDecodeError):
        write_dataset(frame, str(path), column="text")
    assert path.read_bytes() == b"KEEP"

    train = tmp_path / "missing" / "train.json"
    evaluation = tmp_path / "missing" / "eval.json"
    with pytest.raises(UnicodeDecodeError):
        verascan.split(
            frame,
            eval_size=1,
            methods=["exact"],
            seed=0,
            output_train=str(train),
            output_eval=str(evaluation),
            show_progress=False,
        )
    assert not train.parent.exists()


def test_hunt13_exact_fraction_exports_and_inexact_raises(tmp_path):
    class FractionSubclass(Fraction):
        pass

    exact = pd.DataFrame(
        {"text": ["alpha"], "n": [[FractionSubclass(1, 2), Fraction(4, 2), Fraction(2**80)]]}
    )
    path = tmp_path / "exact.json"
    write_dataset(exact, str(path), column="text")
    _expect(path, [{"text": "alpha", "n": [0.5, 2.0, float(Fraction(2**80))]}])
    assert exact["n"].iloc[0][0] == Fraction(1, 2)

    for value in (Fraction(1, 3), Fraction(1, 10), Fraction(10**400)):
        frame = pd.DataFrame({"text": ["alpha"], "n": [{"f": value}]})
        destination = tmp_path / f"{value.denominator}.json"
        _keep(destination)
        with pytest.raises(ValueError, match="is not an exact JSON number") as caught:
            write_dataset(frame, str(destination), column="text")
        assert not isinstance(caught.value, OverflowError)
        assert "Maximum recursion level reached" not in str(caught.value)
        assert "OverflowError" not in str(caught.value)
        assert destination.read_bytes() == b"KEEP"
        assert frame["n"].iloc[0]["f"] == value


def test_hunt13_fraction_csv_keeps_exact_text(tmp_path):
    path = tmp_path / "rows.csv"
    write_dataset(
        pd.DataFrame({"text": ["alpha"], "n": [Fraction(1, 3)]}),
        str(path),
        column="text",
    )
    assert path.read_text(encoding="utf-8") == '"text","n"\n"alpha","1/3"\n'


def test_hunt13_fraction_split_leaves_both_files(tmp_path):
    train = tmp_path / "train.json"
    evaluation = tmp_path / "eval.jsonl"
    _keep(train, b"TRAIN-KEEP")
    _keep(evaluation, b"EVAL-KEEP")
    frame = pd.DataFrame({"text": ["alpha", "beta"], "n": [Fraction(1, 3), 1]})
    with pytest.raises(ValueError, match="Fraction is not an exact JSON number") as caught:
        verascan.split(
            frame,
            eval_size=1,
            methods=["exact"],
            seed=0,
            output_train=str(train),
            output_eval=str(evaluation),
            show_progress=False,
        )
    assert not isinstance(caught.value, OverflowError)
    assert "Maximum recursion level reached" not in str(caught.value)
    assert train.read_bytes() == b"TRAIN-KEEP"
    assert evaluation.read_bytes() == b"EVAL-KEEP"
    assert list(frame["n"]) == [Fraction(1, 3), 1]


def test_hunt13_cli_fraction_exits_2_and_keeps_files(tmp_path, monkeypatch):
    source = tmp_path / "input.jsonl"
    source.write_text('{"text":"alpha"}\n', encoding="utf-8")
    train = tmp_path / "train.json"
    evaluation = tmp_path / "eval.json"
    _keep(train, b"TRAIN-KEEP")
    _keep(evaluation, b"EVAL-KEEP")
    frame = pd.DataFrame({"text": ["alpha", "beta"], "n": [Fraction(10**400), 1]})
    original = load_eval_payload

    def load_frame(source, **kwargs):
        return original(frame, column=kwargs.get("column", "text"))

    monkeypatch.setattr("verascan.loaders.load_eval_payload", load_frame)
    result = _run(
        "split",
        "--input",
        source,
        "--eval-size",
        "1",
        "--methods",
        "exact",
        "--seed",
        "0",
        "--output-train",
        train,
        "--output-eval",
        evaluation,
    )
    _user_error(result, "is not an exact JSON number")
    assert "OverflowError" not in result.output
    assert "Traceback" not in result.output
    assert train.read_bytes() == b"TRAIN-KEEP"
    assert evaluation.read_bytes() == b"EVAL-KEEP"


def test_hunt13_complex_exports_full_precision(tmp_path):
    frame = pd.DataFrame(
        {
            "text": ["alpha", "beta", "gamma"],
            "n": [
                np.complex128(_PRECISE),
                [_PRECISE],
                np.array([_PRECISE, 1 + 2j]),
            ],
        },
        dtype=object,
    )
    path = tmp_path / "rows.json"
    _keep(path)
    write_dataset(frame, str(path), column="text")
    precise = {"imag": _PRECISE.imag, "real": _PRECISE.real}
    plain = {"imag": 2.0, "real": 1.0}
    _expect(
        path,
        [
            {"text": "alpha", "n": precise},
            {"text": "beta", "n": [precise]},
            {"text": "gamma", "n": [precise, plain]},
        ],
    )
    assert isinstance(frame["n"].iloc[0], np.complex128)
    assert frame["n"].iloc[0] == np.complex128(_PRECISE)

    zero_d = tmp_path / "zero.jsonl"
    write_dataset(
        pd.DataFrame({"text": ["alpha"], "n": [np.array(np.complex128(1 + 2j))]}),
        str(zero_d),
        column="text",
    )
    _expect(zero_d, [{"text": "alpha", "n": plain}])


def test_hunt13_python_complex_nonfinite_stays_null(tmp_path):
    frame = pd.DataFrame(
        {"text": ["alpha", "beta"], "n": [1 + 2j, complex(1, float("nan"))]},
        dtype=object,
    )
    path = tmp_path / "rows.json"
    write_dataset(frame, str(path), column="text")
    _expect(
        path,
        [
            {"text": "alpha", "n": {"imag": 2.0, "real": 1.0}},
            {"text": "beta", "n": {"imag": None, "real": 1.0}},
        ],
    )
    csv_path = tmp_path / "rows.csv"
    write_dataset(frame.iloc[:1], str(csv_path), column="text")
    assert csv_path.read_text(encoding="utf-8") == '"text","n"\n"alpha","(1+2j)"\n'


def test_hunt13_wide_complex_raises_before_open(tmp_path):
    if np.finfo(np.longdouble).nmant == np.finfo(np.float64).nmant:
        pytest.skip("NumPy longdouble has no extra precision on this platform")
    wide = np.clongdouble(1) / np.clongdouble(10) + (np.clongdouble(1) / np.clongdouble(3)) * 1j
    frame = pd.DataFrame({"text": ["alpha", "beta"], "n": [wide, 1]}, dtype=object)
    train = tmp_path / "train.json"
    evaluation = tmp_path / "eval.json"
    _keep(train, b"TRAIN-KEEP")
    _keep(evaluation, b"EVAL-KEEP")
    with pytest.raises(ValueError, match="is not an exact JSON number") as caught:
        verascan.split(
            frame,
            eval_size=1,
            methods=["exact"],
            seed=0,
            output_train=str(train),
            output_eval=str(evaluation),
            show_progress=False,
        )
    assert not isinstance(caught.value, OverflowError)
    assert "Maximum recursion level reached" not in str(caught.value)
    assert train.read_bytes() == b"TRAIN-KEEP"
    assert evaluation.read_bytes() == b"EVAL-KEEP"

    exact = tmp_path / "exact.json"
    write_dataset(
        pd.DataFrame({"text": ["alpha"], "n": [np.clongdouble(1 + 2j)]}),
        str(exact),
        column="text",
    )
    _expect(exact, [{"text": "alpha", "n": {"imag": 2.0, "real": 1.0}}])


def test_hunt13_nonfinite_complex_part_does_not_hide_inexact_finite_part(tmp_path):
    if np.finfo(np.longdouble).nmant == np.finfo(np.float64).nmant:
        pytest.skip("NumPy longdouble has no extra precision on this platform")
    wide = np.clongdouble(np.longdouble("0.1")) + np.clongdouble(complex(0, float("inf")))
    frame = pd.DataFrame({"text": ["alpha"], "n": [np.array(wide)]})
    path = tmp_path / "rows.json"
    _keep(path)
    with pytest.raises(ValueError, match="is not an exact JSON number"):
        write_dataset(frame, str(path), column="text")
    assert path.read_bytes() == b"KEEP"


def test_hunt13_wide_finite_values_outside_float_range_raise(tmp_path):
    limits = np.finfo(np.longdouble)
    if limits.maxexp == np.finfo(np.float64).maxexp:
        pytest.skip("NumPy longdouble has no extra range on this platform")
    for value in (limits.max, np.clongdouble(limits.max)):
        frame = pd.DataFrame({"text": ["alpha"], "n": [np.array([value])]})
        path = tmp_path / "rows.jsonl"
        _keep(path)
        with pytest.raises(ValueError, match="is not an exact JSON number"):
            write_dataset(frame, str(path), column="text")
        assert path.read_bytes() == b"KEEP"


def test_hunt13_non_string_text_column_exports(tmp_path):
    frame = pd.DataFrame({0: ["alpha", 17], "meta": [1, 2]})
    report = verascan.check(["alpha"], frame, column=0, methods=["exact"], show_progress=False)
    assert report.eval_texts == ["alpha", "17"]
    assert [match.eval_text for match in report.matches] == ["alpha"]

    flagged = tmp_path / "flagged.json"
    cleaned = tmp_path / "cleaned.jsonl"
    table = tmp_path / "cleaned.csv"
    _keep(flagged)
    _keep(cleaned)
    _keep(table)
    report.to_contaminated(str(flagged))
    report.to_cleaned(str(cleaned))
    report.to_cleaned(str(table))
    _expect(flagged, [{"0": "alpha", "meta": 1}])
    _expect(cleaned, [{"0": "17", "meta": 2}])
    assert table.read_text(encoding="utf-8") == '"0","meta"\n"17","2"\n'
    assert list(report.contaminated_eval()[0]) == ["alpha"]
    assert list(report.cleaned_eval()[0]) == [17]

    train = tmp_path / "train.json"
    evaluation = tmp_path / "eval.csv"
    _keep(train, b"TRAIN-KEEP")
    _keep(evaluation, b"EVAL-KEEP")
    returned_train, returned_eval = verascan.split(
        frame,
        eval_size=1,
        methods=["exact"],
        seed=0,
        column=0,
        output_train=str(train),
        output_eval=str(evaluation),
        show_progress=False,
    )
    _expect(train, [{"0": "17", "meta": 2}])
    assert evaluation.read_text(encoding="utf-8") == '"0","meta"\n"alpha","1"\n'
    assert list(returned_train[0]) == [17]
    assert list(returned_eval[0]) == ["alpha"]
    assert list(returned_train.columns) == [0, "meta"]


def test_hunt13_split_without_outputs_returns_int_column_frames():
    frame = pd.DataFrame({0: ["alpha", "beta"], "meta": [1, 2]})
    train, evaluation = verascan.split(
        frame,
        eval_size=1,
        methods=["exact"],
        seed=0,
        column=0,
        show_progress=False,
    )
    assert list(train[0]) == ["beta"]
    assert list(evaluation[0]) == ["alpha"]
    assert list(train["meta"]) == [2]
    assert list(evaluation["meta"]) == [1]


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (np.array(np.int64(99)), 99),
        (np.array(np.int64(-(2**63))), -(2**63)),
        (np.array(np.uint64(2**64 - 1)), 2**64 - 1),
        (np.array(True), True),
    ],
)
def test_hunt13_zero_d_array_exports_its_scalar(tmp_path, value, expected):
    frame = pd.DataFrame({"text": ["alpha"], "n": [value]})
    path = tmp_path / "rows.json"
    _keep(path)
    write_dataset(frame, str(path), column="text")
    _expect(path, [{"text": "alpha", "n": expected}])
    assert path.read_bytes() != b"KEEP"


def test_hunt13_zero_d_integer_split_writes_both_files(tmp_path):
    frame = pd.DataFrame(
        {
            "text": ["alpha", "beta"],
            "n": [np.array(np.int64(99)), np.array(np.uint64(2**64 - 1))],
        }
    )
    train = tmp_path / "train.jsonl"
    evaluation = tmp_path / "eval.json"
    _keep(train, b"TRAIN-KEEP")
    _keep(evaluation, b"EVAL-KEEP")
    verascan.split(
        frame,
        eval_size=1,
        methods=["exact"],
        seed=0,
        output_train=str(train),
        output_eval=str(evaluation),
        show_progress=False,
    )
    _expect(evaluation, [{"text": "alpha", "n": 99}])
    _expect(train, [{"text": "beta", "n": 2**64 - 1}])
    csv_path = tmp_path / "rows.csv"
    write_dataset(frame.iloc[:1], str(csv_path), column="text")
    assert csv_path.read_text(encoding="utf-8") == '"text","n"\n"alpha","99"\n'


def test_hunt13_integer_scalar_and_vector_stay_exact(tmp_path):
    maximum = np.uint64(2**64 - 1)
    values = [
        np.int64(99),
        np.array([-(2**63), 2**63 - 1, 2**53 + 1], dtype=np.int64),
        np.array([[maximum]], dtype=np.uint64),
        {"array": np.array([maximum], dtype=object), "series": pd.Series([maximum], dtype=object)},
    ]
    frame = pd.DataFrame({"text": ["alpha", "beta", "gamma", "delta"], "n": values})
    path = tmp_path / "rows.json"
    write_dataset(frame, str(path), column="text")
    _expect(
        path,
        [
            {"text": "alpha", "n": 99},
            {"text": "beta", "n": [-(2**63), 2**63 - 1, 2**53 + 1]},
            {"text": "gamma", "n": [[int(maximum)]]},
            {"text": "delta", "n": {"array": [int(maximum)], "series": [int(maximum)]}},
        ],
    )


def test_hunt13_unsupported_zero_d_array_raises_value_error_before_open(tmp_path):
    value = np.array(np.datetime64("2000-01-01", "ns"))
    frame = pd.DataFrame({"text": ["alpha"], "meta": [value]})
    path = tmp_path / "rows.json"
    _keep(path)
    with pytest.raises(ValueError, match="ndarray cannot be exported as JSON"):
        write_dataset(frame, str(path), column="text")
    assert path.read_bytes() == b"KEEP"


def test_hunt13_object_array_decimal_nan_leaves_the_destination(tmp_path):
    frame = pd.DataFrame(
        {"text": ["alpha"], "meta": [np.array([Decimal("NaN")], dtype=object)]}
    )
    path = tmp_path / "rows.json"
    _keep(path)
    with pytest.raises(ValueError, match="NaN is not a finite JSON number"):
        report = verascan.check(["other"], frame, methods=["exact"], show_progress=False)
        report.to_cleaned(str(path))
    assert path.read_bytes() == b"KEEP"
    assert isinstance(frame["meta"].iloc[0][0], Decimal)


def test_hunt13_sub_six_token_passage_stays_off_containment_cap(semantic_stub):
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
