"""Data loading utilities — normalise any supported input into a list of strings.

Supported sources:
- ``list[str]`` and ``list[dict]``
- :class:`pandas.DataFrame`
- CSV file path
- JSON or JSONL file path
- HuggingFace ``datasets.Dataset`` (when ``datasets`` is installed)
"""

from __future__ import annotations

import csv
import io
import json
import math
import os
import re
import stat
import sys
from collections import Counter
from collections.abc import Callable, Generator, Iterable, Iterator
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from threading import Lock
from typing import Any, NamedTuple, cast

import numpy as np
import pandas as pd

from verascan._decimal_text import decimal_text
from verascan.normalize import require_unicode_text

# Type alias for anything the public API accepts as a dataset.
DataInput = str | pd.DataFrame | list[str] | list[dict[str, Any]] | Any

_HF_DATASET_TYPE: type | None = None
_DATA_SUFFIXES = {".csv", ".jsonl", ".json"}
_BAD_UTF8_BYTES = re.compile(r"[\udc80-\udcff]")
_CSV_LIMIT_LOCK = Lock()
_JSON_WHITESPACE = " \t\r\n"
# Count levels within a record, excluding the surrounding dataset array.
_MAX_JSON_DEPTH = 1000


class LoadedEval(NamedTuple):
    """Texts plus original tabular rows (when the source was not a bare list)."""

    texts: list[str]
    records: list[dict[str, Any]] | None = None
    columns: list[str] | None = None
    frame: pd.DataFrame | None = None

    def _records_frame(self, indices: list[int] | None = None) -> pd.DataFrame:
        assert self.records is not None
        columns = self.columns
        if columns is None:
            columns = list(dict.fromkeys(key for row in self.records for key in row))
        records = self.records if indices is None else [self.records[i] for i in indices]
        labels = pd.Index(columns, dtype=object, tupleize_cols=False)
        return pd.DataFrame(records, columns=labels, dtype=object)

    def take(self, indices: list[int]) -> list[str] | pd.DataFrame:
        """Return original rows in order, preserving labels and values."""
        if self.frame is not None:
            return cast("pd.DataFrame", self.frame.iloc[indices].reset_index(drop=True))
        if self.records is None:
            return [self.texts[i] for i in indices]

        frame = self._records_frame()
        for position, (_, series) in enumerate(frame.items()):
            # Infer dtypes for homogeneous Python numbers. Mixed or NumPy
            # objects can lose integer precision, float width or missing values.
            if len(series):
                kind = type(series.iat[0])
                if kind in (bool, int, float) and all(type(value) is kind for value in series):
                    # Apart from native integer dtypes, pandas may try converting to float.
                    if kind is int and not all(-(2**63) <= value < 2**64 for value in series):
                        continue
                    frame.isetitem(position, series.infer_objects())
        return cast("pd.DataFrame", frame.iloc[indices].reset_index(drop=True))


def _get_hf_dataset_type() -> type | None:
    """Lazily resolve ``datasets.Dataset`` to avoid hard dependency."""
    global _HF_DATASET_TYPE  # noqa: PLW0603
    if _HF_DATASET_TYPE is None:
        try:
            from datasets import Dataset  # type: ignore[import-untyped]

            _HF_DATASET_TYPE = Dataset
        except ImportError:
            pass
    return _HF_DATASET_TYPE


def _utf8_lines(path: str, *, newline: str | None = None) -> Generator[str, None, None]:
    """Decode UTF-8 while keeping the physical line of a bad byte."""
    with open(path, encoding="utf-8", errors="surrogateescape", newline=newline) as fh:
        for number, line in enumerate(fh, 1):
            if number == 1:
                line = line.removeprefix("\ufeff")
            if _BAD_UTF8_BYTES.search(line):
                try:
                    line.encode("utf-8", errors="surrogateescape").decode("utf-8")
                except UnicodeDecodeError as exc:
                    raise UnicodeDecodeError(
                        exc.encoding,
                        exc.object,
                        exc.start,
                        exc.end,
                        f"{exc.reason} on line {number} of '{path}'",
                    ) from exc
            yield line


@contextmanager
def _large_csv_fields() -> Iterator[None]:
    # The reader uses a process-wide limit while the writer has no field
    # limit. Serialize changes and always restore the original limit.
    with _CSV_LIMIT_LOCK:
        previous_limit = csv.field_size_limit()
        try:
            try:
                csv.field_size_limit(sys.maxsize)
            except OverflowError:
                # Some Python builds use a 32-bit C long for the limit.
                csv.field_size_limit(2**31 - 1)
            yield
        finally:
            csv.field_size_limit(previous_limit)


def _load_csv(path: str, column: str) -> LoadedEval:
    """Read CSV cells as literal text, including NUL and a leading UTF-8 BOM.

    pandas' C parser stops a field at the first ``\\x00``. The stdlib reader
    keeps the same characters JSONL preserves, so a written CSV reloads unchanged.
    """
    with _large_csv_fields():
        return _read_csv(path, column)


def _read_csv(path: str, column: str) -> LoadedEval:
    lines = _utf8_lines(path, newline="")
    reader = csv.reader(lines, strict=True)
    start_line = 1
    try:
        fieldnames = next(reader, [])
        duplicates = [name for name, count in Counter(fieldnames).items() if count > 1]
        if duplicates:
            raise ValueError(f"Duplicate CSV columns {duplicates} on line 1 of '{path}'.")
        if column not in fieldnames:
            raise KeyError(
                f"Column '{column}' not found in CSV file '{path}'. Available columns: {fieldnames}"
            )
        text_index = fieldnames.index(column)
        texts: list[str] = []
        rows: list[dict[str, Any]] = []
        while True:
            start_line = reader.line_num + 1
            fields = next(reader, None)
            if fields is None:
                break
            if not fields:
                continue
            location = f"on line {start_line} of '{path}'"
            if len(fields) > len(fieldnames):
                raise ValueError(f"Extra CSV fields {location}: {fields[len(fieldnames) :]!r}.")
            if text_index >= len(fields):
                raise ValueError(f"Missing text for '{column}' {location}.")
            texts.append(fields[text_index])
            rows.append(dict(zip(fieldnames, fields + [""] * (len(fieldnames) - len(fields)))))
        return LoadedEval(texts, rows, fieldnames)
    except csv.Error as exc:
        raise ValueError(f"Invalid CSV on line {start_line} of '{path}': {exc}") from exc
    finally:
        lines.close()


def _text_value(value: Any, column: str, location: str) -> str:
    if not isinstance(value, str) and pd.api.types.is_scalar(value) and pd.isna(value):
        raise ValueError(f"Missing text for '{column}' {location}.")
    if isinstance(value, memoryview):
        value = value.tobytes()
    if isinstance(value, (bytes, bytearray)):
        # Score the decoded text, as JSON export writes it, not the bytes repr.
        try:
            text = value.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"Text for '{column}' {location} is not valid UTF-8.") from exc
    else:
        text = str(value)
    require_unicode_text(text, f" {location}")
    return text


class _JSONObject(NamedTuple):
    pairs: list[tuple[str, Any]]


class _InvalidJSONConstant(NamedTuple):
    literal: str
    detail: str = "is not a JSON number"


class _JSONNegativeZero(int):
    """Retain the spelling of integer -0 until field-specific decoding."""


_JSON_FLOAT_UNDERFLOW = "underflows the supported JSON float range"
_JSON_FLOAT_OVERFLOW = "is not a finite JSON number"
_JSON_INT_OVERFLOW = "exceeds Python's integer conversion limit"


def _json_too_deep(location: str) -> ValueError:
    return ValueError(f"Invalid JSON {location}: JSON document is nested too deeply.")


def _decode_json_value(
    value: Any, location: str, *, include_fields: bool = False, preserve_decimals: bool = False
) -> Any:
    """Validate every member before duplicate keys can discard a value."""
    try:
        return _walk_json_value(
            value, location, include_fields=include_fields, preserve_decimals=preserve_decimals
        )
    except RecursionError as exc:
        raise _json_too_deep(location) from exc


def _walk_json_value(
    value: Any, location: str, *, include_fields: bool, preserve_decimals: bool
) -> Any:
    # Keep one iterator per open container so the depth budget is independent
    # of the Python call stack. Visit members in source order, including duplicates.
    root: list[Any] = []
    stack: list[tuple[Iterator[tuple[Any, Any]], Any]] = [(iter([(0, value)]), root)]
    while stack:
        items, target = stack[-1]
        entry = next(items, None)
        if entry is None:
            stack.pop()
            continue
        if len(stack) > _MAX_JSON_DEPTH:
            raise RecursionError("JSON record depth limit exceeded")
        key, item = entry
        if isinstance(key, str):
            require_unicode_text(key, f" {location}")
        if isinstance(item, _InvalidJSONConstant):
            literal = "integer literal" if item.detail == _JSON_INT_OVERFLOW else item.literal
            detail = f"{literal} {item.detail}."
            if include_fields and isinstance(key, str):
                field = key if key.isidentifier() else repr(key)
                raise ValueError(f"Invalid report {field} {location}: {detail}")
            raise ValueError(f"Invalid JSON {location}: {detail}")

        decoded: Any = item
        if isinstance(item, _JSONObject):
            decoded = {}
            stack.append((iter(item.pairs), decoded))
        elif isinstance(item, list):
            decoded = []
            stack.append((enumerate(item), decoded))
        elif isinstance(item, str):
            require_unicode_text(item, f" {location}")
        elif isinstance(item, _JSONNegativeZero):
            decoded = 0
        elif isinstance(item, Decimal) and not preserve_decimals:
            decoded = float(item)

        if isinstance(target, list):
            target.append(decoded)
        else:
            target[key] = decoded
    return root[0]


def _parse_json_float(text: str) -> float | _InvalidJSONConstant:
    # A spelled-out number that overflows IEEE-754 becomes inf. parse_constant
    # is not called for it, so keep the original token and reject it later.
    try:
        value = float(text)
    except OverflowError:
        return _InvalidJSONConstant(text, _JSON_FLOAT_OVERFLOW)
    if not math.isfinite(value):
        return _InvalidJSONConstant(text, _JSON_FLOAT_OVERFLOW)
    if value == 0 and any(digit in "123456789" for digit in text.lower().partition("e")[0]):
        return _InvalidJSONConstant(text, _JSON_FLOAT_UNDERFLOW)
    return value


def _parse_json_int(text: str) -> int | _InvalidJSONConstant:
    if text == "-0":
        return _JSONNegativeZero(0)
    try:
        return int(text)
    except ValueError:
        return _InvalidJSONConstant(text, _JSON_INT_OVERFLOW)


def _parse_json(
    text: str,
    *,
    parse_float: Callable[[str], float | Decimal | _InvalidJSONConstant] = _parse_json_float,
) -> Any:
    # Retain pairs and invalid numeric literals until the row location is known.
    return json.loads(
        text,
        object_pairs_hook=_JSONObject,
        parse_constant=_InvalidJSONConstant,
        parse_float=parse_float,
        parse_int=_parse_json_int,
    )


def _records_payload(rows: Iterable[tuple[Any, str]], column: str) -> LoadedEval:
    texts: list[str] = []
    records: list[dict[str, Any]] = []
    columns: dict[str, None] = {}
    for row, location in rows:
        if not isinstance(row, dict):
            raise ValueError(f"Invalid record {location}: expected a JSON object.")
        if column not in row:
            raise KeyError(
                f"Key '{column}' not found {location}. Available keys: {list(row.keys())}"
            )
        texts.append(_text_value(row[column], column, location))
        records.append(row)
        for key in row:
            columns.setdefault(key, None)
    return LoadedEval(texts, records, list(columns) or [column])


def _jsonl_rows(fh: Iterable[str], path: str) -> Iterator[tuple[Any, str]]:
    for line_no, line in enumerate(fh, start=1):
        if not line.strip(_JSON_WHITESPACE):
            continue
        location = f"on line {line_no} of '{path}'"
        try:
            row = _parse_json(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON {location}: {exc}") from exc
        except RecursionError as exc:
            raise _json_too_deep(location) from exc
        yield _decode_json_value(row, location), location


def _json_document_rows(document: Any, path: str) -> Iterator[tuple[Any, str]]:
    rows = document if isinstance(document, list) else [document]
    for index, row in enumerate(rows, 1):
        location = f"at row {index} of '{path}'"
        yield _decode_json_value(row, location), location


def _load_json_payload(path: str, column: str, *, lines: bool) -> LoadedEval:
    if lines:
        fh = _utf8_lines(path, newline="\n")
        try:
            return _records_payload(_jsonl_rows(fh, path), column)
        finally:
            fh.close()
    content = "".join(_utf8_lines(path, newline="\n"))
    try:
        document = _parse_json(content)
    except json.JSONDecodeError as exc:
        # Older releases also accepted JSON Lines under the .json suffix.
        if exc.msg != "Extra data" and content.strip():
            raise ValueError(f"Invalid JSON in '{path}': {exc}") from exc
        return _records_payload(_jsonl_rows(io.StringIO(content), path), column)
    except RecursionError as exc:
        raise _json_too_deep(f"in '{path}'") from exc
    return _records_payload(_json_document_rows(document, path), column)


def _text_column_position(columns: pd.Index, column: str) -> int:
    try:
        if isinstance(column, tuple) and (
            not isinstance(columns, pd.MultiIndex) or len(column) == columns.nlevels
        ):
            # A full tuple can match one position even on a non-unique index.
            positions = columns.get_indexer_for([column])
            if positions[0] == -1:
                raise KeyError(column)
            if len(positions) == 1:
                return int(positions[0])
        else:
            position = columns.get_loc(column)
            if isinstance(position, (int, np.integer)):
                return int(position)
    except KeyError as exc:
        raise KeyError(
            f"Column '{column}' not found in DataFrame. Available columns: {list(columns)}"
        ) from exc
    raise ValueError(f"Text column '{column}' must identify a single DataFrame column.")


def _load_dataframe(df: pd.DataFrame, column: str) -> list[str]:
    values = df.iloc[:, _text_column_position(df.columns, column)]
    return [
        _text_value(value, column, f"at row {index} of the DataFrame")
        for index, value in enumerate(values, 1)
    ]


def _load_hf_dataset(ds: Any, column: str) -> list[str]:
    if column not in ds.column_names:
        raise KeyError(
            f"Column '{column}' not found in HuggingFace Dataset. "
            f"Available columns: {ds.column_names}"
        )
    return [
        _text_value(value, column, f"at row {index} of the Hugging Face dataset")
        for index, value in enumerate(ds[column], 1)
    ]


def _is_file_path_syntax(source: str) -> bool:
    """Check if *source* syntax indicates it was intended as a local file path."""
    p = Path(source)
    if source.startswith(("./", ".\\", "../", "..\\", "/", "\\")) or p.is_absolute():
        return True
    # Hugging Face names never end in a space or dot, so a mistyped
    # 'train.jsonl ' or 'train.jsonl.' is a missing local file, not a dataset.
    suffix = Path(source.rstrip(" .")).suffix.lower()
    return suffix in {".csv", ".jsonl", ".json", ".tsv", ".parquet", ".txt"}


def is_local_source(source: str) -> bool:
    """Identify local paths, including directories and broken links."""
    return _is_file_path_syntax(source) or os.path.lexists(source)


def is_hf_dataset_name(source: object) -> bool:
    """Whether *source* loads by name from Hugging Face, where split and config apply.

    Mirrors :func:`load_eval_payload`: files, lists, DataFrames and Dataset
    objects never read a split or config, so passing one would be ignored.
    """
    return isinstance(source, (str, os.PathLike)) and not is_local_source(str(source))


def require_hf_dataset_name(option: str, value: object, source: object, role: str) -> None:
    """Reject a split or config that the *role* source would silently ignore."""
    if value is not None and not is_hf_dataset_name(source):
        raise ValueError(f"{option} requires a Hugging Face dataset name for {role}.")


def _process_hf_dataset(ds: Any, column: str) -> LoadedEval:
    """Extract texts and tabular records from a Hugging Face Dataset or DatasetDict."""
    if hasattr(ds, "keys") and not hasattr(ds, "column_names"):
        if "train" in ds:
            ds = ds["train"]
        elif "test" in ds:
            ds = ds["test"]
        else:
            first_key = next(iter(ds.keys()))
            ds = ds[first_key]

    texts = _load_hf_dataset(ds, column)
    if hasattr(ds, "to_pandas"):
        frame = ds.to_pandas()
        return LoadedEval(
            texts=texts,
            records=cast(list[dict[str, Any]], frame.to_dict(orient="records")),
            columns=list(frame.columns),
        )
    return LoadedEval(
        texts=texts,
        records=[{column: text} for text in texts],
        columns=list(getattr(ds, "column_names", [column])),
    )


def load_eval_payload(
    source: DataInput,
    *,
    column: str = "text",
    split: str | None = None,
    config: str | None = None,
    default_split: str = "train[:2000]",
) -> LoadedEval:
    """Load *source* as texts plus original records (when tabular).

    Returns a :class:`LoadedEval`. ``records`` / ``columns`` are ``None`` when
    *source* is a ``list[str]`` so callers can round-trip list vs table types.
    CSV cells are read as literal strings, including embedded NUL characters.
    A leading UTF-8 BOM is accepted on CSV, JSON, and JSONL. Other tabular
    inputs reject missing text values (including null and NaN) with
    ``ValueError``. Non-missing values are converted to strings, and literal
    empty strings are valid text.
    """
    # --- list[str] / list[dict] -------------------------------------------
    if isinstance(source, list):
        if not source:
            return LoadedEval(texts=[], records=None, columns=None)
        if all(isinstance(item, str) for item in source):
            for index, item in enumerate(source, 1):
                require_unicode_text(item, f" at row {index} of the input list")
            return LoadedEval(texts=cast(list[str], source), records=None, columns=None)
        if all(isinstance(item, dict) for item in source):
            return _records_payload(
                ((item, f"in dict at index {idx}") for idx, item in enumerate(source)), column
            )
        raise TypeError(
            "When passing a list, all elements must be strings or all elements must be dictionaries."
        )

    # --- pandas DataFrame -------------------------------------------------
    if isinstance(source, pd.DataFrame):
        frame = source.copy()
        texts = _load_dataframe(frame, column)
        columns = list(frame.columns)
        # Keep report metadata available for unique labels. The frame is the
        # source for row exports and preserves both label identity and dtypes.
        records = None
        if frame.columns.is_unique:
            records = [dict(zip(columns, row)) for row in frame.itertuples(index=False, name=None)]
        return LoadedEval(texts, records, columns, frame)

    # --- HuggingFace Dataset (optional) -----------------------------------
    hf_type = _get_hf_dataset_type()
    if hf_type is not None and isinstance(source, hf_type):
        return _process_hf_dataset(source, column)

    # --- file path or HuggingFace dataset name ----------------------------
    if isinstance(source, (str, os.PathLike)):
        path = str(source)
        path_obj = Path(path)

        # Existing local file
        if path_obj.is_file():
            ext = path_obj.suffix.lower()
            if ext == ".csv":
                return _load_csv(path, column)
            if ext in {".jsonl", ".json"}:
                return _load_json_payload(path, column, lines=ext == ".jsonl")

            raise ValueError(
                f"Unsupported file extension '{ext}' for '{path}'. Supported: .csv, .jsonl, .json"
            )

        if path_obj.is_dir():
            raise IsADirectoryError(f"Dataset path '{path}' is a directory.")
        if is_local_source(path):
            raise FileNotFoundError(
                f"Not a data file: '{path}'. "
                f"Pass a file path, list[str], DataFrame, or Hugging Face Dataset object."
            )

        # Non-file string: attempt Hugging Face dataset load
        try:
            from datasets import load_dataset  # type: ignore[import-untyped]
        except ImportError as exc:
            raise ImportError(
                f"Cannot load dataset '{path}': datasets library is not installed. "
                'Install with pip install "verascan[hf]".'
            ) from exc

        target_split = split if split is not None else default_split
        try:
            if config:
                ds = load_dataset(path, config, split=target_split)
            else:
                ds = load_dataset(path, split=target_split)
        except Exception as exc:
            raise ValueError(
                f"Could not load '{path}' as a Hugging Face dataset (and it is not an existing local file): {exc}"
            ) from exc

        return _process_hf_dataset(ds, column)

    raise TypeError(
        f"Unsupported data source type: {type(source).__name__}. "
        f"Expected list[str], pandas DataFrame, file path (CSV/JSONL), "
        f"or HuggingFace Dataset."
    )


def load_texts(
    source: DataInput,
    *,
    column: str = "text",
    split: str | None = None,
    config: str | None = None,
    default_split: str = "train[:2000]",
) -> list[str]:
    """Load *source* and return a flat list of text strings.

    CSV cells retain their original text, including empty cells and NUL
    characters. A leading UTF-8 BOM is ignored on CSV and JSONL. Missing text
    values in other tabular sources raise ``ValueError``; literal strings such
    as ``"None"``, ``"nan"`` and ``""`` remain valid.

    Parameters
    ----------
    source:
        One of:

        - a ``list[str]``
        - a :class:`pandas.DataFrame` containing a text column
        - a file path ending in ``.csv``, ``.jsonl`` or ``.json``
        - a HuggingFace ``datasets.Dataset`` or dataset name string
    column:
        Name of the text column to extract (used for DataFrames / Datasets / CSV / JSONL).
    split:
        Split to load when *source* is a Hugging Face dataset name.
    config:
        Optional dataset configuration when *source* is a Hugging Face dataset name.
    default_split:
        Default split to use if *split* is not provided (default: ``"train[:2000]"``).

    Returns
    -------
    list[str]
    """
    return load_eval_payload(
        source,
        column=column,
        split=split,
        config=config,
        default_split=default_split,
    ).texts


def validate_dataset_output(path: str) -> None:
    ext = Path(path).suffix.lower()
    if ext not in _DATA_SUFFIXES:
        raise ValueError(
            f"Unsupported export extension '{ext}' for '{path}'. Supported: .csv, .jsonl, .json"
        )


def _file_identity(path: Path) -> tuple[int, int] | None:
    try:
        info = path.stat()
    except FileNotFoundError:
        return None
    return info.st_dev, info.st_ino


def validate_output_paths(inputs: Iterable[object], outputs: dict[str, str | None]) -> None:
    """Reject colliding files and directory requirements before writing."""
    for option, output in outputs.items():
        # An empty path is not "omitted": fail closed instead of writing nothing.
        # --output-json keeps its pinned "must end in .json" error for ''.
        if isinstance(output, str) and not output and option != "--output-json":
            raise ValueError(f"{option} path must not be empty.")
    if not any(outputs.values()):
        return
    sources = [
        (path, path.resolve(), _file_identity(path))
        for source in inputs
        if isinstance(source, (str, os.PathLike)) and is_local_source(os.fspath(source))
        for path in [Path(source)]
    ]
    destinations: dict[str, tuple[Path, tuple[int, int] | None]] = {}
    for option, output in outputs.items():
        if not output:
            continue
        path = Path(output)
        resolved = path.resolve()
        identity = _file_identity(path)
        for source, source_path, source_id in sources:
            if resolved == source_path or (identity is not None and identity == source_id):
                raise ValueError(
                    f"{option} path '{output}' must differ from input dataset '{source}'."
                )
        for previous, (previous_path, previous_id) in destinations.items():
            if resolved == previous_path or (identity is not None and identity == previous_id):
                raise ValueError(f"{previous} and {option} must use different paths.")
            if previous_path in resolved.parents or resolved in previous_path.parents:
                raise ValueError(f"{previous} and {option} cannot be nested output paths.")
        if identity is not None and not stat.S_ISREG(path.stat().st_mode):
            raise ValueError(f"{option} path '{output}' must be a regular file.")
        destinations[option] = resolved, identity


def _selected_export(
    payload: LoadedEval, indices: list[int]
) -> tuple[list[str] | pd.DataFrame, list[str] | None]:
    """Rows to export, in the form ``write_dataset`` already accepts."""
    texts = [payload.texts[i] for i in indices] if payload.texts else []
    if payload.frame is not None:
        return payload.frame.iloc[indices], texts
    if payload.records is None:
        return texts, None
    return payload._records_frame(indices), texts if payload.texts else None


def write_dataset_rows(
    payload: LoadedEval,
    indices: list[int],
    path: str,
    *,
    column: str,
) -> None:
    """Export selected original rows without inferring column types."""
    data, texts = _selected_export(payload, indices)
    write_dataset(data, path, column=column, texts=texts)


def _render_dataset_rows(
    payload: LoadedEval,
    indices: list[int],
    path: str,
    *,
    column: str,
) -> str:
    """Render selected rows. The destination is not opened."""
    data, texts = _selected_export(payload, indices)
    rendered = write_dataset(data, path, column=column, texts=texts, _return_text=True)
    return "" if rendered is None else rendered


def _commit_dataset_text(path: str, text: str) -> None:
    """Write an export that has already been rendered."""
    with Path(path).open("w", encoding="utf-8", newline="") as output:
        output.write(text)


def _json_export_key(key: Any) -> str:
    """JSON object key for a column label or a nested mapping key."""
    if isinstance(key, date):
        rendered = _json_tabular_default(key)
        return rendered if isinstance(rendered, str) else str(rendered)
    return str(key)


def _json_column_keys(columns: pd.Index) -> list[str]:
    """Reject repeated labels before a JSON or JSONL destination is opened.

    ``Index.is_unique`` treats ``"1"`` and ``1`` as different labels. Both become
    the JSON key ``"1"``, so the later value would replace the text that was scored.
    """
    labels = [_json_export_key(column) for column in columns]
    if not columns.is_unique or len(labels) != len(set(labels)):
        raise ValueError("DataFrame columns must be unique for JSON record exports.")
    return labels


def _json_tabular_default(value: Any) -> Any:
    if isinstance(value, Fraction):
        return _json_exact_fraction(value)
    if isinstance(value, memoryview):
        value = value.tobytes()
    if isinstance(value, (bytes, bytearray)):
        return value.decode("utf-8")
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    # Preserve pandas' representations for timestamps and other non-JSON types.
    try:
        return json.loads(pd.Series([value], dtype=object).to_json(orient="values"))[0]
    except (OverflowError, TypeError) as exc:
        raise ValueError(
            f"Dataset value of type {type(value).__name__} cannot be exported as JSON."
        ) from exc


def _json_decimal(value: Decimal) -> float:
    """Convert a finite Decimal without turning a nonzero value into zero."""
    message = f"{decimal_text(value)} is not a finite JSON number."
    if not value.is_finite():
        raise ValueError(message)
    try:
        as_float = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(message) from exc
    if not math.isfinite(as_float):
        raise ValueError(message)
    if as_float == 0 and not value.is_zero():
        raise ValueError(f"{decimal_text(value)} underflows the supported JSON float range.")
    return as_float


def _json_float(value: float | np.floating[Any]) -> float | None:
    """Preserve missing floats and reject lossy conversions from wider NumPy types."""
    if isinstance(value, np.floating):
        if not np.isfinite(value):
            return None
        converted = float(value)
        if value != converted:
            raise ValueError(f"{value!s} is not an exact JSON number.")
        return converted
    return float(value) if math.isfinite(value) else None


def _json_exact_fraction(value: Fraction) -> float:
    """Write a fraction when the JSON number round-trips through float exactly."""
    try:
        as_float = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError("Fraction is not an exact JSON number.") from exc
    if not math.isfinite(as_float) or Fraction(as_float) != value:
        raise ValueError("Fraction is not an exact JSON number.")
    return as_float


def _json_temporal(value: np.datetime64 | np.timedelta64) -> int | None:
    """Use pandas' millisecond convention with exact integer arithmetic."""
    if np.isnat(value):
        return None
    unit, step = np.datetime_data(value.dtype)
    message = f"{value!s} is not an exact millisecond value for JSON export."
    if unit in {"Y", "M"}:
        if isinstance(value, np.timedelta64):
            raise ValueError(f"{value!s} has no fixed duration in milliseconds.")
        days = value.astype("datetime64[D]")
        if np.isnat(days) or days.astype(value.dtype) != value:
            raise ValueError(message)
        value, unit, step = days, "D", 1

    # Fixed-length units expressed in attoseconds. Python integers avoid both
    # wraparound on the forward cast and overflow on negative reverse casts.
    scales = {
        "W": 604_800 * 10**18,
        "D": 86_400 * 10**18,
        "h": 3_600 * 10**18,
        "m": 60 * 10**18,
        "s": 10**18,
        "ms": 10**15,
        "us": 10**12,
        "ns": 10**9,
        "ps": 10**6,
        "fs": 10**3,
        "as": 1,
        "generic": 10**15,
    }
    ticks = int(value.astype(np.int64)) * step
    milliseconds, remainder = divmod(ticks * scales[unit], 10**15)
    # NumPy reserves the most negative int64 value for NaT.
    if remainder or not -(2**63) < milliseconds < 2**63:
        raise ValueError(message)
    return milliseconds


def _json_export_value(value: Any) -> Any:
    """Convert one value to a JSON scalar, mapping or iterable of array items."""
    if isinstance(value, (dict, list, tuple, set, frozenset, pd.Series, pd.Index)):
        return value
    if isinstance(value, np.ndarray):
        if value.dtype.kind in "mM" or value.dtype.names is not None:
            # Iteration keeps the dtype of temporal scalars and structured fields.
            return iter(value) if value.ndim else _json_export_value(value[()])
        if value.dtype.kind in "bcfiuOSU":
            return _json_export_value(value.tolist())
    if isinstance(value, np.void) and value.dtype.names is not None:
        return (value[name] for name in value.dtype.names)
    if isinstance(value, (np.datetime64, np.timedelta64)):
        return _json_temporal(value)
    if isinstance(value, pd.Timestamp):
        return _json_temporal(value.to_datetime64())
    if isinstance(value, pd.Timedelta):
        return _json_temporal(value.to_timedelta64())
    if value is pd.NaT:
        return None
    if isinstance(value, datetime) and value.utcoffset() is not None:
        # Subtract the UTC epoch directly, including instants just outside
        # Python's representable datetime years after timezone adjustment.
        return _json_export_value(value - datetime(1970, 1, 1, tzinfo=timezone.utc))
    if isinstance(value, date):
        return _json_temporal(np.datetime64(value))
    if isinstance(value, timedelta):
        milliseconds, remainder = divmod(value, timedelta(milliseconds=1))
        if remainder:
            raise ValueError(f"{value!s} is not an exact millisecond value for JSON export.")
        return milliseconds
    if isinstance(value, Decimal):
        return _json_decimal(value)
    if isinstance(value, (float, np.floating)):
        return _json_float(value)
    if isinstance(value, (complex, np.complexfloating)):
        return {"imag": value.imag, "real": value.real}
    if value is None or isinstance(value, (str, int)):
        return value
    return _json_export_value(_json_tabular_default(value))


_NESTED_DATASET_VALUE = "Dataset value is nested too deeply."


def _encode_json_record(record: dict[str, Any], encoder: json.JSONEncoder) -> str:
    """Encode JSON containers iteratively using the reader's record depth budget."""
    parts = ["{"]
    stack: list[tuple[Iterator[tuple[int, tuple[Any, Any]]], set[str] | None]] = [
        (enumerate(record.items()), set())
    ]
    while stack:
        entries, labels = stack[-1]
        entry = next(entries, None)
        if entry is None:
            stack.pop()
            parts.append("]" if labels is None else "}")
            continue
        if len(stack) >= _MAX_JSON_DEPTH:
            raise RecursionError("JSON record depth limit exceeded")
        index, (key, item) = entry
        if index:
            parts.append(",")
        if labels is not None:
            label = _json_export_key(key)
            if label in labels:
                raise ValueError("JSON object keys must be unique for record exports.")
            labels.add(label)
            parts.extend((encoder.encode(label), ":"))

        value = _json_export_value(item)
        if isinstance(value, dict):
            parts.append("{")
            stack.append((enumerate(value.items()), set()))
        elif isinstance(value, (list, tuple, set, frozenset, pd.Series, pd.Index, Iterator)):
            parts.append("[")
            stack.append((enumerate((None, child) for child in value), None))
        else:
            parts.append(encoder.encode(value))
    return "".join(parts)


def _unique_csv_header(column: Any, label: str, used: set[str]) -> str:
    """Header for a label whose displayed name already belongs to another column."""
    type_name = type(column).__name__
    candidate = f"{label} [{type_name}]"
    suffix = 2
    while candidate in used:
        candidate = f"{label} [{type_name}.{suffix}]"
        suffix += 1
    used.add(candidate)
    return candidate


def _disambiguated_csv_headers(columns: pd.Index, formatted: list[str]) -> list[str] | None:
    """Keep a string column's header when a different label displays the same way.

    Repeated equal labels stay repeated. The literal string label keeps the
    shared header, including when other labels also format as an empty string.
    """
    groups: dict[str, list[int]] = {}
    for index, label in enumerate(formatted):
        groups.setdefault(label, []).append(index)
    used = set(formatted)
    headers = None
    for label, indexes in groups.items():
        if len(indexes) < 2 or len(columns.take(indexes).unique()) == 1:
            continue
        if headers is None:
            headers = list(formatted)
        keepers = [
            index
            for index in indexes
            if isinstance(columns[index], str) and columns[index] == label
        ]
        if not keepers:
            keepers = [indexes[0]]
        for index in indexes:
            if index not in keepers:
                headers[index] = _unique_csv_header(columns[index], label, used)
    return headers


def _pandas_csv_text(frame: pd.DataFrame, header: bool | list[str] = True) -> str:
    # Quoting all fields preserves whitespace and embedded CR/LF, including in one-column CSVs.
    buffer = io.StringIO(newline="")
    frame.to_csv(buffer, index=False, quoting=csv.QUOTE_ALL, header=header)
    return buffer.getvalue()


def _formatted_csv_header(frame: pd.DataFrame) -> list[str]:
    header = _pandas_csv_text(frame.iloc[:0])
    with _large_csv_fields():
        return next(csv.reader(io.StringIO(header)), [])


def _render_csv(frame: pd.DataFrame) -> str:
    views = [
        (row, column, value)
        for column, (_, series) in enumerate(frame.items())
        if series.dtype == object
        for row, value in enumerate(series)
        if isinstance(value, memoryview)
    ]
    if views:
        frame = frame.copy()
        for row, column, value in views:
            frame.iat[row, column] = value.tobytes()
    if isinstance(frame.columns, pd.MultiIndex):
        return _pandas_csv_text(frame)
    formatted = _formatted_csv_header(frame)
    columns = frame.columns
    if len(formatted) != len(columns):
        return _pandas_csv_text(frame)
    headers = _disambiguated_csv_headers(columns, formatted)
    if headers is None:
        return _pandas_csv_text(frame)
    return _pandas_csv_text(frame, headers)


def write_dataset(
    data: list[str] | pd.DataFrame,
    path: str,
    *,
    column: str,
    texts: list[str] | None = None,
    _return_text: bool = False,
) -> str | None:
    """Export a text list or a table, with optional preloaded text values.

    Rendering and depth validation finish before the destination is opened.
    """
    validate_dataset_output(path)
    if isinstance(data, list):
        frame = pd.DataFrame({column: data})
    elif texts is not None:
        frame = data.copy()
        frame.isetitem(_text_column_position(frame.columns, column), texts)
    else:
        frame = data
    extension = Path(path).suffix.lower()
    if extension == ".csv":
        try:
            text = _render_csv(frame)
        except RecursionError as exc:
            raise ValueError(_NESTED_DATASET_VALUE) from exc
    else:
        keys = _json_column_keys(frame.columns)
        lines = extension == ".jsonl"
        encoder = json.JSONEncoder(
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        )
        try:
            encoded = [
                _encode_json_record(dict(zip(keys, row)), encoder)
                for row in frame.itertuples(index=False, name=None)
            ]
        except RecursionError as exc:
            raise ValueError(_NESTED_DATASET_VALUE) from exc
        except (OverflowError, TypeError) as exc:
            raise ValueError("Dataset value cannot be exported as JSON.") from exc
        text = "".join(f"{row}\n" for row in encoded) if lines else "[" + ",".join(encoded) + "]"
    require_unicode_text(text, " in dataset export")
    if _return_text:
        return text
    _commit_dataset_text(path, text)
    return None
