"""Step 1 - load a CSV or JSON dataset into a pandas DataFrame of strings."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any, BinaryIO, Union

import pandas as pd

SUPPORTED_EXTENSIONS = (".csv", ".json")

Source = Union[str, Path, bytes, bytearray, BinaryIO]


class DatasetError(Exception):
    """Raised when the dataset cannot be read or is unusable."""


def _read_bytes(source: Source) -> bytes:
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.is_file():
            raise DatasetError(f"Dataset file not found: {path}")
        return path.read_bytes()
    if isinstance(source, (bytes, bytearray)):
        return bytes(source)
    if hasattr(source, "getvalue"):          # Streamlit UploadedFile / BytesIO
        return source.getvalue()
    if hasattr(source, "read"):
        data = source.read()
        return data if isinstance(data, bytes) else str(data).encode("utf-8")
    raise DatasetError(f"Unsupported dataset source type: {type(source).__name__}")


def _decode(raw: bytes) -> str:
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise DatasetError("Could not decode the file. Please save it as UTF-8.")


def _records_from_json(obj: Any) -> list:
    """Accept a list of records, or a dict that wraps a list of records."""
    if isinstance(obj, list):
        return obj
    if isinstance(obj, dict):
        for value in obj.values():
            if isinstance(value, list) and value and all(isinstance(v, dict) for v in value):
                return value
        if all(not isinstance(v, (dict, list)) for v in obj.values()):
            return [obj]                      # a single flat record
    raise DatasetError(
        "JSON must be a list of records, or an object containing a list of records."
    )


def _stringify(df: pd.DataFrame) -> pd.DataFrame:
    """Convert every cell to a plain string; missing values become ''."""

    def convert(value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, float) and pd.isna(value):
            return ""
        return str(value)

    return df.map(convert)


def load_dataset(source: Source, file_name: str | None = None) -> pd.DataFrame:
    """Read a CSV/JSON file (path, bytes or uploaded file) as an all-string DataFrame."""
    name = file_name or (
        Path(source).name if isinstance(source, (str, Path)) else getattr(source, "name", "")
    )
    suffix = Path(str(name)).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise DatasetError(
            f"Unsupported file type '{suffix or 'unknown'}'. Please provide a .csv or .json file."
        )

    text = _decode(_read_bytes(source))
    if not text.strip():
        raise DatasetError("The dataset file is empty.")

    try:
        if suffix == ".csv":
            df = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)
        else:
            df = pd.json_normalize(_records_from_json(json.loads(text)))
    except DatasetError:
        raise
    except Exception as exc:                  # malformed CSV / JSON
        raise DatasetError(f"Could not parse the dataset: {exc}") from exc

    if df.empty or len(df.columns) == 0:
        raise DatasetError("The dataset contains no records.")
    return _stringify(df)
