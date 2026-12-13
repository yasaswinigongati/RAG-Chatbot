"""Steps 2-3 - clean the dataset and convert records into searchable documents."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

import pandas as pd

from src import config
from src.data_loader import DatasetError

QUESTION_ALIASES = ("question", "questions", "query", "faq", "q")
ANSWER_ALIASES = ("answer", "answers", "response", "reply", "a")
CATEGORY_ALIASES = ("category", "topic", "section", "type")

SOURCE_ROW_COL = "_source_row"
MISSING_TOKENS = {"", "nan", "none", "null", "n/a", "na"}


@dataclass
class Document:
    """One searchable unit. `source_row` points back to the original dataset row."""

    doc_id: str                       # e.g. "R012" (or "R012-c2" for a chunk)
    source_row: int                   # 1-based data row number in the original file
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Document":
        return cls(
            doc_id=data["doc_id"],
            source_row=int(data["source_row"]),
            text=data["text"],
            metadata=dict(data.get("metadata", {})),
        )


@dataclass
class CleaningReport:
    rows_loaded: int = 0
    empty_rows_removed: int = 0
    incomplete_rows_removed: int = 0
    duplicate_rows_removed: int = 0
    rows_final: int = 0
    question_column: str | None = None
    answer_column: str | None = None
    category_column: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _normalise_cell(value: str) -> str:
    text = re.sub(r"\s+", " ", str(value)).strip()
    return "" if text.lower() in MISSING_TOKENS else text


def find_column(columns: list[str], aliases: tuple[str, ...]) -> str | None:
    lookup = {c.strip().lower(): c for c in columns}
    for alias in aliases:
        if alias in lookup:
            return lookup[alias]
    return None


def clean_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
    """Normalise whitespace, drop empty/incomplete rows and duplicates.

    The original (1-based) row number is kept in `_source_row` so that every
    document can be traced back to the file the user supplied.
    """
    report = CleaningReport(rows_loaded=len(df))

    data = df.copy()
    data.columns = [str(c).strip() for c in data.columns]
    data = data.loc[:, [c for c in data.columns if c and not c.lower().startswith("unnamed")]]
    data[SOURCE_ROW_COL] = range(1, len(data) + 1)

    value_cols = [c for c in data.columns if c != SOURCE_ROW_COL]
    for col in value_cols:
        data[col] = data[col].map(_normalise_cell)
    # drop columns that are completely empty
    value_cols = [c for c in value_cols if (data[c] != "").any()]
    if not value_cols:
        raise DatasetError("The dataset has no usable text content.")
    data = data[value_cols + [SOURCE_ROW_COL]]

    q_col = find_column(value_cols, QUESTION_ALIASES)
    a_col = find_column(value_cols, ANSWER_ALIASES)
    report.category_column = find_column(value_cols, CATEGORY_ALIASES)
    if q_col and a_col and q_col != a_col:
        report.question_column, report.answer_column = q_col, a_col

    # 1. rows where every field is empty
    all_empty = (data[value_cols] == "").all(axis=1)
    report.empty_rows_removed = int(all_empty.sum())
    data = data[~all_empty]

    # 2. rows missing the question or the answer (Q&A datasets only)
    if report.question_column:
        incomplete = (data[q_col] == "") | (data[a_col] == "")
        report.incomplete_rows_removed = int(incomplete.sum())
        data = data[~incomplete]

    # 3. duplicates (case-insensitive, whitespace already normalised)
    key_cols = [q_col, a_col] if report.question_column else value_cols
    keys = data[key_cols].apply(lambda col: col.str.lower()).agg("\x1f".join, axis=1)
    duplicated = keys.duplicated(keep="first")
    report.duplicate_rows_removed = int(duplicated.sum())
    data = data[~duplicated]

    data = data.reset_index(drop=True)
    report.rows_final = len(data)
    if data.empty:
        raise DatasetError("No usable records remain after cleaning the dataset.")
    return data, report


def chunk_text(text: str, max_chars: int = config.MAX_CHUNK_CHARS,
               overlap: int = config.CHUNK_OVERLAP) -> list[str]:
    """Split long text on sentence boundaries into chunks of <= max_chars."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    pieces: list[str] = []
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        while len(sentence) > max_chars:       # a single over-long sentence
            pieces.append(sentence[:max_chars])
            sentence = sentence[max_chars:]
        if sentence:
            pieces.append(sentence)

    chunks: list[str] = []
    current: list[str] = []
    for piece in pieces:
        if current and len(" ".join(current + [piece])) > max_chars:
            chunks.append(" ".join(current))
            tail: list[str] = []                # carry a little context forward
            for prev in reversed(current):
                if len(" ".join([prev] + tail)) > overlap:
                    break
                tail.insert(0, prev)
            current = tail
            while current and len(" ".join(current + [piece])) > max_chars:
                current.pop(0)
        current.append(piece)
    if current:
        chunks.append(" ".join(current))
    return chunks


def dataframe_to_documents(df: pd.DataFrame, report: CleaningReport) -> list[Document]:
    """Convert each cleaned record into one (or a few) searchable documents."""
    documents: list[Document] = []
    q_col, a_col, c_col = report.question_column, report.answer_column, report.category_column
    value_cols = [c for c in df.columns if c != SOURCE_ROW_COL]

    for _, row in df.iterrows():
        source_row = int(row[SOURCE_ROW_COL])
        base_id = f"R{source_row:03d}"
        metadata = {c: row[c] for c in value_cols if row[c] != ""}

        if q_col and a_col:
            header = ""
            if c_col and row[c_col]:
                header += f"Category: {row[c_col]}\n"
            header += f"Question: {row[q_col]}\nAnswer: "
            budget = max(config.MAX_CHUNK_CHARS - len(header), 200)
            parts = chunk_text(row[a_col], budget, config.CHUNK_OVERLAP)
            texts = [header + part for part in parts]
        else:
            body = "\n".join(f"{c}: {row[c]}" for c in value_cols if row[c] != "")
            texts = chunk_text(body, config.MAX_CHUNK_CHARS, config.CHUNK_OVERLAP)

        for index, text in enumerate(texts, start=1):
            doc_id = base_id if len(texts) == 1 else f"{base_id}-c{index}"
            documents.append(Document(doc_id, source_row, text, dict(metadata)))

    if not documents:
        raise DatasetError("No searchable documents could be created from the dataset.")
    return documents
