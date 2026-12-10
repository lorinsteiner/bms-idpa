import csv
from collections.abc import Mapping, Sequence
from dataclasses import asdict, fields, is_dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from idpa.lib.files.file import ensure_dir, DEFAULT_ENCODING


def _to_row_dict(row: Any) -> dict[str, Any]:
    if is_dataclass(row) and not isinstance(row, type):
        return asdict(row)
    if isinstance(row, Mapping):
        return dict(row)
    raise TypeError(f"CSV row must be a dataclass instance or mapping, got {type(row).__name__}.")


def _to_fieldnames(row: Any) -> list[str]:
    if is_dataclass(row) and not isinstance(row, type):
        return [field.name for field in fields(row)]
    if isinstance(row, Mapping):
        return [str(key) for key in row.keys()]
    raise TypeError(f"Cannot infer CSV fieldnames from {type(row).__name__}.")


def save_csv(
    path: Path,
    rows: Sequence[Any],
) -> Path:
    """Save a sequence of dataclass instances or mappings to a CSV file."""
    resolved_fieldnames = _to_fieldnames(rows[0])

    ensure_dir(path.parent)
    with path.open("w", newline="", encoding=DEFAULT_ENCODING) as file:
        writer = csv.DictWriter(file, fieldnames=resolved_fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(_to_row_dict(row))

    return path


def append_csv_row(
    path: Path,
    row: Any,
) -> Path:
    """Append a single dataclass instance or mapping to a CSV file."""
    resolved_fieldnames = _to_fieldnames(row)
    ensure_dir(path.parent)
    write_header = not path.exists() or path.stat().st_size == 0

    with path.open("a", newline="", encoding=DEFAULT_ENCODING) as file:
        writer = csv.DictWriter(file, fieldnames=resolved_fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(_to_row_dict(row))

    return path


def read_csv(path: Path) -> list[dict[str, str]]:
    """Read a CSV file into a list of dictionaries."""
    with path.open("r", newline="", encoding=DEFAULT_ENCODING) as file:
        return list(csv.DictReader(file))


def read_csv_dataframe(path: Path) -> pd.DataFrame:
    """Read a CSV file into a pandas DataFrame."""
    try:
        return pd.read_csv(path, encoding=DEFAULT_ENCODING)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()
