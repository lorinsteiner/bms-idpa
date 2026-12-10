from dataclasses import dataclass
from pathlib import Path

import pytest

from idpa.lib.files import (
    append_csv_row,
    ensure_dir,
    filename,
    read_csv,
    read_csv_dataframe,
    save_bytes,
    save_csv,
    save_json,
    save_text,
)


@dataclass(frozen=True)
class SampleRow:
    name: str
    value: float


def test_filename_normalizes_extension() -> None:
    generated = filename("K0", ".csv")
    assert generated.startswith("K0_")
    assert generated.endswith(".csv")
    assert ".." not in generated


def test_save_text_bytes_json_create_parent_dirs(tmp_path: Path) -> None:
    text_path = save_text(tmp_path / "nested" / "note.txt", "hello")
    assert text_path.read_text(encoding="utf-8") == "hello"

    bytes_path = save_bytes(tmp_path / "bin" / "data.bin", b"\x01\x02")
    assert bytes_path.read_bytes() == b"\x01\x02"

    json_path = save_json(tmp_path / "json" / "row.json", SampleRow("alpha", 1.5))
    assert '"name": "alpha"' in json_path.read_text(encoding="utf-8")
    assert '"value": 1.5' in json_path.read_text(encoding="utf-8")


def test_ensure_dir(tmp_path: Path) -> None:
    target = ensure_dir(tmp_path / "a" / "b")
    assert target.is_dir()


def test_save_and_read_csv_with_dataclasses(tmp_path: Path) -> None:
    path = tmp_path / "metrics" / "sample.csv"
    rows = [SampleRow("a", 1.0), SampleRow("b", 2.5)]

    save_csv(path, rows)

    loaded = read_csv(path)
    assert loaded == [
        {"name": "a", "value": "1.0"},
        {"name": "b", "value": "2.5"},
    ]


def test_save_csv_empty_rows_raises(tmp_path: Path) -> None:
    with pytest.raises(IndexError):
        save_csv(tmp_path / "empty.csv", [])


def test_append_csv_row_writes_header_once(tmp_path: Path) -> None:
    path = tmp_path / "summary.csv"
    append_csv_row(path, SampleRow("first", 0.5))
    append_csv_row(path, SampleRow("second", 0.9))

    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines == [
        "name,value",
        "first,0.5",
        "second,0.9",
    ]


def test_read_csv_dataframe_parses_types(tmp_path: Path) -> None:
    path = tmp_path / "metrics.csv"
    save_csv(path, [SampleRow("a", 1.0), SampleRow("b", 2.5)])

    df = read_csv_dataframe(path)

    assert list(df.columns) == ["name", "value"]
    assert df["name"].tolist() == ["a", "b"]
    assert df["value"].tolist() == [1.0, 2.5]


def test_read_csv_dataframe_empty_file_returns_empty_dataframe(tmp_path: Path) -> None:
    path = tmp_path / "empty.csv"
    path.write_text("", encoding="utf-8")

    df = read_csv_dataframe(path)

    assert df.empty
