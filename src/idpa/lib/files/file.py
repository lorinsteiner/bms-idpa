import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

DEFAULT_ENCODING = "utf-8"
DEFAULT_JSON_INDENT = 2


def ensure_dir(path: Path) -> Path:
    """Ensure that the directory containing the given path exists. Create it if not."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_text(path: Path, content: str) -> Path:
    """Save plain text to a file in the default encoding UTF-8."""
    ensure_dir(path.parent)
    path.write_text(content, encoding=DEFAULT_ENCODING)
    return path


def save_bytes(path: Path, content: bytes) -> Path:
    """Save raw bytes to a file. Example: images."""
    ensure_dir(path.parent)
    path.write_bytes(content)
    return path


def _json_default(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    if isinstance(value, Path):
        return str(value)
    return str(value)


def save_json(path: Path, data: Any) -> Path:
    """Save data structure as JSON to a file."""
    content = json.dumps(data, indent=DEFAULT_JSON_INDENT, default=_json_default)
    return save_text(path, content)
