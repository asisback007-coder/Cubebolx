"""Small deterministic file helpers; no network or model imports."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"


def digest_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def stable_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def parse_json(text: str) -> Any:
    """Reject non-JSON numeric constants and ambiguous duplicate object keys."""
    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("Duplicate JSON object key")
            result[key] = value
        return result

    def invalid_constant(value: str) -> None:
        raise ValueError("Non-finite constant is not valid JSON")

    return json.loads(text, object_pairs_hook=pairs, parse_constant=invalid_constant)


def load_json(path: Path) -> Any:
    return parse_json(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            raise ValueError(f"Blank JSONL line: {path.name}:{number}")
        value = parse_json(line)
        if not isinstance(value, dict):
            raise ValueError(f"Non-object JSONL line: {path.name}:{number}")
        records.append(value)
    return records


def atomic_write(path: Path, content: bytes) -> None:
    """Replace a generated file atomically; leave unchanged bytes/mtime alone."""
    if path.exists() and path.read_bytes() == content:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".curation-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(content)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def write_json(path: Path, value: Any) -> None:
    text = json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
    atomic_write(path, (text + "\n").encode("utf-8"))


def write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    atomic_write(path, "".join(stable_json(row) + "\n" for row in records).encode("utf-8"))


def inside(root: Path, relative: str) -> Path:
    """Resolve metadata paths without allowing traversal out of their root."""
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()) or Path(relative).is_absolute():
        raise ValueError("Path must remain inside its declared root")
    return path
