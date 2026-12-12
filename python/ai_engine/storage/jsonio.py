"""Strict finite JSON and atomic local writes; no arbitrary object loading."""
from __future__ import annotations
import json
import os
from pathlib import Path
import tempfile


def dumps(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(',', ':'))


def loads(text: str):
    def pairs(items):
        result = {}
        for k,v in items:
            if k in result:
                raise ValueError('Duplicate JSON key')
            result[k] = v
        return result
    def invalid(_):
        raise ValueError('Nonfinite JSON constant')
    value = json.loads(text, object_pairs_hook=pairs, parse_constant=invalid)
    # Also rejects overflowing finite-looking literals such as 1e999.
    dumps(value)
    return value


def atomic_bytes(path: Path, content: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.cubebolx-', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def write_json(path: Path, value) -> None:
    atomic_bytes(path, (dumps(value)+'\n').encode('utf-8'))
