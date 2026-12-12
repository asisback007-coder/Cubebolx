"""Disposable, content-addressed extraction caches; global gates still rerun.

A changed source/selection only invalidates its extraction unit. Synthetic units
are individual JSONL files. Removing this cache cannot change dataset content.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from .common import digest_bytes, load_json, stable_json, write_json


class AdapterCache:
    def __init__(self, directory: Path, force: bool = False) -> None:
        self.directory = directory
        self.force = force
        self.hits = 0
        self.misses = 0
        self.invalid_entries = 0
        self.units: dict[str, dict] = {}

    def get(self, unit: str, inputs: Any, produce: Callable[[], Any]) -> Any:
        fingerprint = digest_bytes(stable_json(inputs).encode("utf-8"))
        path = self.directory / (digest_bytes(unit.encode()) + ".json")
        if path.exists() and not self.force:
            try:
                saved = load_json(path)
                if saved["fingerprint"] == fingerprint:
                    actual = digest_bytes(stable_json(saved["payload"]).encode("utf-8"))
                    if actual != saved["payload_sha256"]:
                        raise ValueError("Extraction cache checksum mismatch")
                    self.hits += 1
                    self.units[unit] = {"fingerprint": fingerprint, "payload_sha256": actual}
                    return saved["payload"]
            except (ValueError, KeyError, TypeError):
                self.invalid_entries += 1
        payload = produce()
        checksum = digest_bytes(stable_json(payload).encode("utf-8"))
        write_json(path, {"fingerprint": fingerprint, "payload_sha256": checksum, "payload": payload})
        self.misses += 1
        self.units[unit] = {"fingerprint": fingerprint, "payload_sha256": checksum}
        return payload

    def run_counts(self) -> dict[str, int]:
        return {"extraction_cache_hits": self.hits, "extraction_units_rebuilt": self.misses,
                "invalid_cache_entries_rebuilt": self.invalid_entries}
