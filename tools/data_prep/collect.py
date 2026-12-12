"""Opt-in, bounded pinned GitHub file collection. Never runs downloaded code.

python -m tools.data_prep.collect           # network only for missing pinned files
python -m tools.data_prep.collect --offline # verify cache, forbid network
Uses the already-configured gh CLI, never reads or logs authentication secrets.
"""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import PurePosixPath
import re
import subprocess
from urllib.parse import quote

from .common import DATA, ROOT, digest_bytes, inside, load_json, write_json, atomic_write


def validate_config(config: dict) -> None:
    date.fromisoformat(config["collection_date"])
    for name in ("maximum_file_bytes", "maximum_total_bytes"):
        if type(config[name]) is not int or config[name] <= 0:
            raise ValueError("Collection budgets must be positive integer bytes")
    identifiers, paths = set(), set()
    for source in config["sources"]:
        if not re.fullmatch(r"[a-z0-9_]+", source["id"]) or source["id"] in identifiers:
            raise ValueError("Invalid or duplicated source ID")
        identifiers.add(source["id"])
        if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", source["repository"]):
            raise ValueError("Invalid repository name")
        if not re.fullmatch(r"[a-f0-9]{40}", source["revision"]):
            raise ValueError("An immutable commit SHA is required")
        for filename in source["files"]:
            path = PurePosixPath(filename)
            if not filename or not path.parts or path.is_absolute() or ".." in path.parts or "\\" in filename or str(path) != filename:
                raise ValueError("Unsafe or noncanonical upstream path")
            key = (source["id"], source["revision"], filename)
            if key in paths:
                raise ValueError("Duplicated collection target")
            paths.add(key)


def collect(offline: bool = False) -> dict:
    config = load_json(DATA / "manifests/collection_config.json")
    validate_config(config)  # All configured paths checked before any request.
    inventory_path = DATA / "manifests/raw_inventory.json"
    previous = load_json(inventory_path) if inventory_path.exists() else {"files": []}
    old = {entry["local_path"]: entry for entry in previous["files"]}
    if len(old) != len(previous["files"]):
        raise ValueError("Duplicate raw inventory paths")
    entries = []
    total = 0
    downloaded = 0
    for source in config["sources"]:
        repo, revision = source["repository"], source["revision"]
        for filename in source["files"]:
            relative = f"data/raw/github/{source['id']}/{revision}/{filename}"
            path = inside(ROOT, relative)
            endpoint = f"repos/{repo}/contents/{quote(filename, safe='/')}?ref={revision}"
            if path.exists():
                content = path.read_bytes()
                if relative not in old or digest_bytes(content) != old[relative]["sha256"] or len(content) != old[relative]["bytes"]:
                    raise ValueError(f"Unregistered or modified raw file: {relative}")
                print(f"Verified cached: {source['id']}/{filename}")
            else:
                if offline:
                    raise ValueError("Missing raw file in offline mode: " + relative)
                size_result = subprocess.run(
                    ["gh", "api", endpoint, "--jq", ".size"],
                    capture_output=True, check=True, timeout=30,
                )
                size = int(size_result.stdout)
                if not 0 <= size <= config["maximum_file_bytes"] or total + size > config["maximum_total_bytes"]:
                    raise ValueError("Remote file exceeds collection budget")
                result = subprocess.run(
                    ["gh", "api", endpoint, "-H", "Accept: application/vnd.github.raw+json"],
                    capture_output=True, check=True, timeout=60,
                )
                content = result.stdout
                if len(content) != size or len(content) > config["maximum_file_bytes"]:
                    raise ValueError("Content differs from metadata size or exceeds budget")
                if relative in old and digest_bytes(content) != old[relative]["sha256"]:
                    raise ValueError("Pinned remote bytes differ from recorded checksum")
                if total + len(content) > config["maximum_total_bytes"]:
                    raise ValueError("Collection exceeds total budget")
                content.decode("utf-8")
                atomic_write(path, content)
                downloaded += 1
                print(f"Collected: {source['id']}/{filename} ({len(content)} bytes)")
            content.decode("utf-8")
            total += len(content)
            if len(content) > config["maximum_file_bytes"] or total > config["maximum_total_bytes"]:
                raise ValueError("Cached collection exceeds configured budget")
            entries.append({
                "source_id": source["id"], "repository": repo, "revision": revision,
                "upstream_path": filename, "local_path": relative,
                "url": f"https://github.com/{repo}/blob/{revision}/{filename}",
                "api_url": "https://api.github.com/" + endpoint,
                "sha256": digest_bytes(content), "bytes": len(content),
                "collection_date": old.get(relative, {}).get("collection_date", config["collection_date"]),
            })
            # Preserve first collection dates and retired raw snapshots. No deletions.
            combined = {**old, **{entry["local_path"]: entry for entry in entries}}
            write_json(inventory_path, {"schema_version": 1, "files": list(combined.values())})
    print(f"Verified {len(entries)} pinned files, {total} bytes; downloaded {downloaded}; no source code executed.")
    return {"files": len(entries), "bytes": total, "downloaded": downloaded}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Verify cached raw data without network access")
    args = parser.parse_args()
    collect(offline=args.offline)


if __name__ == "__main__":
    main()
