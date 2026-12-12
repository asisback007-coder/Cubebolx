"""Offline incremental pilot build. No downloads, model training or source execution.

python -m tools.data_prep.build          # reuse unchanged extraction units
python -m tools.data_prep.build --force  # rebuild units; must produce the same data
Validated files are audit unions. Future experiments must use objective-specific
train/validation/test shards, never train on the validated union itself.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path

from . import adapters
from .cache import AdapterCache
from .common import DATA, ROOT, atomic_write, digest_bytes, inside, load_json, load_jsonl, write_json, write_jsonl
from .reports import source_manifest, statistics, write_reports
from .splitting import assign_splits, leakage_report, screen_duplicates
from .validation import PRIVACY_PATTERNS, validate_record

PRIVACY_REASONS = set(PRIVACY_PATTERNS) | {"phone_candidate", "control_character", "bidi_control"}
GENERATED_MANIFESTS = ("split_assignments.json", "dataset_statistics.json", "sources.json", "licenses.json", "processing_state.json")
GENERATED_REPORTS = ("quality_report.txt", "collection_report.txt", "duplicate_candidates.json")


def verify_inventory(entries: list[dict]) -> None:
    paths = set()
    for entry in entries:
        if entry["local_path"] in paths:
            raise ValueError("Duplicate raw inventory path")
        paths.add(entry["local_path"])
        content = inside(ROOT, entry["local_path"]).read_bytes()
        if digest_bytes(content) != entry["sha256"] or len(content) != entry["bytes"]:
            raise ValueError("Raw snapshot integrity check failed: " + entry["local_path"])
        content.decode("utf-8")


def protect_generated_outputs() -> None:
    """Never silently overwrite a manually edited, previously generated artifact."""
    path = DATA / "manifests/output_inventory.json"
    if not path.exists():
        return
    for entry in load_json(path)["files"]:
        output = inside(ROOT, entry["path"])
        if output.exists() and digest_bytes(output.read_bytes()) != entry["sha256"]:
            raise ValueError("Generated output was manually modified; preserve/reconcile it before rebuilding: " + entry["path"])


def verify_record_provenance(row: dict, contents: dict[Path, bytes]) -> None:
    """Recheck raw hashes and source-derived content, including cached records."""
    info = row["provenance"]
    path = inside(ROOT, info["raw_path"])
    if path not in contents:
        contents[path] = path.read_bytes()
    raw = contents[path]
    if digest_bytes(raw) != info["raw_sha256"]:
        raise ValueError("Record provenance checksum mismatch")
    locator = info["locator"]
    if row["origin"] == "synthetic":
        seeds = load_jsonl(path)
        seed = seeds[locator["line"] - 1]
        expected = [{"role": m["role"], "content": adapters.normalize(m["content"])} for m in seed["messages"]]
        if row["id"] != seed["id"] or row["messages"] != expected:
            raise ValueError("Synthetic output differs from original seed")
    elif info["source_id"] == "mbpp_sanitized":
        seed = load_json(path)[int(locator["json_pointer"].lstrip("/"))]
        expected = [{"role": "user", "content": adapters.normalize(seed["prompt"])},
                    {"role": "assistant", "content": "```python\n" + seed["code"].strip() + "\n```"}]
        if seed["task_id"] != locator["task_id"] or row["messages"] != expected:
            raise ValueError("MBPP output differs from pinned source")
    else:
        text = raw.decode("utf-8")
        start, end = locator["start_character"], locator["end_character_exclusive"]
        if not 0 <= start < end <= len(text):
            raise ValueError("Invalid source character span")
        span = text[start:end]
        actual = adapters.span_locator(text, start, end)
        if any(locator[key] != actual[key] for key in actual):
            raise ValueError("Document source span metadata mismatch")
        render = adapters.glossary_text if "term" in locator else adapters.prose
        if row["messages"][-1]["content"] != render(span):
            raise ValueError("Document answer differs from declared source transformation")


def licenses(inventory: list[dict]) -> None:
    mapping = {
        "CC-BY-4.0.txt": ("cc_by_4_legaltext", "docs/licenses/by/4.0/legalcode.txt"),
        "PSF-LICENSE.txt": ("cpython_faq_3_11_9", "LICENSE"),
        "CARPENTRIES-LICENSE.md": ("carpentries_python", "LICENSE.md"),
    }
    for name, (source, path) in mapping.items():
        entry = adapters.raw_entry(inventory, source, path)
        atomic_write(DATA / "licenses" / name, inside(ROOT, entry["local_path"]).read_bytes())
    write_json(DATA / "manifests/licenses.json", {
        "schema_version": 1, "whole_dataset_relicensed": False,
        "licenses": [
            {"id": "CC-BY-4.0", "text_path": "data/licenses/CC-BY-4.0.txt",
             "requirements": ["retain attribution", "link license", "state changes", "no endorsement claim"],
             "applies_to": ["mbpp_sanitized", "carpentries_python"]},
            {"id": "PSF-2.0", "text_path": "data/licenses/PSF-LICENSE.txt",
             "requirements": ["retain entire license and copyright notices", "summarize changes"],
             "applies_to": ["cpython_faq_3_11_9"]},
            {"id": "LicenseRef-Original-Synthetic-Local-Pilot", "text_path": None,
             "requirements": ["AI-generated disclosure", "local-pilot scope only", "owner/platform rights review before redistribution"],
             "applies_to": ["cubebolx_original_synthetic_v1", "AI-authored instructions paired with external documentation"],
             "note": "A provenance/local-use label, NOT an asserted CC/MIT/public distribution license."},
        ]})


def extract(sources: dict, inventory: list, cache: AdapterCache) -> tuple[list, list]:
    code = {name: digest_bytes((Path(__file__).parent / name).read_bytes())
            for name in ("adapters.py", "common.py", "validation.py")}
    candidates = []
    decisions = []
    for source_id, adapter, selection_file in (
        ("mbpp_sanitized", adapters.mbpp, "mbpp_review.json"),
        ("cpython_faq_3_11_9", adapters.cpython_documents, "document_selections.json"),
        ("carpentries_python", adapters.carpentries_documents, "document_selections.json"),
    ):
        source = sources[source_id]
        inputs = {"code": code, "source": source,
                  "raw": [f for f in inventory if f["source_id"] == source_id],
                  "selection": load_json(DATA / "curation" / selection_file)}
        result = cache.get(source_id, inputs, lambda s=source, a=adapter: a(s, inventory))
        if source_id == "mbpp_sanitized":
            selected, decisions = result
        else:
            selected = result
        candidates.extend(selected)
    source = sources["cubebolx_original_synthetic_v1"]
    for path in sorted((DATA / "synthetic").rglob("*.jsonl")):
        relative = str(path.relative_to(ROOT))
        inputs = {"code": code, "source": source, "seed_path": relative, "sha256": digest_bytes(path.read_bytes())}
        candidates.extend(cache.get(relative, inputs, lambda p=path: adapters.synthetic_file(source, p)))
    return candidates, decisions


def quarantine(row: dict, reasons: list[str]) -> dict:
    if PRIVACY_REASONS.intersection(reasons):
        # Do not duplicate suspected personal/credential text into review exports.
        return {"id": row["id"], "reasons": reasons, "record": None,
                "record_redacted": True, "provenance": row["provenance"],
                "note": "Potentially sensitive text withheld from derived exports. Inspect the already-existing raw seed locally before any further use."}
    return {"id": row["id"], "reasons": reasons, "record": deepcopy(row)}


def build(force: bool = False) -> dict:
    protect_generated_outputs()
    inventory = load_json(DATA / "manifests/raw_inventory.json")["files"]
    verify_inventory(inventory)
    registry = load_json(DATA / "manifests/source_registry.json")
    sources = {s["id"]: s for s in registry["sources"]}
    if len(sources) != len(registry["sources"]):
        raise ValueError("Duplicate source ID")
    taxonomy = load_json(DATA / "manifests/taxonomy.json")
    cache = AdapterCache(DATA / "cache/extractions", force=force)
    candidates, source_decisions = extract(sources, inventory, cache)
    candidates.sort(key=lambda r: r["id"])
    if len({r["id"] for r in candidates}) != len(candidates):
        raise ValueError("Duplicate record ID; refusing ambiguous provenance")
    quarantined, eligible, privacy_held = [], [], set()
    contents: dict[Path, bytes] = {}
    for row in candidates:
        errors = validate_record(row, taxonomy, sources)
        if not errors or errors == ["factual_review_required"]:
            verify_record_provenance(row, contents)
        if errors:
            quarantined.append(quarantine(row, errors))
            if PRIVACY_REASONS.intersection(errors):
                privacy_held.add(row["id"])
        else:
            eligible.append(row)
    exact, response_conflicts, near = screen_duplicates(eligible)
    remaining = []
    for row in eligible:
        if row["id"] in response_conflicts:
            quarantined.append(quarantine(row, ["same_prompt_different_response_review"]))
        else:
            remaining.append(row)
    assignment_path = DATA / "manifests/split_assignments.json"
    prior = load_json(assignment_path) if assignment_path.exists() else {"seed": taxonomy["split_seed"], "groups": {}}
    if prior["seed"] != taxonomy["split_seed"]:
        raise ValueError("Changing the split seed requires a new dataset version")
    split_map, assignments, split_conflicts = assign_splits(remaining, near, prior["groups"], taxonomy["split_seed"])
    redundant = {key for group in exact for key in group["ids"][1:]}
    approved = []
    for row in remaining:
        reasons = []
        if row["id"] in split_conflicts:
            reasons.append("split_constraint_conflict")
        elif row["id"] in redundant:
            reasons.append("exact_duplicate")
        if reasons:
            quarantined.append(quarantine(row, reasons))
            continue
        accepted = deepcopy(row)
        accepted.update(split_map[row["id"]])
        accepted["validation"] = {"profile": "local-pilot-v1", "structural_checks": "passed",
            "license_gate": "passed_for_recorded_scope", "privacy_heuristics": "no_flags",
            "factual_accuracy_certified": False}
        approved.append(accepted)
    leakage = leakage_report(approved)
    positions = {r["id"]: r["split"] for r in approved}
    leakage["near_candidate_pairs_crossing_splits"] = sum(
        p["left"] in positions and p["right"] in positions and positions[p["left"]] != positions[p["right"]] for p in near)
    leakage["official_source_split_violations"] = sum(r.get("source_split", r["split"]) != r["split"] for r in approved)
    if any(value for key, value in leakage.items() if key != "semantic_leakage_guaranteed_absent"):
        raise ValueError("Detected split leakage; refusing export")
    # Known objectives/sources are rewritten, including empty shards. Raw inputs
    # never change, and atomic_write leaves identical output bytes/mtime alone.
    for source in registry["sources"]:
        if source["approved_for_reuse"]:
            write_jsonl(DATA / "processed" / (source["id"] + ".jsonl"),
                        [r for r in candidates if r["provenance"]["source_id"] == source["id"] and r["id"] not in privacy_held])
    for objective in taxonomy["objectives"]:
        selected = [r for r in approved if r["objective"] == objective]
        write_jsonl(DATA / "validated" / (objective + ".jsonl"), selected)
        for split in ("train", "validation", "test"):
            write_jsonl(DATA / "splits" / objective / (split + ".jsonl"), [r for r in selected if r["split"] == split])
    write_jsonl(DATA / "quarantine/review_records.jsonl", sorted(quarantined, key=lambda r: r["id"]))
    write_jsonl(DATA / "quarantine/source_record_decisions.jsonl", source_decisions)
    write_json(DATA / "quarantine/source_holds.json", [s for s in registry["sources"] if not s["approved_for_reuse"]])
    write_json(DATA / "quarantine/document_passage_decisions.json", load_json(DATA / "curation/document_selections.json")["excluded_passages"])
    write_json(DATA / "reports/duplicate_candidates.json", {"scope": "Candidates passing initial schema/rights/review gates",
        "records_screened": len(eligible), "exact": exact, "near_pairs": near,
        "same_prompt_different_responses": sorted(response_conflicts), "split_conflicts": sorted(split_conflicts)})
    write_json(assignment_path, {"schema_version": 1, "seed": taxonomy["split_seed"], "groups": dict(sorted(assignments.items()))})
    licenses(inventory)
    stats = statistics(candidates, approved, quarantined, exact, near, inventory, leakage, source_decisions, taxonomy)
    stats["collection_date"] = registry["review_date"]
    stats["duplicate_screening"]["records_screened"] = len(eligible)
    write_reports(stats, source_manifest(registry, inventory, candidates, approved))
    write_json(DATA / "manifests/processing_state.json", {"schema_version": 1, "units": dict(sorted(cache.units.items())),
        "policy": "Unchanged extraction units reused; all global schema, provenance, privacy, duplicate and split gates rerun."})
    managed = []
    for directory in ("processed", "validated", "splits", "quarantine", "licenses"):
        managed.extend(p for p in (DATA / directory).rglob("*") if p.is_file())
    managed.extend(DATA / "manifests" / name for name in GENERATED_MANIFESTS)
    managed.extend(DATA / "reports" / name for name in GENERATED_REPORTS)
    output_inventory = [{"path": str(path.relative_to(ROOT)), "sha256": digest_bytes(path.read_bytes()), "bytes": path.stat().st_size}
                        for path in sorted(managed)]
    write_json(DATA / "manifests/output_inventory.json", {"schema_version": 1, "files": output_inventory})
    write_json(DATA / "cache/last_build_run.json", cache.run_counts())
    print(f"Candidates: {len(candidates)}; approved local-pilot records: {len(approved)}; candidate holds: {len(quarantined)}")
    print(f"Exact duplicate removals: {stats['duplicate_screening']['exact_removed']}; near candidate pairs: {len(near)}")
    print("Extraction:", cache.run_counts())
    print("Split checks:", leakage)
    print("No model tokens measured; no training or source-code execution performed.")
    return {"statistics": stats, "cache": cache.run_counts()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Bypass disposable extraction caches")
    args = parser.parse_args()
    build(force=args.force)


if __name__ == "__main__":
    main()
