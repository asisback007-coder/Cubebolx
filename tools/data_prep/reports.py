"""Measured pilot statistics and readable reports; no estimated model tokens."""

from __future__ import annotations

from collections import Counter, defaultdict
from .common import DATA, ROOT, atomic_write, digest_bytes, load_json, load_jsonl, write_json


def distribution(rows: list[dict], key: str) -> dict[str, int]:
    return dict(sorted(Counter(row[key] for row in rows).items()))


def statistics(candidates: list[dict], approved: list[dict], quarantined: list[dict],
               duplicates: list[dict], near: list[dict], inventory: list[dict],
               leakage: dict, source_decisions: list[dict], taxonomy: dict) -> dict:
    synthetic = [r for r in candidates if r["origin"] == "synthetic"]
    text = [m["content"] for r in approved for m in r["messages"]]
    exact_removed = sum("exact_duplicate" in r["reasons"] for r in quarantined)
    primary = Counter(r["categories"][0] for r in approved)
    tags = Counter(c for r in approved for c in r["categories"])
    candidate_tags = Counter(c for r in candidates for c in r["categories"])
    split_objective = defaultdict(Counter)
    for r in approved:
        split_objective[r["objective"]][r["split"]] += 1
    payload_dirs = ("raw", "synthetic", "curation", "processed", "validated", "splits", "quarantine", "licenses")
    storage = {}
    for name in payload_dirs:
        files = [p for p in (DATA / name).rglob("*") if p.is_file()]
        storage[name] = {"files": len(files), "bytes": sum(p.stat().st_size for p in files)}
    return {
        "schema_version": 1, "collection_date": load_json(DATA / "manifests/source_registry.json")["review_date"], "pilot_version": "v1",
        "counts": {"candidate_records": len(candidates), "approved_local_pilot_records": len(approved),
            "quarantined_candidate_records": len(quarantined), "synthetic_authored_records": len(synthetic),
            "synthetic_approved_records": sum(r["origin"] == "synthetic" for r in approved),
            "external_approved_records": sum(r["origin"] == "external_adapted" for r in approved),
            "raw_files": len(inventory), "raw_bytes": sum(f["bytes"] for f in inventory),
            "raw_mbpp_records": len(load_json(ROOT / next(f["local_path"] for f in inventory if f["upstream_path"] == "mbpp/sanitized-mbpp.json"))),
            "source_records_not_exported": len(source_decisions),
            "independent_human_fact_checked_records": 0,
            "source_fidelity_checked_records": sum(r["verification"]["status"] == "source_fidelity_checked" for r in approved),
            "code_syntax_checked_not_executed_records": sum(r["verification"]["status"] == "syntax_checked_not_executed" for r in approved),
            "arithmetic_checked_records": sum(r["verification"]["status"] == "arithmetic_checked" for r in approved),
            "arithmetic_assertions_checked": sum(len(r["verification"].get("checks", [])) for r in approved),
            "multi_turn_dialogue_records": sum(sum(m["role"] == "user" for m in r["messages"]) >= 2 for r in approved),
            "records_with_any_ai_contribution": sum(r["ai_generated"] for r in approved),
            "instruction_only_ai_records": sum(r["generation_scope"] == "instruction_only_answer_extracted" for r in approved)},
        "quality_gates": {"raw_files_hash_verified": len(inventory),
            "candidate_privacy_scans": len(candidates),
            "privacy_flagged_candidates": sum(bool(set(r["reasons"]) & {"email_candidate", "phone_candidate", "private_key_candidate", "credential_candidate", "credential_assignment_candidate", "control_character", "bidi_control"}) for r in quarantined),
            "language_profile": "English labels and agent reading; no automatic language classifier or native-speaker certification",
            "accuracy_scope": "Agent source/answer review plus source-fidelity, syntax and declared exact-arithmetic checks; not general factual certification",
            "approved_fraction_of_candidates": len(approved) / len(candidates) if candidates else 0},
        "verification_status_distribution": dict(sorted(Counter(r["verification"]["status"] for r in approved).items())),
        "categories": {"primary": {c: primary[c] for c in taxonomy["categories"]},
            "multilabel_approved": {c: tags[c] for c in taxonomy["categories"]},
            "multilabel_candidates": {c: candidate_tags[c] for c in taxonomy["categories"]},
            "note": "Primary counts sum to unique records. Multilabel counts overlap; topic tags do not certify factual breadth."},
        "source_distribution": dict(sorted(Counter(r["provenance"]["source_id"] for r in approved).items())),
        "objective_distribution": distribution(approved, "objective"),
        "split_distribution": distribution(approved, "split"),
        "split_by_objective": {key: dict(sorted(value.items())) for key, value in sorted(split_objective.items())},
        "duplicate_screening": {"exact_groups": len(duplicates), "exact_removed": exact_removed,
            "exact_removed_fraction_of_candidates": exact_removed / len(candidates) if candidates else 0,
            "near_candidate_pairs": len(near), "near_pairs_are_not_confirmed_duplicates": True,
            "scope": "Only candidates passing initial gates are screened: normalized conversations (code indentation preserved), exact prompt-context conflicts, word 4-gram / number-masked and character-similarity grouping; no semantic guarantee."},
        "quarantine_reasons": dict(sorted(Counter(reason for r in quarantined for reason in r["reasons"]).items())),
        "source_exclusion_reasons": dict(sorted(Counter(r["reason"] for r in source_decisions).items())),
        "leakage": leakage,
        "text_measurements": {"messages": len(text), "unicode_characters": sum(len(t) for t in text),
            "whitespace_delimited_words": sum(len(t.split()) for t in text),
            "model_tokens": None, "tokenizer": None,
            "note": "Words/characters measured on approved message contents only. No model-token estimate; tokenizer not implemented."},
        "storage": {"payload_by_directory": storage,
            "payload_bytes": sum(v["bytes"] for v in storage.values()),
            "scope": "Measured data payload/evidence directories; excludes generated reports/manifests, source code, caches and Git internals. Multiple representations are not additional unique examples."},
        "limitations": ["No independent human factual verification.", "AI factual drafts are excluded from approved splits.",
            "Syntax-only source-code checks; reference programs not executed.",
            "Privacy screening is heuristic and can miss identifying information.",
            "No semantic leakage guarantee; source benchmark contamination beyond collected inputs is unknown.",
            "English-only, small and technically biased pilot; not sufficient for language-model pretraining.",
            "Synthetic local-use policy is not an externally verified distribution license; this also applies to new instructions attached to source excerpts."],
    }


def source_manifest(registry: dict, inventory: list[dict], candidates: list[dict], approved: list[dict]) -> dict:
    sources = []
    for source in registry["sources"]:
        item = dict(source)
        raw = [entry for entry in inventory if entry["source_id"] == source["id"]]
        item["collected_files"] = [{"path": r["local_path"], "sha256": r["sha256"], "bytes": r["bytes"], "url": r["url"]} for r in raw]
        item["collected_file_count"] = len(raw)
        item["curated_candidate_records"] = sum(r["provenance"]["source_id"] == source["id"] for r in candidates)
        item["approved_records"] = sum(r["provenance"]["source_id"] == source["id"] for r in approved)
        item["collected_bytes"] = sum(r["bytes"] for r in raw)
        item["collected_raw_records"] = None if raw else 0
        if source["id"] == "mbpp_sanitized":
            item["collected_raw_records"] = len(load_json(ROOT / next(r["local_path"] for r in raw if r["upstream_path"].endswith(".json"))))
        elif source["origin"] == "synthetic":
            item["collected_raw_records"] = item["curated_candidate_records"]
            item["authored_seed_files"] = [{"path": str(p.relative_to(ROOT)), "sha256": digest_bytes(p.read_bytes()),
                "bytes": p.stat().st_size, "records": len(load_jsonl(p))} for p in sorted((DATA / "synthetic").rglob("*.jsonl"))]
            item["collected_bytes"] = sum(p["bytes"] for p in item["authored_seed_files"])
        item["count_note"] = "Counts computed locally; documentation files have no pre-existing conversation-record count. Zero means not ingested, not empty upstream."
        sources.append(item)
    content_ids = {s["id"] for s in registry["sources"]}
    supporting = [entry for entry in inventory if entry["source_id"] not in content_ids]
    return {**registry, "sources": sources, "supporting_artifacts_not_training_sources": supporting}


def write_reports(stats: dict, sources: dict) -> None:
    write_json(DATA / "manifests/dataset_statistics.json", stats)
    write_json(DATA / "manifests/sources.json", sources)
    counts = stats["counts"]
    lines = ["CUBEBOLX PILOT — ACTUAL DATA QUALITY REPORT", "Collection date: " + stats["collection_date"], "",
        "'Approved' means passed the documented local license/structure/review gates.",
        "It does NOT mean all answers are independently verified true.", "",
        "MEASURED COUNTS"]
    lines.extend(f"{key}: {value}" for key, value in counts.items())
    for heading, value in (("GATE RESULTS", stats["quality_gates"]),
                           ("VERIFICATION STATUS", stats["verification_status_distribution"]),
                           ("QUARANTINE REASONS", stats["quarantine_reasons"]),
                           ("SOURCE EXCLUSIONS", stats["source_exclusion_reasons"]),
                           ("SPLITS", stats["split_distribution"]),
                           ("LEAKAGE CHECKS", stats["leakage"]),
                           ("DUPLICATE SCREENING", stats["duplicate_screening"])):
        lines.extend(["", heading])
        lines.extend(f"{key}: {item}" for key, item in value.items())
    lines.extend(["", "LIMITATIONS", *["- " + item for item in stats["limitations"]]])
    atomic_write(DATA / "reports/quality_report.txt", ("\n".join(lines) + "\n").encode())
    lines = ["CUBEBOLX PILOT — COLLECTION REPORT", "Date: " + stats["collection_date"], "",
        "Existing datasets/tools discovered before work: none (complete non-Git file walk).",
        "New records are a bounded pilot, not a pretraining-scale corpus.", "", "SOURCES"]
    for item in sources["sources"]:
        lines.append(f"{item['name']} | {item['license_id']} | {item['status']} | approved records={item['approved_records']}")
    lines.extend(["", "CATEGORIES (primary / multilabel approved / all candidates)"])
    for category, count in stats["categories"]["primary"].items():
        lines.append(f"{category}: {count} / {stats['categories']['multilabel_approved'][category]} / {stats['categories']['multilabel_candidates'][category]}")
    lines.extend(["", "MEASUREMENTS",
        f"Approved message characters: {stats['text_measurements']['unicode_characters']}",
        f"Approved whitespace words: {stats['text_measurements']['whitespace_delimited_words']}",
        "Model tokens: NOT MEASURED; no tokenizer exists in the engine yet.",
        f"Data payload/evidence bytes: {stats['storage']['payload_bytes']}", "", "ACCESS AND RIGHTS",
        "Three independent content sources ingested through pinned GitHub API paths; no HTML crawl or external installer executed.",
        "Hugging Face dataset cards accessible through page retrieval; bulk downloads not attempted or claimed accessible.",
        "Initial guessed GitHub paths google-research-datasets/mbpp, allenai/ai2_arc and ChilleD/SVAMP returned HTTP 404; corrected sources identified.",
        "OpenBookQA source metadata quarantined for unknown dataset license; no corpus copied.",
        "SciQ and current OpenStax biology excluded for noncommercial restrictions; SVAMP upstream rights/evaluation lineage unresolved.",
        "OASST1 deferred for full artifact/privacy/thread review. Synthetic redistribution terms require owner review.",
        "Some external READMEs ask users to install frameworks/pretrained resources; these unrelated instructions were not followed.",
        "No model trained, new dependency installed, engine implementation modified, commit/push/publication performed.", "", "NEXT STEPS",
        f"1. Human-review the approved sample and {stats['quarantine_reasons'].get('factual_review_required', 0)} factual drafts; attach independent evidence before promoting factual claims.",
        "2. Establish synthetic distribution rights and desired commercial/noncommercial profile before publishing a combined dataset.",
        "3. Add authoritative science/history/geography sources with clear content licenses; technical sources currently dominate.",
        "4. Only after consent/privacy/tree audit, consider a small English OASST1 batch, preserving tree-level splits and synthetic flags.",
        "5. Expand with independently reviewed concepts, not number-swapped templates; keep whole source documents/problem families together.",
        "6. Measure true token counts with the owner's tokenizer later; do not train a tokenizer on held-out splits.",
        "7. Keep this conversation-supervision corpus separate from any future clean document pretraining corpus."])
    atomic_write(DATA / "reports/collection_report.txt", ("\n".join(lines) + "\n").encode())
