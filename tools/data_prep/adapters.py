"""Auditable adapters for the approved, version-pinned pilot sources.

Only text parsing and AST syntax inspection occur here. Source programs are never
executed. Exact answer spans and transformations are recorded alongside raw hashes.
"""

from __future__ import annotations

import ast
from copy import deepcopy
from pathlib import Path
import re
import textwrap
import unicodedata
from typing import Any

from .common import ROOT, DATA, digest_bytes, inside, load_json, load_jsonl
from .validation import SYNTHETIC_LICENSE

TRANSFORM_VERSION = "pilot-text-v2"


def normalize(text: str) -> str:
    return unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n")).strip()


def prose(text: str) -> str:
    """Remove link/role scaffolding; keep code and list structure, not rewrite facts."""
    text = re.sub(r":\w+:`([^`]+)`", lambda m: m[1].split(" <")[0].lstrip("!~"), text)
    text = re.sub(r"`([^`]+?)\s*<[^>]+>`__?", lambda m: " ".join(m[1].split()), text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = text.replace("``", "`").replace("<kbd>", "").replace("</kbd>", "")
    text = re.sub(r"(?m)^:\s+", "", text)
    text = re.split(r"(?m)^[ \t]*See also:", text, maxsplit=1)[0]
    paragraphs = []
    for block in text.strip("\n").split("\n\n"):
        if not block.strip():
            continue
        if block.startswith("   "):
            paragraphs.append(textwrap.indent(textwrap.dedent(block), "    "))
        else:
            # Do not flatten numbered items into an unbroken paragraph.
            items = re.split(r"\n(?=\d+[).] )", block)
            paragraphs.append("\n".join(re.sub(r"::$", ":", " ".join(line.strip() for line in item.splitlines())) for item in items))
    return normalize("\n\n".join(paragraphs))


def glossary_text(text: str) -> str:
    """Selected glossary definitions use both inline and standalone reference tails."""
    return prose(re.split(r"\bSee also:", text, maxsplit=1)[0])


def raw_entry(inventory: list[dict[str, Any]], source: str, path: str) -> dict[str, Any]:
    matches = [item for item in inventory if item["source_id"] == source and item["upstream_path"] == path]
    if len(matches) != 1:
        raise ValueError(f"Expected one raw file for {source}/{path}")
    return matches[0]


def source_text(entry: dict) -> str:
    return inside(ROOT, entry["local_path"]).read_bytes().decode("utf-8")


def span_locator(text: str, start: int, end: int, **labels: Any) -> dict:
    """Offsets are Unicode-codepoint [start,end); line numbers are 1-based inclusive."""
    if not 0 <= start < end <= len(text):
        raise ValueError("Invalid source span")
    span = text[start:end]
    return {**labels, "start_character": start, "end_character_exclusive": end,
            "start_line": text[:start].count("\n") + 1,
            "end_line": text[:end].count("\n") + (not span.endswith("\n")),
            "span_sha256": digest_bytes(span.encode("utf-8"))}


def record_base(source: dict[str, Any], entry: dict[str, Any], record_id: str,
                group_id: str, objective: str, categories: list[str],
                messages: list[dict[str, str]], locator: Any, status: str,
                generated_prompt: bool = False) -> dict[str, Any]:
    rights = {"id": source["license_id"], "url": source["license_url"],
              "scope": "conditional_reuse_with_attribution_and_notices",
              "applies_to": "extracted_answer" if generated_prompt else "source_prompt_and_answer"}
    if generated_prompt:
        rights["ai_contribution_rights"] = SYNTHETIC_LICENSE
        rights["ai_contribution_note"] = "New instructions are AI-authored. The source license is not a grant of rights to those new instructions; owner/platform review is required before public distribution."
    return {
        "schema_version": 1, "id": record_id, "group_id": group_id,
        "language": "en", "objective": objective, "categories": categories,
        "origin": "external_adapted", "ai_generated": generated_prompt,
        "generation_scope": "instruction_only_answer_extracted" if generated_prompt else "none",
        "messages": [{"role": m["role"], "content": normalize(m["content"])} for m in messages],
        "provenance": {"source_id": source["id"], "source_record_id": record_id,
            "raw_path": entry["local_path"], "raw_sha256": entry["sha256"],
            "revision": entry["revision"], "url": entry["url"], "locator": locator,
            "attribution": source["attribution"],
            "changes": "Selected excerpt; AI-authored instruction; source answer wording retained with line endings/NFC normalized. Documentation roles/links and See also tails removed, prose lines reflowed; no factual rewrites."
                if generated_prompt else "Selected source prompt and unchanged reference code wrapped in Python code fences; outer blank whitespace removed; tests retained in raw only.",
            "transform_version": TRANSFORM_VERSION},
        "license": rights,
        "verification": {"status": status, "independent_human_review": False,
                         "independent_factual_verification": False},
    }


def mbpp(source: dict[str, Any], inventory: list[dict[str, Any]]) -> tuple[list, list]:
    entry = raw_entry(inventory, source["id"], "mbpp/sanitized-mbpp.json")
    rows = load_json(inside(ROOT, entry["local_path"]))
    review = load_json(DATA / "curation/mbpp_review.json")
    selected = set(review["approved_task_ids"])
    if len({row["task_id"] for row in rows}) != len(rows):
        raise ValueError("Ambiguous duplicate MBPP task ID")
    if not selected.issubset({row["task_id"] for row in rows}):
        raise ValueError("Selected MBPP ID absent from pinned snapshot")
    rejected = {r["task_id"]: r for r in review["rejected_after_review"]}
    output, decisions = [], []
    for index, row in enumerate(rows):
        task = row["task_id"]
        external_marker = re.search(r"https?://|www\.|geeksforgeeks|w3resource", row["prompt"] + row["code"], re.I)
        reason = rejected.get(task, {}).get("reason")
        if external_marker:
            reason = "third_party_rights_unresolved"
        if task not in selected or reason:
            decisions.append({"source_id": source["id"], "source_record_id": task,
                "reason": reason or "not_selected_for_pilot",
                "evidence": rejected.get(task, {}).get("evidence"), "raw_path": entry["local_path"]})
            continue
        ast.parse(row["code"])  # Syntax only; intentionally not exec/eval/compile-and-run.
        partition = "prompt" if task <= 10 else "test" if task <= 510 else "validation" if task <= 600 else "train"
        if partition == "prompt":
            raise ValueError("Few-shot source partition must not be selected")
        family = review["family_overrides"].get(str(task), str(task))
        record = record_base(source, entry, f"mbpp-{task}", f"mbpp:{family}",
            "code_generation", ["programming", "computer_science", "problem_solving"],
            [{"role": "user", "content": row["prompt"]},
             {"role": "assistant", "content": "```python\n" + row["code"].strip() + "\n```"}],
            {"task_id": task, "json_pointer": f"/{index}", "fields": ["prompt", "code"]},
            "syntax_checked_not_executed")
        record["source_split"] = partition
        record["verification"]["curator_note"] = review["review_notes"][str(task)]
        record["verification"]["source_tests_executed"] = False
        output.append(record)
    return output, decisions


def cpython_documents(source: dict, inventory: list[dict]) -> list[dict]:
    selection = load_json(DATA / "curation/document_selections.json")
    output = []
    for item in selection["cpython"]:
        entry = raw_entry(inventory, source["id"], "Doc/faq/" + item["file"])
        text = source_text(entry)
        lines = text.splitlines(keepends=True)
        first, last = item["start_line"], item["end_line"]
        if not 1 <= first <= last <= len(lines):
            raise ValueError("Bad document line selection")
        start, end = len("".join(lines[:first - 1])), len("".join(lines[:last]))
        output.append(record_base(source, entry, "cpython-" + item["id"],
            "document:cpython:" + item["file"], "educational_qa", item["categories"],
            [{"role": "user", "content": item["prompt"]},
             {"role": "assistant", "content": prose(text[start:end])}],
            span_locator(text, start, end), "source_fidelity_checked", True))
    return output


def carpentries_documents(source: dict, inventory: list[dict]) -> list[dict]:
    selection = load_json(DATA / "curation/document_selections.json")
    output = []
    entry = raw_entry(inventory, source["id"], "learners/reference.md")
    text = source_text(entry)
    headings = list(re.finditer(r"(?m)^\[([^\]]+)\](?:\{#[^}]+\}|\(#[^)]+\))[ \t]*$", text))
    terms = set(selection["carpentries_glossary_terms"])
    found = set()
    for index, match in enumerate(headings):
        term = match[1]
        if term not in terms:
            continue
        if term in found:
            raise ValueError("Duplicate selected glossary heading")
        found.add(term)
        end = headings[index + 1].start() if index + 1 < len(headings) else len(text)
        slug = re.sub(r"[^a-z0-9]+", "-", term.lower()).strip("-")
        output.append(record_base(source, entry, "carpentries-" + slug,
            "document:carpentries:glossary", "educational_qa",
            ["computer_science", "educational_tutoring"],
            [{"role": "user", "content": f"In software and programming, what does '{term}' mean?"},
             {"role": "assistant", "content": glossary_text(text[match.end():end].strip())}],
            span_locator(text, match.end(), end, term=term), "source_fidelity_checked", True))
    if found != terms:
        raise ValueError("Missing selected glossary term")
    entry = raw_entry(inventory, source["id"], "episodes/11-debugging.md")
    text = source_text(entry)
    for title in selection["carpentries_debugging_sections"]:
        marker = "## " + title + "\n\n"
        if text.count(marker) != 1:
            raise ValueError("Ambiguous or absent debugging section")
        start = text.index(marker) + len(marker)
        end = text.index("\n\n", start)
        slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
        output.append(record_base(source, entry, "carpentries-debug-" + slug,
            "document:carpentries:debugging", "educational_qa",
            ["problem_solving", "programming", "educational_tutoring"],
            [{"role": "user", "content": f"Explain the debugging principle '{title}'."},
             {"role": "assistant", "content": prose(text[start:end])}],
            span_locator(text, start, end, section=title), "source_fidelity_checked", True))
    return output


def documents(sources: dict[str, dict], inventory: list[dict[str, Any]]) -> list[dict]:
    return (cpython_documents(sources["cpython_faq_3_11_9"], inventory)
            + carpentries_documents(sources["carpentries_python"], inventory))


def synthetic_file(source: dict[str, Any], path: Path) -> list[dict]:
    output = []
    checksum = digest_bytes(path.read_bytes())
    for line, seed in enumerate(load_jsonl(path), 1):
        row = deepcopy(seed)
        if row.get("origin") != "synthetic" or row.get("ai_generated") is not True:
            raise ValueError("Every synthetic seed must be clearly labeled")
        row.update({"schema_version": 1, "language": "en", "generation_scope": "all_messages",
            "license": {"id": source["license_id"], "url": None, "scope": "local_pilot_only",
                        "ai_contribution_rights": SYNTHETIC_LICENSE, "applies_to": "all_messages"},
            "provenance": {"source_id": source["id"], "source_record_id": row["id"],
                "raw_path": str(path.relative_to(ROOT)), "raw_sha256": checksum,
                "revision": "pilot-v1", "url": None, "locator": {"line": line},
                "attribution": source["attribution"], "transform_version": TRANSFORM_VERSION,
                "changes": "Original AI-authored seed; line endings/NFC and outer blank whitespace normalized only."}})
        row["messages"] = [{"role": m["role"], "content": normalize(m["content"])} for m in row["messages"]]
        row["verification"].update({"independent_human_review": False,
                                    "independent_factual_verification": False})
        output.append(row)
    return output


def synthetic(source: dict[str, Any]) -> list[dict]:
    return [row for path in sorted((DATA / "synthetic").rglob("*.jsonl"))
            for row in synthetic_file(source, path)]
