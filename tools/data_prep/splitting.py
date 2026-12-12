"""Exact/conflict screening and conservative, persistent group-level splits.

Lexical near-similarity is a leakage heuristic, not semantic duplicate detection.
Related near candidates are kept together, not declared incorrect automatically.
"""

from __future__ import annotations

from collections import defaultdict
from difflib import SequenceMatcher
import hashlib
import re
import unicodedata
from typing import Any

from .common import stable_json


def compact(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split())


def canonical_content(text: str, code: bool = False) -> str:
    text = unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n")).strip()
    if code or "```" in text or re.search(r"(?m)^ {4}\S", text):
        # Python indentation and spaces inside literals can change semantics.
        return text
    return compact(text)


def signature(row: dict, final_answer: bool = True) -> str:
    messages = row["messages"] if final_answer else row["messages"][:-1]
    return stable_json([(m["role"], canonical_content(m["content"], row.get("objective") == "code_generation"))
                        for m in messages])


def grams(text: str, n: int = 4) -> set[tuple[str, ...]]:
    words = re.findall(r"\w+", text.casefold())
    return {tuple(words[i:i+n]) for i in range(len(words)-n+1)}


def screen_duplicates(rows: list[dict]) -> tuple[list[dict], set[str], list[dict]]:
    exact, prompts = defaultdict(list), defaultdict(list)
    for row in rows:
        exact[signature(row)].append(row["id"])
        prompts[signature(row, False)].append(row)
    exact_groups = [{"keep_candidate": sorted(ids)[0], "ids": sorted(ids)}
                    for ids in exact.values() if len(ids) > 1]
    conflicts = set()
    for group in prompts.values():
        if len({canonical_content(row["messages"][-1]["content"], row.get("objective") == "code_generation") for row in group}) > 1:
            conflicts.update(row["id"] for row in group)
    pairs = []
    texts = {row["id"]: " ".join(m["content"] for m in row["messages"]) for row in rows}
    shingles = {key: grams(text) for key, text in texts.items()}
    # Mask numbers in prompts for template-family leakage, not for exact deletion.
    templates = {row["id"]: re.sub(r"\d+(?:\.\d+)?", "#", compact(
        " ".join(m["content"] for m in row["messages"] if m["role"] == "user")).casefold()) for row in rows}
    for i, left in enumerate(rows):
        for right in rows[i+1:]:
            a, b = left["id"], right["id"]
            if left["group_id"] == right["group_id"]:
                continue
            union = shingles[a] | shingles[b]
            similarity = len(shingles[a] & shingles[b]) / len(union) if union else 0.0
            masked_same = len(templates[a]) >= 40 and templates[a] == templates[b]
            # Restrict fuzzy comparison with a quick length bound before ratio.
            p, q = templates[a], templates[b]
            ratio = 0.0
            if min(len(p), len(q)) >= 60 and min(len(p), len(q)) / max(len(p), len(q)) >= .9:
                ratio = SequenceMatcher(None, p, q, autojunk=False).ratio()
            if similarity >= .85 or masked_same or ratio >= .94:
                pairs.append({"left": a, "right": b, "shingle_jaccard": round(similarity, 6),
                              "number_masked_prompt_match": masked_same,
                              "prompt_character_similarity": round(ratio, 6)})
    for group in exact_groups:
        for other in group["ids"][1:]:
            pairs.append({"left": group["ids"][0], "right": other, "exact": True})
    return exact_groups, conflicts, pairs


class Groups:
    def __init__(self, names: list[str]) -> None:
        self.parent = {name: name for name in names}

    def find(self, name: str) -> str:
        root = name
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[name] != name:
            parent = self.parent[name]
            self.parent[name] = root
            name = parent
        return root

    def join(self, a: str, b: str) -> None:
        a, b = self.find(a), self.find(b)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def assign_splits(rows: list[dict], pairs: list[dict], previous: dict[str, str],
                  seed: str) -> tuple[dict[str, dict], dict[str, str], set[str]]:
    ids = {r["id"]: r for r in rows}
    groups = Groups([r["group_id"] for r in rows])
    for pair in pairs:
        if pair["left"] in ids and pair["right"] in ids:
            groups.join(ids[pair["left"]]["group_id"], ids[pair["right"]]["group_id"])
    components = defaultdict(list)
    for row in rows:
        components[groups.find(row["group_id"])].append(row)
    assignments = dict(previous)
    output, conflicts = {}, set()
    if any(value not in {"train", "validation", "test"} for value in previous.values()):
        raise ValueError("Invalid persisted split assignment")
    for component, members in components.items():
        constraints = {row["source_split"] for row in members if row.get("source_split")}
        constraints.update(previous[r["group_id"]] for r in members if r["group_id"] in previous)
        if len(constraints) > 1:
            conflicts.update(r["id"] for r in members)
            continue  # Never silently move already assigned/official held-out groups.
        if constraints:
            split = next(iter(constraints))
        else:
            bucket = int(hashlib.sha256((seed + ":" + component).encode()).hexdigest(), 16) % 10000
            split = "train" if bucket < 8000 else "validation" if bucket < 9000 else "test"
        for row in members:
            assignments[row["group_id"]] = split
            output[row["id"]] = {"split": split, "leakage_group": component}
    return output, assignments, conflicts


def leakage_report(rows: list[dict]) -> dict[str, Any]:
    groups, content, prompts = defaultdict(set), defaultdict(set), defaultdict(set)
    for row in rows:
        groups[row["leakage_group"]].add(row["split"])
        content[signature(row)].add(row["split"])
        prompts[signature(row, False)].add(row["split"])
    return {
        "groups_crossing_splits": sum(len(s) > 1 for s in groups.values()),
        "exact_conversations_crossing_splits": sum(len(s) > 1 for s in content.values()),
        "exact_prompt_contexts_crossing_splits": sum(len(s) > 1 for s in prompts.values()),
        "semantic_leakage_guaranteed_absent": False,
    }
