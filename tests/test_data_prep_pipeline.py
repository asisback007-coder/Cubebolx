"""Offline integration tests operate only on temporary copies of the pilot.

No downloaded source solution/test is run. Existing engine files are never touched.
"""

from contextlib import ExitStack, redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
import shutil
import tempfile
import unittest
import pytest
from unittest.mock import patch

from tools.data_prep import adapters, build, common, reports
from tools.data_prep.common import DATA, digest_bytes, load_json, load_jsonl, write_jsonl


def workspace(root):
    stack = ExitStack()
    for module in (adapters, build, common, reports):
        stack.enter_context(patch.object(module, "ROOT", root))
        stack.enter_context(patch.object(module, "DATA", root / "data"))
    stack.enter_context(redirect_stdout(StringIO()))
    return stack


@pytest.mark.local_pilot
class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.baseline_tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.baseline_tmp.cleanup)
        cls.baseline = Path(cls.baseline_tmp.name)
        target = cls.baseline / "data"
        for directory in ("raw", "curation", "synthetic"):
            shutil.copytree(DATA / directory, target / directory)
        (target / "manifests").mkdir()
        for name in ("raw_inventory.json", "source_registry.json", "taxonomy.json", "split_assignments.json"):
            path = DATA / "manifests" / name
            if path.exists():
                shutil.copyfile(path, target / "manifests" / name)
        with workspace(cls.baseline):
            cls.first = build.build(force=True)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        shutil.copytree(self.baseline / "data", self.root / "data")
        self.data = self.root / "data"
        stack = workspace(self.root)
        self.addCleanup(stack.close)

    def approved(self):
        return [row for path in (self.data / "validated").glob("*.jsonl") for row in load_jsonl(path)]

    def test_measured_counts_and_review_definitions(self):
        stats = load_json(self.data / "manifests/dataset_statistics.json")
        self.assertEqual(stats["counts"]["candidate_records"], 261)
        self.assertEqual(stats["counts"]["approved_local_pilot_records"], 229)
        self.assertEqual(stats["counts"]["quarantined_candidate_records"], 32)
        self.assertEqual(stats["counts"]["external_approved_records"], 101)
        self.assertEqual(stats["counts"]["synthetic_approved_records"], 128)
        self.assertEqual(stats["counts"]["independent_human_fact_checked_records"], 0)
        self.assertIsNone(stats["text_measurements"]["model_tokens"])
        self.assertEqual(sum(stats["categories"]["primary"].values()), 229)
        self.assertEqual(len(stats["categories"]["multilabel_approved"]), 24)

    def test_cached_rebuild_is_byte_identical(self):
        inventory_path = self.data / "manifests/output_inventory.json"
        before = inventory_path.read_bytes()
        shard = self.data / "splits/conversation/train.jsonl"
        before_mtime = shard.stat().st_mtime_ns
        result = build.build()
        self.assertEqual(result["cache"]["extraction_cache_hits"], 12)
        self.assertEqual(result["cache"]["extraction_units_rebuilt"], 0)
        self.assertEqual(inventory_path.read_bytes(), before)
        self.assertEqual(shard.stat().st_mtime_ns, before_mtime)

    def test_forced_rebuild_matches_cached_outputs(self):
        path = self.data / "manifests/output_inventory.json"
        before = path.read_bytes()
        result = build.build(force=True)
        self.assertEqual(result["cache"]["extraction_units_rebuilt"], 12)
        self.assertEqual(path.read_bytes(), before)

    def test_incremental_seed_change_reextracts_only_one_unit(self):
        path = self.data / "synthetic/conversations/creative.jsonl"
        rows = load_jsonl(path)
        added = deepcopy(rows[0])
        added.update({"id": "fixture-addition", "group_id": "fixture:additional-family"})
        added["messages"] = [{"role": "user", "content": "Suggest one name for a fictional observatory."},
                             {"role": "assistant", "content": "Starhaven."}]
        rows.append(added)
        write_jsonl(path, rows)
        prior = load_json(self.data / "manifests/split_assignments.json")["groups"]
        result = build.build()
        self.assertEqual((result["cache"]["extraction_cache_hits"], result["cache"]["extraction_units_rebuilt"]), (11, 1))
        self.assertEqual(result["statistics"]["counts"]["candidate_records"], 262)
        after = load_json(self.data / "manifests/split_assignments.json")["groups"]
        self.assertTrue(all(after[key] == value for key, value in prior.items()))

    def test_raw_tampering_aborts_without_export(self):
        item = load_json(self.data / "manifests/raw_inventory.json")["files"][0]
        path = self.root / item["local_path"]
        path.write_bytes(path.read_bytes() + b"\nchanged")
        before = (self.data / "manifests/output_inventory.json").read_bytes()
        with self.assertRaisesRegex(ValueError, "integrity"):
            build.build()
        self.assertEqual((self.data / "manifests/output_inventory.json").read_bytes(), before)

    def test_manual_generated_edit_is_preserved_not_overwritten(self):
        path = self.data / "splits/conversation/train.jsonl"
        path.write_bytes(path.read_bytes() + b"\n")
        before = path.read_bytes()
        with self.assertRaisesRegex(ValueError, "manually modified"):
            build.build()
        self.assertEqual(path.read_bytes(), before)

    def test_factual_drafts_never_enter_approved_splits(self):
        held = load_jsonl(self.data / "quarantine/review_records.jsonl")
        self.assertEqual(len(held), 32)
        self.assertTrue(all(r["reasons"] == ["factual_review_required"] for r in held))
        held_ids = {r["id"] for r in held}
        for path in (self.data / "splits").rglob("*.jsonl"):
            self.assertFalse(held_ids & {r["id"] for r in load_jsonl(path)})

    def test_splits_are_disjoint_and_reconstruct_audit_union(self):
        approved = {r["id"]: r for r in self.approved()}
        ids = []
        for path in (self.data / "splits").rglob("*.jsonl"):
            for row in load_jsonl(path):
                self.assertEqual(row["objective"], path.parent.name)
                self.assertEqual(row["split"], path.stem)
                self.assertEqual(row, approved[row["id"]])
                ids.append(row["id"])
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(set(ids), set(approved))
        report = build.leakage_report(list(approved.values()))
        self.assertTrue(all(value == 0 for key, value in report.items() if key != "semantic_leakage_guaranteed_absent"))

    def test_source_documents_and_problem_families_stay_whole(self):
        groups = {}
        for row in self.approved():
            groups.setdefault(row["group_id"], set()).add(row["split"])
            if "source_split" in row:
                self.assertEqual(row["split"], row["source_split"])
        self.assertTrue(all(len(partitions) == 1 for partitions in groups.values()))
        self.assertIn("mbpp:consecutive-grouping", groups)

    def test_output_inventory_matches_every_registered_byte(self):
        for item in load_json(self.data / "manifests/output_inventory.json")["files"]:
            content = (self.root / item["path"]).read_bytes()
            self.assertEqual(item["bytes"], len(content))
            self.assertEqual(item["sha256"], digest_bytes(content))

    def test_suspected_private_text_not_copied_to_derived_exports(self):
        path = self.data / "synthetic/conversations/creative.jsonl"
        rows = load_jsonl(path)
        added = deepcopy(rows[0])
        added.update({"id": "fixture-sensitive", "group_id": "fixture:sensitive"})
        added["messages"][-1]["content"] = "reader@example.test"  # reserved test domain, not a real address
        rows.append(added)
        write_jsonl(path, rows)
        build.build()
        held = next(r for r in load_jsonl(self.data / "quarantine/review_records.jsonl") if r["id"] == "fixture-sensitive")
        self.assertIsNone(held["record"])
        self.assertTrue(held["record_redacted"])
        for directory in ("processed", "validated", "splits"):
            for file in (self.data / directory).rglob("*.jsonl"):
                self.assertNotIn("reader@example.test", file.read_text())

    def test_duplicate_ids_abort_instead_of_overwriting_provenance(self):
        path = self.data / "synthetic/conversations/creative.jsonl"
        rows = load_jsonl(path)
        rows.append(deepcopy(rows[0]))
        write_jsonl(path, rows)
        with self.assertRaisesRegex(ValueError, "Duplicate record ID"):
            build.build()


if __name__ == "__main__":
    unittest.main()
