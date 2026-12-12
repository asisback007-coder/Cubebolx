"""Reproducible source transformations, with no upstream program execution."""

from copy import deepcopy
import unittest
import pytest

from tools.data_prep import adapters, build
from tools.data_prep.common import DATA, ROOT, digest_bytes, load_json


class AdapterTests(unittest.TestCase):
    def test_normalization_is_nfc_with_lf(self):
        self.assertEqual(adapters.normalize("  Cafe\u0301\r\nnext  "), "Café\nnext")

    def test_markup_removed_without_rewriting_source_wording(self):
        self.assertEqual(adapters.prose("Use :func:`copy.copy` and [this term](#term)."), "Use copy.copy and this term.")
        self.assertEqual(adapters.prose("Definition.\nSee also: another."), "Definition.")
        self.assertEqual(adapters.glossary_text("A definition. See also: another term."), "A definition.")

    def test_inline_code_and_body_crossreference_words_are_preserved(self):
        self.assertEqual(adapters.prose("Use ``seq[::2]`` for every second item."), "Use `seq[::2]` for every second item.")
        self.assertEqual(adapters.prose("The label See also: appears within this sentence."), "The label See also: appears within this sentence.")

    def test_code_indentation_and_numbered_items_survive_reflow(self):
        text = "Example::\n\n    def demo():\n        pass\n\n1) First\n   continued.\n2) Second."
        rendered = adapters.prose(text)
        self.assertIn("    def demo():\n        pass", rendered)
        self.assertIn("1) First continued.\n2) Second.", rendered)

    def test_span_checksum_and_line_numbers(self):
        text = "first\nsecond\nthird"
        span = adapters.span_locator(text, 6, 13)
        self.assertEqual((span["start_line"], span["end_line"]), (2, 2))
        self.assertEqual(span["span_sha256"], digest_bytes(b"second\n"))
        with self.assertRaises(ValueError):
            adapters.span_locator(text, 3, 2)

    def test_raw_entry_requires_unique_match(self):
        entry = {"source_id": "original-test-fixture", "upstream_path": "fixture.txt"}
        with self.assertRaises(ValueError):
            adapters.raw_entry([entry, entry], entry["source_id"], entry["upstream_path"])


@pytest.mark.local_pilot
class LocalPilotAdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inventory = load_json(DATA / "manifests/raw_inventory.json")["files"]
        cls.sources = {s["id"]: s for s in load_json(DATA / "manifests/source_registry.json")["sources"]}

    def test_document_spans_and_fidelity_reconstruct(self):
        rows = adapters.documents(self.sources, self.inventory)
        self.assertEqual(len(rows), 67)
        contents = {}
        for row in rows:
            with self.subTest(identifier=row["id"]):
                build.verify_record_provenance(row, contents)
                self.assertEqual(row["generation_scope"], "instruction_only_answer_extracted")
                self.assertIn("span_sha256", row["provenance"]["locator"])
                self.assertIn("ai_contribution_rights", row["license"])

    def test_tampered_answer_fails_source_fidelity_check(self):
        row = deepcopy(adapters.documents(self.sources, self.inventory)[0])
        row["messages"][-1]["content"] += " An invented extra fact."
        with self.assertRaisesRegex(ValueError, "differs"):
            build.verify_record_provenance(row, {})

    def test_tampered_span_metadata_is_rejected(self):
        row = deepcopy(adapters.documents(self.sources, self.inventory)[0])
        row["provenance"]["locator"]["start_line"] += 1
        with self.assertRaisesRegex(ValueError, "metadata mismatch"):
            build.verify_record_provenance(row, {})

    def test_mbpp_allowlist_exclusions_and_original_partitions(self):
        rows, decisions = adapters.mbpp(self.sources["mbpp_sanitized"], self.inventory)
        review = load_json(DATA / "curation/mbpp_review.json")
        self.assertEqual({r["provenance"]["locator"]["task_id"] for r in rows}, set(review["approved_task_ids"]))
        self.assertEqual(len(rows), 34)
        self.assertEqual(len(decisions), 393)
        self.assertEqual(sum(r["source_split"] == "train" for r in rows), 24)
        self.assertEqual(sum(r["source_split"] == "validation" for r in rows), 6)
        self.assertEqual(sum(r["source_split"] == "test" for r in rows), 4)
        contents = {}
        for row in rows:
            build.verify_record_provenance(row, contents)
            self.assertFalse(row["verification"]["source_tests_executed"])
        families = {r["id"]: r["group_id"] for r in rows}
        self.assertEqual(families["mbpp-730"], families["mbpp-778"])
        reasons = {r["source_record_id"]: r["reason"] for r in decisions}
        self.assertEqual(reasons[605], "incorrect_reference")
        self.assertEqual(reasons[734], "third_party_rights_unresolved")

    def test_synthetic_seeds_are_labeled_and_traceable(self):
        rows = adapters.synthetic(self.sources["cubebolx_original_synthetic_v1"])
        self.assertEqual(len(rows), 160)
        contents = {}
        for row in rows:
            self.assertTrue(row["ai_generated"])
            self.assertEqual(row["generation_scope"], "all_messages")
            self.assertFalse(row["verification"]["independent_factual_verification"])
            build.verify_record_provenance(row, contents)
        self.assertEqual(sum(r["verification"]["status"] == "factual_review_required" for r in rows), 32)


if __name__ == "__main__":
    unittest.main()
