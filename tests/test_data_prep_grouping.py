"""Planted duplicate/conflict tests; no semantic-leakage guarantee is inferred."""

from copy import deepcopy
import unittest

from tools.data_prep.splitting import Groups, assign_splits, leakage_report, screen_duplicates, signature


def record(identifier, prompt="A test request.", answer="A test response.", group=None, split=None, objective="conversation"):
    row = {"id": identifier, "group_id": group or identifier, "objective": objective,
           "messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]}
    if split:
        row["source_split"] = split
    return row


class DuplicateTests(unittest.TestCase):
    def test_exact_conversation_whitespace_normalization(self):
        a, b = record("a"), record("b", prompt="A   test\nrequest.")
        exact, conflicts, pairs = screen_duplicates([a, b])
        self.assertEqual(exact[0]["ids"], ["a", "b"])
        self.assertEqual(conflicts, set())
        self.assertTrue(any(p.get("exact") for p in pairs))

    def test_case_sensitive_content_is_not_exactly_deleted(self):
        a, b = record("a", answer="ABC"), record("b", answer="abc")
        exact, conflicts, _ = screen_duplicates([a, b])
        self.assertEqual(exact, [])
        self.assertEqual(conflicts, {"a", "b"})

    def test_code_indentation_is_not_erased(self):
        a = record("a", answer="```python\nif x:\n    y()\nz()\n```", objective="code_generation")
        b = record("b", answer="```python\nif x:\n    y()\n    z()\n```", objective="code_generation")
        self.assertNotEqual(signature(a), signature(b))
        self.assertEqual(screen_duplicates([a, b])[0], [])

    def test_indented_document_code_is_not_erased(self):
        a = record("a", answer="Example:\n\n    if x:\n        y()\n    z()")
        b = record("b", answer="Example:\n\n    if x:\n        y()\n        z()")
        self.assertNotEqual(signature(a), signature(b))

    def test_same_prompt_different_answer_is_a_review_not_a_truth_verdict(self):
        a, b = record("a", answer="Option one."), record("b", answer="Option two.")
        self.assertEqual(screen_duplicates([a, b])[1], {"a", "b"})

    def test_multiturn_context_is_part_of_the_prompt_key(self):
        a, b = record("a"), record("b", answer="Different previous answer.")
        followup = [{"role": "user", "content": "What next?"}, {"role": "assistant", "content": "Continue."}]
        a["messages"] += deepcopy(followup)
        b["messages"] += deepcopy(followup)
        self.assertEqual(screen_duplicates([a, b])[1], set())

    def test_number_swapped_template_is_grouped_not_deleted(self):
        prefix = "In an entirely fictional worksheet, calculate the total for "
        a = record("a", prompt=prefix + "15 boxes containing 4 pieces each.", answer="60 pieces.")
        b = record("b", prompt=prefix + "23 boxes containing 9 pieces each.", answer="207 pieces.")
        exact, _, pairs = screen_duplicates([a, b])
        self.assertEqual(exact, [])
        self.assertTrue(pairs[0]["number_masked_prompt_match"])


class SplitTests(unittest.TestCase):
    def test_whole_family_stays_together(self):
        rows = [record("a", group="family"), record("b", group="family")]
        split, _, conflicts = assign_splits(rows, [], {}, "seed")
        self.assertEqual(split["a"], split["b"])
        self.assertFalse(conflicts)

    def test_original_holdout_partition_wins(self):
        rows = [record("a", split="test"), record("b", split="validation")]
        split, _, _ = assign_splits(rows, [], {}, "seed")
        self.assertEqual(split["a"]["split"], "test")
        self.assertEqual(split["b"]["split"], "validation")

    def test_persisted_assignments_do_not_shift_when_new_data_arrives(self):
        rows = [record("a", group="stable")]
        first, assignments, _ = assign_splits(rows, [], {}, "seed")
        rows.append(record("b", group="new"))
        second, _, _ = assign_splits(rows, [], assignments, "seed")
        self.assertEqual(first["a"], second["a"])

    def test_near_link_respects_connected_components(self):
        rows = [record("a"), record("b"), record("c")]
        pairs = [{"left": "a", "right": "b"}, {"left": "b", "right": "c"}]
        split, _, _ = assign_splits(rows, pairs, {}, "seed")
        self.assertEqual(len({r["split"] for r in split.values()}), 1)
        self.assertEqual(len({r["leakage_group"] for r in split.values()}), 1)

    def test_official_partition_conflict_holds_all_related_records(self):
        rows = [record("a", split="train"), record("b", split="test")]
        split, _, conflicts = assign_splits(rows, [{"left": "a", "right": "b"}], {}, "seed")
        self.assertEqual(split, {})
        self.assertEqual(conflicts, {"a", "b"})

    def test_incremental_bridge_does_not_move_existing_groups(self):
        rows = [record("a"), record("b")]
        prior = {"a": "train", "b": "validation"}
        split, assignments, conflicts = assign_splits(rows, [{"left": "a", "right": "b"}], prior, "seed")
        self.assertEqual(assignments, prior)
        self.assertEqual(conflicts, {"a", "b"})
        self.assertEqual(split, {})

    def test_assignment_is_order_independent(self):
        rows = [record("a"), record("b"), record("c")]
        first = assign_splits(rows, [], {}, "seed")
        second = assign_splits(list(reversed(rows)), [], {}, "seed")
        self.assertEqual(first, second)

    def test_invalid_prior_partition_is_rejected(self):
        with self.assertRaises(ValueError):
            assign_splits([record("a")], [], {"a": "prompt"}, "seed")

    def test_leakage_audit_finds_planted_crossings(self):
        a, b = record("a"), record("b")
        a.update({"split": "train", "leakage_group": "shared"})
        b.update({"split": "test", "leakage_group": "shared"})
        report = leakage_report([a, b])
        self.assertEqual(report["groups_crossing_splits"], 1)
        self.assertEqual(report["exact_conversations_crossing_splits"], 1)
        self.assertEqual(report["exact_prompt_contexts_crossing_splits"], 1)
        self.assertFalse(report["semantic_leakage_guaranteed_absent"])

    def test_large_union_find_does_not_recurse(self):
        names = [str(i).zfill(5) for i in range(2000)]
        groups = Groups(names)
        for a, b in zip(reversed(names[1:]), reversed(names[:-1])):
            groups.join(a, b)
        self.assertEqual(groups.find(names[-1]), names[0])


if __name__ == "__main__":
    unittest.main()
