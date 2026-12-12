"""Fail-closed schema, review, privacy and bounded-arithmetic tests."""

from copy import deepcopy
from fractions import Fraction
import unittest

from tools.data_prep.validation import SYNTHETIC_LICENSE, arithmetic, privacy_flags, validate_record


class ArithmeticTests(unittest.TestCase):
    def test_fractions_are_exact(self):
        self.assertEqual(arithmetic("3/4+2/3"), Fraction(17, 12))
        self.assertEqual(arithmetic("0.1+0.2"), Fraction(3, 10))

    def test_operator_precedence_and_negative_values(self):
        self.assertEqual(arithmetic("-7-(-3)"), -4)
        self.assertEqual(arithmetic("1/2*4*3**2"), 18)
        self.assertEqual(arithmetic("2**-3"), Fraction(1, 8))

    def test_calls_names_containers_and_comparisons_are_rejected(self):
        for expression in ("abs(-1)", "__import__('os')", "x+1", "[1,2]", "True", "1==1", "2//1", "2%1"):
            with self.subTest(expression=expression), self.assertRaises(ValueError):
                arithmetic(expression)

    def test_expression_budgets(self):
        for expression in ("9**9999", "2**0.5", "1+" * 80 + "1", "9" * 129, "1e309"):
            with self.subTest(expression=expression), self.assertRaises(ValueError):
                arithmetic(expression)

    def test_division_by_zero(self):
        with self.assertRaises(ZeroDivisionError):
            arithmetic("1/0")


class PrivacyTests(unittest.TestCase):
    def test_email_candidate_is_flagged_without_disclosing_match(self):
        self.assertEqual(privacy_flags("Contact reader@example.test"), ["email_candidate"])

    def test_phone_requires_actual_digits_not_just_separator_length(self):
        self.assertNotIn("phone_candidate", privacy_flags("50 - 18 - 12 = 20"))
        self.assertNotIn("phone_candidate", privacy_flags("1891 - 1876 = 15"))
        self.assertIn("phone_candidate", privacy_flags("Fictional: +1 202 555 0100"))

    def test_secret_formats_and_private_key_headers_are_flagged(self):
        self.assertIn("credential_candidate", privacy_flags("ghp_" + "x" * 36))
        self.assertIn("private_key_candidate", privacy_flags("-----BEGIN PRIVATE KEY-----"))
        self.assertIn("credential_assignment_candidate", privacy_flags("api_key = '" + "x" * 12 + "'"))

    def test_control_characters_and_bidi_controls(self):
        self.assertIn("control_character", privacy_flags("text\x00"))
        self.assertIn("bidi_control", privacy_flags("text\u202e"))
        self.assertEqual(privacy_flags("normal\ntext\twith tabs"), [])


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.taxonomy = {"objectives": ["conversation", "mathematical_reasoning"], "categories": ["mathematics", "everyday_conversations"]}
        self.sources = {"fixture": {"approved_for_reuse": True, "origin": "synthetic", "license_id": SYNTHETIC_LICENSE, "license_url": None}}
        self.row = {"schema_version": 1, "id": "fixture-001", "group_id": "fixture:one", "language": "en",
            "objective": "conversation", "categories": ["everyday_conversations"], "origin": "synthetic",
            "ai_generated": True, "generation_scope": "all_messages",
            "messages": [{"role": "user", "content": "Hello."}, {"role": "assistant", "content": "Hello!"}],
            "provenance": {"source_id": "fixture", "source_record_id": "fixture-001", "raw_path": "data/synthetic/fixture.jsonl",
                "raw_sha256": "a" * 64, "locator": {"line": 1}, "attribution": "Test fixture", "changes": "None", "transform_version": "test"},
            "license": {"id": SYNTHETIC_LICENSE, "url": None, "scope": "local_pilot_only", "ai_contribution_rights": SYNTHETIC_LICENSE},
            "verification": {"status": "self_reviewed_nonfactual", "independent_human_review": False, "independent_factual_verification": False}}

    def errors(self, row=None):
        return validate_record(self.row if row is None else row, self.taxonomy, self.sources)

    def test_valid_record(self):
        self.assertEqual(self.errors(), [])

    def test_system_turn_is_optional_and_only_first(self):
        self.row["messages"].insert(0, {"role": "system", "content": "Be concise."})
        self.assertEqual(self.errors(), [])
        self.row["messages"].append({"role": "system", "content": "End."})
        self.assertIn("invalid_role_sequence", self.errors())

    def test_incomplete_and_misordered_conversations(self):
        self.row["messages"].append({"role": "user", "content": "Unanswered"})
        self.assertIn("invalid_role_sequence", self.errors())
        self.row["messages"][0]["role"] = "assistant"
        self.assertIn("invalid_role_sequence", self.errors())

    def test_missing_fields_and_malformed_types_fail_closed(self):
        self.assertEqual(self.errors({}), ["missing_required_fields"])
        self.assertEqual(self.errors([]), ["missing_required_fields"])
        for key in ("id", "group_id", "objective", "categories", "origin", "messages", "provenance", "license", "verification"):
            row = deepcopy(self.row)
            row[key] = []
            with self.subTest(key=key):
                self.assertTrue(self.errors(row))

    def test_category_duplicates_and_unknowns(self):
        self.row["categories"] *= 2
        self.assertIn("repeated_categories", self.errors())
        self.row["categories"] = ["unknown"]
        self.assertIn("invalid_categories", self.errors())

    def test_language_profile_is_not_assumed(self):
        self.row["language"] = "und"
        self.assertIn("unsupported_language_profile", self.errors())

    def test_empty_unfinished_and_non_normalized_answers(self):
        for answer, error in ((" ", "invalid_message_content"), ("TODO", "placeholder_answer"), ("Cafe\u0301", "not_normalized"), ("bad\ufffd", "invalid_unicode_content")):
            self.row["messages"][-1]["content"] = answer
            with self.subTest(answer=answer):
                self.assertIn(error, self.errors())

    def test_unsafe_provenance_paths_and_hashes(self):
        self.row["provenance"]["raw_path"] = "../private"
        self.row["provenance"]["raw_sha256"] = "no"
        self.assertIn("unsafe_raw_path", self.errors())
        self.assertIn("invalid_raw_hash", self.errors())

    def test_unknown_or_unapproved_source_is_held(self):
        self.sources["fixture"]["approved_for_reuse"] = False
        self.assertIn("source_not_approved", self.errors())
        self.row["provenance"]["source_id"] = "missing"
        self.assertIn("source_not_approved", self.errors())

    def test_license_id_and_scope_cannot_be_replaced(self):
        self.row["license"]["id"] = "invented-public-license"
        self.row["license"]["scope"] = "unrestricted"
        self.assertIn("license_mismatch", self.errors())
        self.assertIn("license_scope_mismatch", self.errors())

    def test_ai_labels_and_contribution_rights_are_required(self):
        self.row["ai_generated"] = False
        del self.row["license"]["ai_contribution_rights"]
        self.assertIn("synthetic_not_labeled", self.errors())
        self.row["ai_generated"] = True
        self.assertIn("missing_ai_rights_scope", self.errors())

    def test_factual_drafts_are_not_automatically_approved(self):
        self.row["verification"]["status"] = "factual_review_required"
        self.assertEqual(self.errors(), ["factual_review_required"])

    def test_independent_verification_cannot_be_invented(self):
        self.row["verification"]["independent_factual_verification"] = True
        self.assertIn("unsupported_verification_claim", self.errors())

    def test_synthetic_source_fidelity_claim_is_rejected(self):
        self.row["verification"]["status"] = "source_fidelity_checked"
        self.assertIn("synthetic_verification_mismatch", self.errors())

    def test_arithmetic_checks_need_correct_expression_and_answer(self):
        self.row["verification"].update({"status": "arithmetic_checked", "checks": [{"expression": "2+2", "expected": "4", "answer_contains": "4", "message_index": 1}]})
        self.row["messages"][-1]["content"] = "4"
        self.assertEqual(self.errors(), [])
        self.row["verification"]["checks"][0]["expected"] = "5"
        self.assertIn("arithmetic_mismatch", self.errors())
        self.row["verification"]["checks"][0]["answer_contains"] = "5"
        self.assertIn("checked_answer_not_in_response", self.errors())

    def test_arithmetic_checks_cannot_target_a_user_message(self):
        self.row["verification"].update({"status": "arithmetic_checked", "checks": [{"expression": "2+2", "expected": "4", "answer_contains": "4", "message_index": 0}]})
        self.assertIn("invalid_arithmetic_evidence", self.errors())

    def test_missing_arithmetic_evidence(self):
        self.row["verification"]["status"] = "arithmetic_checked"
        self.assertIn("missing_arithmetic_evidence", self.errors())

    def test_privacy_flags_hold_otherwise_valid_records(self):
        self.row["messages"][-1]["content"] = "reader@example.test"
        self.assertIn("email_candidate", self.errors())


if __name__ == "__main__":
    unittest.main()
