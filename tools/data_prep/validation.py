"""Conservative schema, rights, privacy heuristics and bounded arithmetic checks.

Passing is NOT independent factual verification, legal advice or a privacy proof.
No eval/exec, language model, downloaded code, or network call is used.
"""

from __future__ import annotations

import ast
from fractions import Fraction
from pathlib import PurePosixPath
import re
import unicodedata
from typing import Any

SYNTHETIC_LICENSE = "LicenseRef-Original-Synthetic-Local-Pilot"
ACCEPTED_STATUSES = {
    "source_fidelity_checked", "syntax_checked_not_executed", "arithmetic_checked",
    "prompt_grounded", "self_reviewed_nonfactual", "language_edit_self_reviewed",
}
PRIVACY_PATTERNS = {
    "email_candidate": re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b"),
    "private_key_candidate": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    "credential_candidate": re.compile(r"\b(?:ghp_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|AKIA[A-Z0-9]{16}|sk-[A-Za-z0-9]{24,})\b"),
    "credential_assignment_candidate": re.compile(r"(?i)\b(?:api[_ -]?key|password|access[_ -]?token)\s*[:=]\s*['\"]?[^\s'\"]{8,}"),
}
PHONE_PATTERN = re.compile(r"(?<![\w.])\+?\d[\d ()-]{8,}\d(?![\w.])")


def arithmetic(expression: str) -> Fraction:
    """Interpret a tiny bounded numeric AST, never arbitrary Python."""
    if not isinstance(expression, str) or len(expression) > 128:
        raise ValueError("Invalid or oversized expression")
    root = ast.parse(expression, mode="eval")
    if len(list(ast.walk(root))) > 64:
        raise ValueError("Expression too complex")

    def visit(node: ast.AST) -> Fraction:
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            value = Fraction(str(node.value))
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = visit(node.operand) * (-1 if isinstance(node.op, ast.USub) else 1)
        elif isinstance(node, ast.BinOp):
            left, right = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Add):
                value = left + right
            elif isinstance(node.op, ast.Sub):
                value = left - right
            elif isinstance(node.op, ast.Mult):
                value = left * right
            elif isinstance(node.op, ast.Div):
                value = left / right
            elif isinstance(node.op, ast.Pow) and right.denominator == 1 and abs(right) <= 20:
                value = left ** int(right)
            else:
                raise ValueError("Unsupported arithmetic operation")
        else:
            raise ValueError("Only numeric constants and bounded arithmetic are allowed")
        if max(abs(value.numerator).bit_length(), value.denominator.bit_length()) > 4096:
            raise ValueError("Arithmetic result exceeds budget")
        return value

    return visit(root)


def privacy_flags(text: str) -> list[str]:
    """Return flag names, never the matched personal/credential-looking strings.

    Phone detection requires 10-15 actual digits, not ten arbitrary characters:
    short arithmetic such as '50 - 18 - 12' must not become a phone number.
    Short/local phone numbers and many other forms of PII can still be missed.
    """
    flags = [name for name, pattern in PRIVACY_PATTERNS.items() if pattern.search(text)]
    if any(10 <= sum(c.isdigit() for c in m[0]) <= 15 for m in PHONE_PATTERN.finditer(text)):
        flags.append("phone_candidate")
    if any(unicodedata.category(c) == "Cc" and c not in "\n\t" for c in text):
        flags.append("control_character")
    if any(c in text for c in "\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069"):
        flags.append("bidi_control")
    return flags


def validate_record(row: Any, taxonomy: dict, sources: dict) -> list[str]:
    errors: list[str] = []
    required = {"schema_version", "id", "group_id", "language", "objective", "categories",
                "origin", "ai_generated", "generation_scope", "messages", "provenance", "license", "verification"}
    if not isinstance(row, dict) or not required.issubset(row):
        return ["missing_required_fields"]
    if row["schema_version"] != 1 or type(row["schema_version"]) is not int:
        errors.append("schema_version")
    if not isinstance(row["id"], str) or not re.fullmatch(r"[a-z0-9][a-z0-9-]{1,100}", row["id"]):
        errors.append("invalid_id")
    if not isinstance(row["group_id"], str) or not re.fullmatch(r"[a-zA-Z0-9:_./-]{1,180}", row["group_id"]):
        errors.append("invalid_group")
    if row["language"] != "en":
        errors.append("unsupported_language_profile")
    if not isinstance(row["objective"], str) or row["objective"] not in taxonomy["objectives"]:
        errors.append("unknown_objective")
    categories = row["categories"]
    if (not isinstance(categories, list) or not categories or
            any(not isinstance(c, str) or c not in taxonomy["categories"] for c in categories)):
        errors.append("invalid_categories")
    elif len(set(categories)) != len(categories):
        errors.append("repeated_categories")
    if row["origin"] not in ("synthetic", "external_adapted"):
        errors.append("invalid_origin")
    if type(row["ai_generated"]) is not bool:
        errors.append("missing_ai_flag")
    if row["origin"] == "synthetic" and (row["ai_generated"] is not True or row["generation_scope"] != "all_messages"):
        errors.append("synthetic_not_labeled")
    if row["generation_scope"] not in ("all_messages", "instruction_only_answer_extracted", "none"):
        errors.append("invalid_generation_scope")
    if row["ai_generated"] != (row["generation_scope"] != "none"):
        errors.append("generation_scope_mismatch")
    messages = row["messages"]
    if not isinstance(messages, list) or not 2 <= len(messages) <= 24:
        return sorted(set(errors + ["invalid_message_count"]))
    roles, text_parts, answers = [], [], []
    for message in messages:
        if not isinstance(message, dict) or set(message) != {"role", "content"}:
            errors.append("invalid_message_fields")
            continue
        role, text = message["role"], message["content"]
        roles.append(role)
        if not isinstance(text, str) or not text.strip() or len(text) > 60000:
            errors.append("invalid_message_content")
            continue
        if text != unicodedata.normalize("NFC", text) or "\r" in text or text != text.strip():
            errors.append("not_normalized")
        if "\ufffd" in text or any(unicodedata.category(c) == "Cs" for c in text):
            errors.append("invalid_unicode_content")
        if role == "assistant" and re.fullmatch(r"(?i)\s*(?:TODO|TBD|insert answer here|\.\.\.)[.!]?\s*", text):
            errors.append("placeholder_answer")
        text_parts.append(text)
        if role == "assistant":
            answers.append(text)
    conversational = roles[1:] if roles and roles[0] == "system" else roles
    expected = ["user" if i % 2 == 0 else "assistant" for i in range(len(conversational))]
    if conversational != expected or len(conversational) % 2 or not conversational:
        errors.append("invalid_role_sequence")
    errors.extend(privacy_flags("\n".join(text_parts)))
    provenance, license_info = row["provenance"], row["license"]
    if not isinstance(provenance, dict) or not isinstance(license_info, dict):
        return sorted(set(errors + ["missing_provenance_or_license"]))
    source_id = provenance.get("source_id")
    source = sources.get(source_id) if isinstance(source_id, str) else None
    if not source or source.get("approved_for_reuse") is not True:
        errors.append("source_not_approved")
    else:
        if license_info.get("id") != source["license_id"] or license_info.get("url") != source["license_url"]:
            errors.append("license_mismatch")
        expected_origin = "synthetic" if source["origin"] == "synthetic" else "external_adapted"
        if row["origin"] != expected_origin:
            errors.append("source_origin_mismatch")
    expected_scope = "local_pilot_only" if row["origin"] == "synthetic" else "conditional_reuse_with_attribution_and_notices"
    if license_info.get("scope") != expected_scope:
        errors.append("license_scope_mismatch")
    if row["ai_generated"] is True and license_info.get("ai_contribution_rights") != SYNTHETIC_LICENSE:
        errors.append("missing_ai_rights_scope")
    for key in ("raw_path", "raw_sha256", "source_record_id", "locator", "attribution", "changes", "transform_version"):
        if not provenance.get(key):
            errors.append("missing_provenance_" + key)
    path = provenance.get("raw_path")
    if not isinstance(path, str) or not path or PurePosixPath(path).is_absolute() or ".." in PurePosixPath(path).parts or "\\" in path:
        errors.append("unsafe_raw_path")
    if not re.fullmatch(r"[0-9a-f]{64}", str(provenance.get("raw_sha256", ""))):
        errors.append("invalid_raw_hash")
    if not isinstance(provenance.get("locator"), dict):
        errors.append("invalid_locator")
    if row.get("source_split") not in (None, "train", "validation", "test"):
        errors.append("invalid_source_split")
    verification = row["verification"]
    if not isinstance(verification, dict):
        return sorted(set(errors + ["invalid_verification"]))
    status = verification.get("status")
    if not isinstance(status, str) or status not in ACCEPTED_STATUSES:
        errors.append("factual_review_required" if status == "factual_review_required" else "unsupported_verification_status")
    for key in ("independent_human_review", "independent_factual_verification"):
        if verification.get(key) is not False:
            errors.append("unsupported_verification_claim")
    if row["origin"] == "external_adapted" and status not in ("source_fidelity_checked", "syntax_checked_not_executed"):
        errors.append("external_verification_mismatch")
    if row["origin"] == "synthetic" and status in ("source_fidelity_checked", "syntax_checked_not_executed"):
        errors.append("synthetic_verification_mismatch")
    if status == "syntax_checked_not_executed" and verification.get("source_tests_executed") is not False:
        errors.append("unsupported_source_execution_claim")
    if status == "arithmetic_checked":
        checks = verification.get("checks")
        if not isinstance(checks, list) or not 1 <= len(checks) <= 32:
            errors.append("missing_arithmetic_evidence")
        else:
            for check in checks:
                try:
                    if not isinstance(check, dict) or not isinstance(check.get("expected"), str) or len(check["expected"]) > 128:
                        raise ValueError("Invalid expected value")
                    if arithmetic(check["expression"]) != Fraction(check["expected"]):
                        errors.append("arithmetic_mismatch")
                    target = "\n".join(answers)
                    if "message_index" in check:
                        index = check["message_index"]
                        if type(index) is not int or not 0 <= index < len(messages) or messages[index]["role"] != "assistant":
                            raise ValueError("Invalid arithmetic message target")
                        target = messages[index]["content"]
                    fragment = check["answer_contains"]
                    if not isinstance(fragment, str) or not fragment or fragment not in target:
                        errors.append("checked_answer_not_in_response")
                except (KeyError, TypeError, ValueError, SyntaxError, ZeroDivisionError, OverflowError):
                    errors.append("invalid_arithmetic_evidence")
    return sorted(set(errors))
