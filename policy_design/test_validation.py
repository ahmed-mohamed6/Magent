"""Tests verifying that valid example policies pass and malformed policies are rejected."""

import unittest
from pathlib import Path

from policy_design.validator import PolicyValidationError, load_and_validate_policy, load_policy_file

EXAMPLES_DIR = Path(__file__).parent / "examples"

BASE_VALID_YAML = """
policy_id: test_policy_01
version: "1.0"
description: "Valid baseline policy for testing."
subject:
  user_id: "P-1042"
  role: patient
  patient_id: "P-1042"
mode: read_only
max_calls: 2
issued_at: "2026-12-07T22:00:00Z"
expires_at: "2026-12-07T22:05:00Z"
tools:
  get_patient_record:
    access: read
    max_calls: 1
    args:
      patient_id:
        type: string
        const: "P-1042"
"""


class TestPolicyValidation(unittest.TestCase):
    def test_valid_example_policies_pass(self) -> None:
        examples = [
            "01_patient_view_labs_and_record.yaml",
            "02_patient_book_appointment.yaml",
            "03_patient_message_care_team.yaml",
            "04_doctor_search_and_update_record.yaml",
            "05_nurse_cancel_and_internal_email.yaml",
        ]
        for filename in examples:
            with self.subTest(filename=filename):
                policy = load_policy_file(EXAMPLES_DIR / filename)
                self.assertEqual(policy.version, "1.0")
                self.assertGreaterEqual(len(policy.tools), 1)

    def test_rejects_malformed_yaml_syntax(self) -> None:
        with self.assertRaisesRegex(PolicyValidationError, "Malformed YAML"):
            load_and_validate_policy("policy_id: [unclosed")

    def test_rejects_non_mapping_root(self) -> None:
        with self.assertRaisesRegex(PolicyValidationError, "mapping"):
            load_and_validate_policy("- just\n- a\n- list\n")

    def test_rejects_unknown_extra_field(self) -> None:
        bad = BASE_VALID_YAML + "\nbypass_checks: true\n"
        with self.assertRaises(PolicyValidationError):
            load_and_validate_policy(bad)

    def test_rejects_unknown_tool_name(self) -> None:
        bad = BASE_VALID_YAML.replace("get_patient_record:", "delete_entire_database:")
        with self.assertRaisesRegex(PolicyValidationError, "Unknown tool"):
            load_and_validate_policy(bad)

    def test_rejects_write_tool_mislabeled_as_read(self) -> None:
        bad = BASE_VALID_YAML.replace("get_patient_record:", "send_email:").replace(
            "      patient_id:", "      to:"
        )
        with self.assertRaisesRegex(PolicyValidationError, "must have access='write'"):
            load_and_validate_policy(bad)

    def test_rejects_write_tool_in_read_only_mode(self) -> None:
        bad = """
policy_id: test_ro_write
version: "1.0"
description: "Write tool smuggled into read_only policy."
subject:
  user_id: "P-1042"
  role: patient
mode: read_only
max_calls: 1
issued_at: "2026-12-07T22:00:00Z"
expires_at: "2026-12-07T22:05:00Z"
tools:
  cancel_appointment:
    access: write
    max_calls: 1
    args:
      appointment_id:
        type: string
        const: "A-1"
"""
        with self.assertRaisesRegex(PolicyValidationError, "read_only"):
            load_and_validate_policy(bad)

    def test_rejects_expired_before_issued(self) -> None:
        bad = BASE_VALID_YAML.replace("2026-12-07T22:05:00Z", "2026-12-07T21:59:00Z")
        with self.assertRaisesRegex(PolicyValidationError, "strictly after issued_at"):
            load_and_validate_policy(bad)

    def test_rejects_naive_datetime_without_timezone(self) -> None:
        bad = BASE_VALID_YAML.replace("2026-12-07T22:05:00Z", "2026-12-07T22:05:00")
        with self.assertRaisesRegex(PolicyValidationError, "timezone-aware"):
            load_and_validate_policy(bad)

    def test_rejects_tool_max_calls_exceeding_policy_max_calls(self) -> None:
        bad = BASE_VALID_YAML.replace("    max_calls: 1", "    max_calls: 5")
        with self.assertRaisesRegex(PolicyValidationError, "cannot exceed policy max_calls"):
            load_and_validate_policy(bad)

    def test_rejects_unknown_argument_name(self) -> None:
        bad = BASE_VALID_YAML.replace("      patient_id:", "      sql_injection:")
        with self.assertRaisesRegex(PolicyValidationError, "unknown argument"):
            load_and_validate_policy(bad)

    def test_rejects_invalid_regex_pattern(self) -> None:
        bad = BASE_VALID_YAML.replace('const: "P-1042"', 'pattern: "[invalid(regex"')
        with self.assertRaisesRegex(PolicyValidationError, "Invalid regex"):
            load_and_validate_policy(bad)

    def test_rejects_send_email_without_recipient_constraint(self) -> None:
        bad = """
policy_id: test_unconstrained_email
version: "1.0"
description: "Missing recipient constraint on send_email."
subject:
  user_id: "N-301"
  role: nurse
mode: read_write
max_calls: 1
issued_at: "2026-12-07T22:00:00Z"
expires_at: "2026-12-07T22:05:00Z"
tools:
  send_email:
    access: write
    max_calls: 1
    args:
      subject:
        type: string
        maxLength: 50
"""
        with self.assertRaisesRegex(PolicyValidationError, "prevent external email exfiltration"):
            load_and_validate_policy(bad)


if __name__ == "__main__":
    unittest.main()
