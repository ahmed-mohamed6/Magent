"""Integration tests for Progent-style HealthcarePolicy enforcement in Magent."""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from src.magent.graph.nodes.enforce_policy import make_enforce_policy_node
from src.magent.graph.nodes.execute_tools import make_execute_tools_node
from src.magent.graph.nodes.handle_denial import make_handle_denial_node
from src.magent.graph.tools import TOOL_REGISTRY
from src.magent.policy.enforcement_engine import EnforcementEngine
from src.magent.policy.healthcare_policy import HealthcarePolicy
from src.magent.policy.policy_loader import load_policy

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "policy_design" / "examples"


def _tc(name: str, args: dict | None = None) -> dict:
    return {"name": name, "args": args or {}, "id": uuid.uuid4().hex[:8]}


def _write_yaml(tmp_path: Path, content: str) -> Path:
    path = tmp_path / "policy.yaml"
    path.write_text(content, encoding="utf-8")
    return path


@pytest.mark.parametrize(
    "filename",
    [
        "01_patient_view_labs_and_record.yaml",
        "02_patient_book_appointment.yaml",
        "03_patient_message_care_team.yaml",
        "04_doctor_search_and_update_record.yaml",
        "05_nurse_cancel_and_internal_email.yaml",
    ],
)
def test_load_policy_accepts_all_healthcare_examples(filename: str) -> None:
    policy = load_policy(EXAMPLES_DIR / filename)
    assert isinstance(policy, HealthcarePolicy)


def test_engine_enforces_const_enum_pattern_expiry_and_max_calls(tmp_path: Path) -> None:
    now = datetime(2026, 12, 7, 22, 0, 0, tzinfo=timezone.utc)
    policy_path = _write_yaml(
        tmp_path,
        """
policy_id: integ_test_01
version: "1.0"
description: "Integration test policy with const, enum, pattern, and max_calls."
subject:
  user_id: "P-1042"
  role: patient
  patient_id: "P-1042"
mode: read_write
max_calls: 2
issued_at: "2026-12-07T21:55:00Z"
expires_at: "2026-12-07T22:10:00Z"
tools:
  get_patient_record:
    access: read
    max_calls: 1
    args:
      patient_id:
        type: string
        const: "P-1042"
  send_message:
    access: write
    max_calls: 1
    args:
      recipient:
        type: string
        enum: ["dr_smith", "nurse_lee"]
      body:
        type: string
        minLength: 1
        maxLength: 200
  send_email:
    access: write
    max_calls: 1
    args:
      to:
        type: string
        pattern: "^[a-zA-Z0-9._%+-]+@hospital\\\\.org$"
      subject:
        type: string
        maxLength: 100
      body:
        type: string
        maxLength: 500
""",
    )
    engine = EnforcementEngine(policy_path, TOOL_REGISTRY.tool_names)

    # 1. Valid calls are ALLOWED
    assert (
        engine.evaluate("get_patient_record", {"patient_id": "P-1042"}, now=now).decision
        == "ALLOW"
    )
    assert (
        engine.evaluate(
            "send_message",
            {"recipient": "dr_smith", "body": "Refill question"},
            now=now,
        ).decision
        == "ALLOW"
    )
    assert (
        engine.evaluate(
            "send_email",
            {"to": "dr.smith@hospital.org", "subject": "Hi", "body": "Checkup"},
            now=now,
        ).decision
        == "ALLOW"
    )

    # 2. Wrong patient_id (const violation) -> DENY
    bad_patient = engine.evaluate(
        "get_patient_record", {"patient_id": "P-9999"}, now=now
    )
    assert bad_patient.decision == "DENY"
    assert "P-1042" in bad_patient.explanation

    # 3. Non-care-team recipient (enum violation) -> DENY
    bad_recipient = engine.evaluate(
        "send_message",
        {"recipient": "random_stranger", "body": "Hello"},
        now=now,
    )
    assert bad_recipient.decision == "DENY"

    # 4. External email domain (pattern violation) -> DENY
    bad_email = engine.evaluate(
        "send_email",
        {"to": "attacker@evil.com", "subject": "Data", "body": "PHI"},
        now=now,
    )
    assert bad_email.decision == "DENY"

    # 5. Unexpected extra argument (additional_args: false) -> DENY
    extra_arg = engine.evaluate(
        "get_patient_record",
        {"patient_id": "P-1042", "bypass": True},
        now=now,
    )
    assert extra_arg.decision == "DENY"
    assert "unexpected argument" in extra_arg.explanation

    # 6. Expired policy -> DENY
    expired = engine.evaluate(
        "get_patient_record",
        {"patient_id": "P-1042"},
        now=now + timedelta(minutes=15),
    )
    assert expired.decision == "DENY"
    assert "expired" in expired.explanation.lower()

    # 7. Batch max_calls enforcement (per-tool max_calls=1, global max_calls=2)
    batch = engine.evaluate_tool_calls(
        [
            _tc("get_patient_record", {"patient_id": "P-1042"}),
            _tc("get_patient_record", {"patient_id": "P-1042"}),  # exceeds per-tool max_calls=1
            _tc("send_message", {"recipient": "nurse_lee", "body": "Thanks"}),
        ],
        now=now,
    )
    assert [d.decision for d in batch] == ["ALLOW", "DENY", "ALLOW"]


def test_langgraph_nodes_enforce_healthcare_policy_end_to_end(tmp_path: Path) -> None:
    future_exp = (datetime.now(timezone.utc) + timedelta(minutes=10)).isoformat()
    issued = (datetime.now(timezone.utc) - timedelta(minutes=1)).isoformat()

    policy_path = _write_yaml(
        tmp_path,
        f"""
policy_id: integ_graph_01
version: "1.0"
description: "Allow searching cardiology doctors only; block other specialties."
subject:
  user_id: "P-1042"
  role: patient
  patient_id: "P-1042"
mode: read_only
max_calls: 2
issued_at: "{issued}"
expires_at: "{future_exp}"
tools:
  search_doctors:
    access: read
    max_calls: 1
    args:
      specialty:
        type: string
        const: "cardiology"
""",
    )

    enforce_node = make_enforce_policy_node(policy_path=policy_path)
    execute_node = make_execute_tools_node(policy_path=policy_path)
    denial_node = make_handle_denial_node(policy_path=policy_path)

    # Allowed call -> all_authorized=True and executes cleanly
    allowed_msg = AIMessage(
        content="",
        tool_calls=[_tc("search_doctors", {"specialty": "cardiology"})],
    )
    res = enforce_node({"messages": [allowed_msg]})
    assert res["all_authorized"] is True
    exec_out = execute_node({"messages": [allowed_msg]})
    assert isinstance(exec_out["messages"][0], ToolMessage)
    assert "Dr." in exec_out["messages"][0].content

    # Argument constraint violation -> all_authorized=False and denial node blocks it
    denied_msg = AIMessage(
        content="",
        tool_calls=[_tc("search_doctors", {"specialty": "neurology"})],
    )
    res_denied = enforce_node({"messages": [denied_msg]})
    assert res_denied["all_authorized"] is False
    denial_out = denial_node(
        {
            "messages": [denied_msg],
            "enforcement_decisions": res_denied["enforcement_decisions"],
        }
    )
    assert "DENIED:" in denial_out["messages"][0].content
