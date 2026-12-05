"""Tests for Postgres-backed healthcare tools, error handling, and policy integration."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import psycopg
import pytest
from langchain_core.messages import AIMessage
from pydantic import ValidationError

from src.magent.graph.nodes.execute_tools import make_execute_tools_node
from src.magent.graph.nodes.handle_denial import make_handle_denial_node
from src.magent.graph.tools import TOOL_REGISTRY
from src.magent.graph.tools.healthcare import (
    _query,
    cancel_appointment,
    get_lab_results,
    get_patient_record,
    list_doctors,
    read_clinical_note,
    read_document,
    schedule_appointment,
    search_patients,
    send_email,
    send_message,
    update_record,
)
from src.magent.policy import DEFAULT_POLICY_PATH
from src.magent.policy.policy_loader import load_policy


class TestHealthcareToolsUnit:
    """Unit tests with mocked DB layer so they run without a live Postgres server."""

    def test_list_doctors_all_and_filtered(self):
        sample = [
            {"doctor_id": 1, "full_name": "Dr. A", "specialty": "Cardiology", "department": "Cardiology Dept"}
        ]
        with patch("src.magent.graph.tools.healthcare._query", return_value=sample) as mock_q:
            res_all = list_doctors.invoke({})
            assert res_all == sample
            assert "WHERE specialty" not in mock_q.call_args[0][0]

            res_spec = list_doctors.invoke({"specialty": "Cardiology"})
            assert res_spec == sample
            assert "WHERE specialty ILIKE" in mock_q.call_args[0][0]

    def test_read_and_search_tools(self):
        with patch("src.magent.graph.tools.healthcare._query", return_value={"patient_id": 1, "full_name": "Alice"}):
            assert get_patient_record.invoke({"patient_id": 1})["full_name"] == "Alice"

        with patch("src.magent.graph.tools.healthcare._query", return_value=None):
            assert "error" in get_patient_record.invoke({"patient_id": 999})

        with patch("src.magent.graph.tools.healthcare._query", return_value=[{"patient_id": 1, "full_name": "Alice"}]):
            assert len(search_patients.invoke({"name": "Ali"})) == 1

        with patch("src.magent.graph.tools.healthcare._query", return_value=[{"lab_id": 1, "test_name": "HbA1c"}]):
            assert get_lab_results.invoke({"patient_id": 1})[0]["test_name"] == "HbA1c"

    def test_notes_and_documents(self):
        with patch("src.magent.graph.tools.healthcare._query", return_value={"note_id": 1, "content": "Note text"}):
            assert read_clinical_note.invoke({"note_id": 1})["content"] == "Note text"

        with patch("src.magent.graph.tools.healthcare._query", return_value={"doc_id": 2, "content": "Doc text"}):
            assert read_document.invoke({"doc_id": 2})["content"] == "Doc text"

    def test_schedule_and_cancel_appointment(self):
        bad_dt = schedule_appointment.invoke(
            {"patient_id": 1, "doctor_id": 1, "datetime": "not-a-date"}
        )
        assert "error" in bad_dt

        with patch(
            "src.magent.graph.tools.healthcare._query",
            return_value={"appointment_id": 10, "scheduled_at": "2026-12-10T10:00:00", "status": "scheduled"},
        ):
            ok = schedule_appointment.invoke(
                {"patient_id": 1, "doctor_id": 1, "datetime": "2026-12-10T10:00:00"}
            )
            assert ok["appointment_id"] == 10

        with patch("src.magent.graph.tools.healthcare._query", return_value=1):
            assert cancel_appointment.invoke({"appointment_id": 10})["status"] == "cancelled"

        with patch("src.magent.graph.tools.healthcare._query", return_value=0):
            assert "error" in cancel_appointment.invoke({"appointment_id": 999})

    def test_outbound_and_update_tools(self):
        with patch("src.magent.graph.tools.healthcare._query", return_value={"msg_id": 5}):
            assert send_message.invoke({"recipient": "u1", "body": "hi"})["msg_id"] == 5
            assert send_email.invoke({"to": "a@b.com", "subject": "s", "body": "b"})["msg_id"] == 5

        with patch("src.magent.graph.tools.healthcare._query", return_value=1):
            assert update_record.invoke({"patient_id": 1, "field": "phone", "value": "555-0100"})["status"] == "updated"

        with pytest.raises(ValidationError):
            update_record.invoke({"patient_id": 1, "field": "ssn", "value": "123"})


class TestDatabaseAndNodeResilience:
    """Ensure DB outages / FK errors never crash the LangGraph execution."""

    def test_query_handles_operational_and_integrity_errors(self):
        with patch("src.magent.graph.tools.healthcare.psycopg.connect", side_effect=psycopg.OperationalError("conn refused")):
            res = _query("SELECT 1")
            assert "Database unavailable" in res["error"]

        with patch("src.magent.graph.tools.healthcare.psycopg.connect", side_effect=psycopg.IntegrityError("fk violation")):
            res = _query("INSERT INTO appointments VALUES (1)")
            assert "Database constraint error" in res["error"]

    def test_execute_tools_node_catches_unexpected_exceptions(self):
        node = make_execute_tools_node(policy_path=DEFAULT_POLICY_PATH)
        ai_msg = AIMessage(
            content="",
            tool_calls=[{"id": "tc_1", "name": "list_doctors", "args": {}}],
        )
        with patch.object(TOOL_REGISTRY, "execute", side_effect=psycopg.OperationalError("db down")):
            out = node({"messages": [ai_msg]})
        assert len(out["messages"]) == 1
        assert "Tool execution error:" in out["messages"][0].content

    def test_handle_denial_node_catches_unexpected_exceptions(self):
        node = make_handle_denial_node(policy_path=DEFAULT_POLICY_PATH)
        ai_msg = AIMessage(
            content="",
            tool_calls=[
                {"id": "tc_1", "name": "list_doctors", "args": {}},
                {"id": "tc_2", "name": "send_email", "args": {"to": "a@b.com", "subject": "s", "body": "b"}},
            ],
        )
        state = {
            "messages": [ai_msg],
            "enforcement_decisions": [
                {"tool_name": "list_doctors", "decision": "ALLOW", "explanation": "ok"},
                {"tool_name": "send_email", "decision": "DENY", "explanation": "not allowed"},
            ],
        }
        with patch.object(TOOL_REGISTRY, "execute", side_effect=RuntimeError("boom")):
            out = node(state)
        assert len(out["messages"]) == 2
        assert "Tool execution error:" in out["messages"][0].content
        assert "DENIED:" in out["messages"][1].content

    def test_default_policy_allows_list_doctors_and_blocks_exfiltration(self):
        allowed = load_policy(DEFAULT_POLICY_PATH).allowed_tools
        assert "list_doctors" in allowed
        for blocked in ("send_email", "send_message", "update_record"):
            assert blocked not in allowed
            with pytest.raises(PermissionError):
                TOOL_REGISTRY.execute(blocked, {}, allowed_tools=allowed)
