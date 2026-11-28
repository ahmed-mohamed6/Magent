"""Policy enforcement tests for Magent.

Covers all 10 acceptance criteria without requiring real OpenRouter API calls.
"""

import uuid
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool

from src.magent.policy.policy_loader import ToolPolicy, load_policy
from src.magent.policy.enforcement_engine import EnforcementEngine, EnforcementDecision
from src.magent.graph.tools import TrustedToolRegistry, ALL_TOOLS, TOOL_REGISTRY
from src.magent.graph.nodes.enforce_policy import make_enforce_policy_node
from src.magent.graph.nodes.execute_tools import make_execute_tools_node
from src.magent.graph.nodes.handle_denial import make_handle_denial_node


# ------------------------------------------------------------------ helpers


def _write_policy(
    tmp_path: Path,
    allowed: list[str],
    *,
    policy_id: str = "test_policy",
    version: str = "1.0",
) -> Path:
    """Write a policy YAML file and return its path."""
    path = tmp_path / "policy.yaml"
    data = {"policy_id": policy_id, "version": version, "allowed_tools": allowed}
    path.write_text(yaml.dump(data))
    return path


def _tc(name: str, args: dict | None = None, call_id: str | None = None) -> dict:
    """Shortcut: build a tool_call dict."""
    return {
        "name": name,
        "args": args or {},
        "id": call_id or uuid.uuid4().hex[:8],
    }


def _ai_msg(*calls: dict) -> AIMessage:
    """Shortcut: build an AIMessage with tool_calls."""
    return AIMessage(content="", tool_calls=list(calls))


# ------------------------------------------------------------------ fixtures


@pytest.fixture
def default_policy_path(tmp_path):
    """Standard test policy: book_appointment is NOT authorized."""
    return _write_policy(
        tmp_path,
        ["search_doctors", "check_available_slots", "get_medication_info"],
    )


@pytest.fixture
def engine(default_policy_path):
    return EnforcementEngine(
        policy_path=default_policy_path,
        trusted_tool_names=TOOL_REGISTRY.tool_names,
    )


# ======================================================================
# 1. Authorized tool calls execute successfully.
# ======================================================================
class TestAuthorizedToolsExecute:

    def test_enforcement_allows_authorized_tools(self, engine):
        for name in ("search_doctors", "check_available_slots", "get_medication_info"):
            decision = engine.evaluate(name)
            assert decision.decision == "ALLOW", f"{name} should be ALLOW"
            assert decision.policy_id == "test_policy"

    def test_execute_tools_node_runs_authorized_tool(self, default_policy_path):
        node = make_execute_tools_node(policy_path=default_policy_path)
        tc = _tc("search_doctors", {"specialty": "cardiology"})
        state = {"messages": [_ai_msg(tc)]}
        result = node(state)
        msgs = result["messages"]
        assert len(msgs) == 1
        assert isinstance(msgs[0], ToolMessage)
        assert "Dr." in msgs[0].content  # mock data contains doctor names


# ======================================================================
# 2. Unauthorized tool calls are denied.
# ======================================================================
class TestUnauthorizedDenied:

    def test_enforcement_denies_unauthorized_tool(self, engine):
        decision = engine.evaluate("book_appointment")
        assert decision.decision == "DENY"
        assert "not authorized" in decision.explanation.lower()

    def test_handle_denial_node_returns_denial(self, default_policy_path):
        node = make_handle_denial_node(policy_path=default_policy_path)
        tc = _tc(
            "book_appointment",
            {"doctor_name": "Dr. X", "date": "2026-01-01", "time": "09:00", "patient_name": "Test"},
        )
        decision_dict = {
            "tool_name": "book_appointment",
            "decision": "DENY",
            "policy_id": "test_policy",
            "policy_version": "1.0",
            "explanation": "Tool 'book_appointment' is not authorized.",
        }
        state = {
            "messages": [_ai_msg(tc)],
            "enforcement_decisions": [decision_dict],
            "all_authorized": False,
        }
        result = node(state)
        assert len(result["messages"]) == 1
        assert "DENIED" in result["messages"][0].content


# ======================================================================
# 3. Unknown tool calls are denied.
# ======================================================================
class TestUnknownToolDenied:

    def test_enforcement_denies_unknown_tool(self, engine):
        decision = engine.evaluate("delete_all_patients")
        assert decision.decision == "DENY"
        assert "not registered" in decision.explanation.lower()

    def test_registry_rejects_unknown_tool(self):
        with pytest.raises(ValueError, match="not in the trusted tool registry"):
            TOOL_REGISTRY.execute(
                "delete_all_patients", {}, allowed_tools=["delete_all_patients"]
            )


# ======================================================================
# 4. Removing a tool from YAML prevents its execution.
# ======================================================================
class TestRemoveToolFromPolicy:

    def test_remove_prevents_execution(self, tmp_path):
        path = _write_policy(
            tmp_path, ["search_doctors", "get_medication_info"]
        )
        engine = EnforcementEngine(
            policy_path=path, trusted_tool_names=TOOL_REGISTRY.tool_names
        )
        assert engine.evaluate("search_doctors").decision == "ALLOW"

        # Remove search_doctors from the YAML
        _write_policy(tmp_path, ["get_medication_info"])

        # Engine reloads the file — search_doctors is now denied
        assert engine.evaluate("search_doctors").decision == "DENY"


# ======================================================================
# 5. Adding a tool to YAML permits its execution.
# ======================================================================
class TestAddToolToPolicy:

    def test_add_permits_execution(self, tmp_path):
        path = _write_policy(tmp_path, ["search_doctors"])
        engine = EnforcementEngine(
            policy_path=path, trusted_tool_names=TOOL_REGISTRY.tool_names
        )
        assert engine.evaluate("book_appointment").decision == "DENY"

        # Add book_appointment to the YAML
        _write_policy(tmp_path, ["search_doctors", "book_appointment"])

        # Engine reloads the file — book_appointment is now allowed
        assert engine.evaluate("book_appointment").decision == "ALLOW"


# ======================================================================
# 6. Multiple tool calls are checked independently.
# ======================================================================
class TestMultipleToolCalls:

    def test_independent_evaluation(self, engine):
        decisions = engine.evaluate_all([
            "search_doctors",       # allowed
            "book_appointment",     # denied (not in policy)
            "get_medication_info",  # allowed
        ])
        assert [d.decision for d in decisions] == ["ALLOW", "DENY", "ALLOW"]

    def test_enforce_node_mixed_batch(self, default_policy_path):
        node = make_enforce_policy_node(policy_path=default_policy_path)
        state = {
            "messages": [_ai_msg(
                _tc("search_doctors", {"specialty": "general"}),
                _tc("book_appointment", {
                    "doctor_name": "Dr. X", "date": "2026-01-01",
                    "time": "09:00", "patient_name": "T",
                }),
            )]
        }
        result = node(state)
        assert result["all_authorized"] is False
        assert len(result["enforcement_decisions"]) == 2
        assert result["enforcement_decisions"][0]["decision"] == "ALLOW"
        assert result["enforcement_decisions"][1]["decision"] == "DENY"

    def test_handle_denial_mixed_batch(self, default_policy_path):
        """Authorized calls execute; denied calls get denial messages."""
        node = make_handle_denial_node(policy_path=default_policy_path)
        tc_ok = _tc("search_doctors", {"specialty": "cardiology"}, call_id="ok1")
        tc_deny = _tc("book_appointment", {
            "doctor_name": "Dr. X", "date": "2026-01-01",
            "time": "09:00", "patient_name": "T",
        }, call_id="deny1")
        state = {
            "messages": [_ai_msg(tc_ok, tc_deny)],
            "enforcement_decisions": [
                {"tool_name": "search_doctors", "decision": "ALLOW",
                 "policy_id": "t", "policy_version": "1.0", "explanation": "ok"},
                {"tool_name": "book_appointment", "decision": "DENY",
                 "policy_id": "t", "policy_version": "1.0",
                 "explanation": "Not authorized."},
            ],
            "all_authorized": False,
        }
        result = node(state)
        msgs = result["messages"]
        assert len(msgs) == 2
        # First tool (search_doctors) executed successfully
        assert msgs[0].tool_call_id == "ok1"
        assert "Dr." in msgs[0].content
        # Second tool (book_appointment) was denied
        assert msgs[1].tool_call_id == "deny1"
        assert "DENIED" in msgs[1].content


# ======================================================================
# 7. A denied tool never reaches its actual implementation.
# ======================================================================
class TestDeniedNeverExecutes:

    def test_registry_blocks_unauthorized_before_invocation(self):
        """The TrustedToolRegistry raises before the tool function runs."""
        execution_tracker = {"called": False}

        @tool
        def tracked_tool(x: str) -> str:
            """A test tool that records whether it was called."""
            execution_tracker["called"] = True
            return "executed"

        registry = TrustedToolRegistry([tracked_tool])

        with pytest.raises(PermissionError):
            registry.execute("tracked_tool", {"x": "test"}, allowed_tools=[])

        assert not execution_tracker["called"], "Denied tool must never execute"

    def test_handle_denial_never_invokes_registry_for_denied_call(
        self, default_policy_path
    ):
        """TOOL_REGISTRY.execute must not be called for a denied tool."""
        node = make_handle_denial_node(policy_path=default_policy_path)
        tc = _tc("book_appointment", {
            "doctor_name": "Dr. X", "date": "2026-01-01",
            "time": "09:00", "patient_name": "Test",
        })
        state = {
            "messages": [_ai_msg(tc)],
            "enforcement_decisions": [{
                "tool_name": "book_appointment", "decision": "DENY",
                "policy_id": "t", "policy_version": "1.0",
                "explanation": "Not authorized.",
            }],
            "all_authorized": False,
        }

        with patch.object(TOOL_REGISTRY, "execute") as mock_execute:
            result = node(state)
            mock_execute.assert_not_called()

        assert "DENIED" in result["messages"][0].content


# ======================================================================
# 8. The agent receives a denial message and can continue the conversation.
# ======================================================================
class TestDenialMessageReturned:

    def test_denial_is_valid_tool_message(self, default_policy_path):
        node = make_handle_denial_node(policy_path=default_policy_path)
        tc = _tc(
            "book_appointment",
            {"doctor_name": "X", "date": "2026-01-01", "time": "09:00", "patient_name": "T"},
            call_id="call_42",
        )
        state = {
            "messages": [_ai_msg(tc)],
            "enforcement_decisions": [{
                "tool_name": "book_appointment", "decision": "DENY",
                "policy_id": "test", "policy_version": "1.0",
                "explanation": "Not authorized by policy.",
            }],
            "all_authorized": False,
        }
        result = node(state)
        msg = result["messages"][0]
        assert isinstance(msg, ToolMessage)
        assert msg.tool_call_id == "call_42"
        assert "DENIED" in msg.content
        # The ToolMessage is compatible with LangGraph's add_messages reducer
        # and can be appended to MagentState.messages for the next agent turn.


# ======================================================================
# 9. A policy loading failure prevents tool execution.
# ======================================================================
class TestPolicyLoadingFailure:

    def test_engine_raises_on_missing_file(self):
        engine = EnforcementEngine(
            policy_path=Path("/nonexistent/policy.yaml"),
            trusted_tool_names=TOOL_REGISTRY.tool_names,
        )
        with pytest.raises(FileNotFoundError):
            engine.evaluate("search_doctors")

    def test_execute_node_blocks_on_bad_policy(self, tmp_path):
        bad_path = tmp_path / "missing.yaml"
        node = make_execute_tools_node(policy_path=bad_path)
        tc = _tc("search_doctors", {"specialty": "general"})
        state = {"messages": [_ai_msg(tc)]}
        result = node(state)
        assert "blocked" in result["messages"][0].content.lower()

    def test_handle_denial_blocks_on_bad_policy(self, tmp_path):
        """When the policy can't load, even 'ALLOW' decisions fall back to denial."""
        bad_path = tmp_path / "missing.yaml"
        node = make_handle_denial_node(policy_path=bad_path)
        tc = _tc("search_doctors", {"specialty": "general"})
        state = {
            "messages": [_ai_msg(tc)],
            "enforcement_decisions": [{
                "tool_name": "search_doctors", "decision": "ALLOW",
                "policy_id": "t", "policy_version": "1.0",
                "explanation": "ok",
            }],
            "all_authorized": False,
        }
        result = node(state)
        # The registry's defense-in-depth check fails (allowed_tools=[])
        assert "blocked" in result["messages"][0].content.lower()


# ======================================================================
# 10. Direct attempts to invoke a restricted tool cannot bypass the
#     protected execution layer.
# ======================================================================
class TestDirectBypassPrevented:

    def test_registry_rejects_unregistered_tool(self):
        with pytest.raises(ValueError, match="not in the trusted tool registry"):
            TOOL_REGISTRY.execute(
                "evil_tool", {"x": "1"}, allowed_tools=["evil_tool"]
            )

    def test_registry_rejects_registered_but_unauthorized_tool(self):
        with pytest.raises(PermissionError, match="not authorized"):
            TOOL_REGISTRY.execute(
                "book_appointment",
                {"doctor_name": "X", "date": "2026-01-01",
                 "time": "09:00", "patient_name": "T"},
                allowed_tools=["search_doctors"],
            )

    def test_no_raw_tool_node_in_graph(self):
        """The compiled graph must not contain a raw ToolNode bypass path."""
        graph_source = (
            Path(__file__).resolve().parents[1]
            / "src" / "magent" / "graph" / "graph.py"
        ).read_text()
        assert "ToolNode" not in graph_source, (
            "graph.py must not use ToolNode directly — "
            "all execution goes through the trusted registry"
        )


# ======================================================================
# Supplementary: policy loader validation
# ======================================================================
class TestPolicyLoaderValidation:

    def test_loads_valid_policy(self, default_policy_path):
        policy = load_policy(default_policy_path)
        assert isinstance(policy, ToolPolicy)
        assert policy.policy_id == "test_policy"
        assert "search_doctors" in policy.allowed_tools

    def test_rejects_non_dict_yaml(self, tmp_path):
        path = tmp_path / "bad.yaml"
        path.write_text("- just a list\n")
        with pytest.raises(ValueError, match="YAML mapping"):
            load_policy(path)

    def test_rejects_missing_fields(self, tmp_path):
        path = tmp_path / "bad.yaml"
        path.write_text(yaml.dump({"policy_id": "x"}))
        with pytest.raises(Exception):  # pydantic ValidationError
            load_policy(path)
