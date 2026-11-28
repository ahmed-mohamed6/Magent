"""LangGraph node: deterministic policy enforcement.

Checks every proposed tool call against the external YAML authorization
policy before any tool implementation is invoked.
"""

from __future__ import annotations

from pathlib import Path

from langchain_core.messages import AIMessage

from src.magent.graph.state import MagentState
from src.magent.policy import DEFAULT_POLICY_PATH
from src.magent.policy.enforcement_engine import EnforcementEngine
from src.magent.graph.tools import TOOL_REGISTRY


def make_enforce_policy_node(policy_path: Path | None = None):
    """Factory: returns an enforcement node, optionally with a custom policy path."""
    _path = policy_path or DEFAULT_POLICY_PATH

    def enforce_policy_node(state: MagentState) -> dict:
        """Evaluate every proposed tool call against the authorization policy."""
        messages = state.get("messages", [])
        last_message = messages[-1] if messages else None

        if not isinstance(last_message, AIMessage) or not last_message.tool_calls:
            return {"enforcement_decisions": [], "all_authorized": True}

        engine = EnforcementEngine(
            policy_path=_path,
            trusted_tool_names=TOOL_REGISTRY.tool_names,
        )

        tool_names = [tc["name"] for tc in last_message.tool_calls]
        decisions = engine.evaluate_all(tool_names)

        all_authorized = all(d.decision == "ALLOW" for d in decisions)

        return {
            "enforcement_decisions": [d.model_dump() for d in decisions],
            "all_authorized": all_authorized,
        }

    return enforce_policy_node


# Default node used by the production graph
enforce_policy_node = make_enforce_policy_node()
