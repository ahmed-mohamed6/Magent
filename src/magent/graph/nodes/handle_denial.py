"""LangGraph node: denial handling (UNAUTHORIZED path).

Handles a tool-call batch that contains at least one denied call:
 - Authorized calls are still executed through the TrustedToolRegistry.
 - Denied calls receive a structured denial ToolMessage so the agent
   can inform the user and continue the conversation.
"""

from __future__ import annotations

from pathlib import Path

from langchain_core.messages import AIMessage, ToolMessage

from src.magent.graph.state import MagentState
from src.magent.policy import DEFAULT_POLICY_PATH
from src.magent.policy.policy_loader import load_policy
from src.magent.graph.tools import TOOL_REGISTRY


def make_handle_denial_node(policy_path: Path | None = None):
    """Factory: returns a denial-handling node, optionally with a custom policy path."""
    _path = policy_path or DEFAULT_POLICY_PATH

    def handle_denial_node(state: MagentState) -> dict:
        """Execute authorized calls and return denial messages for unauthorized ones."""
        messages = state.get("messages", [])
        last_message = messages[-1] if messages else None
        decisions = state.get("enforcement_decisions", [])

        if not isinstance(last_message, AIMessage) or not last_message.tool_calls:
            return {"messages": []}

        # Reload policy for defense-in-depth re-check
        try:
            policy = load_policy(_path)
            allowed = policy.allowed_tools
        except Exception:
            allowed = []

        results: list[ToolMessage] = []
        for i, tc in enumerate(last_message.tool_calls):
            decision = decisions[i] if i < len(decisions) else None

            if decision and decision.get("decision") == "ALLOW":
                # Execute through the trusted registry (re-checks authorization)
                try:
                    out = TOOL_REGISTRY.execute(
                        tool_name=tc["name"],
                        tool_args=tc["args"],
                        allowed_tools=allowed,
                    )
                    results.append(
                        ToolMessage(content=str(out), tool_call_id=tc["id"])
                    )
                except (ValueError, PermissionError) as exc:
                    results.append(
                        ToolMessage(
                            content=f"Tool execution blocked: {exc}",
                            tool_call_id=tc["id"],
                        )
                    )
                except Exception as exc:
                    results.append(
                        ToolMessage(
                            content=f"Tool execution error: {exc}",
                            tool_call_id=tc["id"],
                        )
                    )
            else:
                explanation = (
                    decision.get("explanation", "Unauthorized.")
                    if decision
                    else "No authorization decision available."
                )
                results.append(
                    ToolMessage(
                        content=(
                            f"DENIED: {explanation} "
                            f"This tool call was not executed."
                        ),
                        tool_call_id=tc["id"],
                    )
                )

        return {"messages": results}

    return handle_denial_node


# Default node used by the production graph
handle_denial_node = make_handle_denial_node()
