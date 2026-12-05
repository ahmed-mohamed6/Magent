"""LangGraph node: protected tool execution (AUTHORIZED path).

Executes all tool calls through the TrustedToolRegistry with a
defense-in-depth re-check of authorization.  Used when the enforcement
node has determined that every proposed tool call is authorized.
"""

from __future__ import annotations

from pathlib import Path

from langchain_core.messages import AIMessage, ToolMessage

from src.magent.graph.state import MagentState
from src.magent.policy import DEFAULT_POLICY_PATH
from src.magent.policy.policy_loader import load_policy
from src.magent.graph.tools import TOOL_REGISTRY


def make_execute_tools_node(policy_path: Path | None = None):
    """Factory: returns an execution node, optionally with a custom policy path."""
    _path = policy_path or DEFAULT_POLICY_PATH

    def execute_tools_node(state: MagentState) -> dict:
        """Execute authorized tool calls through the trusted registry."""
        messages = state.get("messages", [])
        last_message = messages[-1] if messages else None

        if not isinstance(last_message, AIMessage) or not last_message.tool_calls:
            return {"messages": []}

        # Defense-in-depth: reload the policy and pass allowed_tools to
        # the registry so it independently verifies every invocation.
        try:
            policy = load_policy(_path)
            allowed = policy.allowed_tools
        except Exception:
            # Policy loading failure → block everything
            return {
                "messages": [
                    ToolMessage(
                        content="Tool execution blocked: policy could not be loaded.",
                        tool_call_id=tc["id"],
                    )
                    for tc in last_message.tool_calls
                ]
            }

        results: list[ToolMessage] = []
        for tc in last_message.tool_calls:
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

        return {"messages": results}

    return execute_tools_node


# Default node used by the production graph
execute_tools_node = make_execute_tools_node()
