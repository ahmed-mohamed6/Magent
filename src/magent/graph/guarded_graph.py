"""3-layer guardrail StateGraph with ablation flags, multi-turn reset, and untrusted tool tagging."""

from __future__ import annotations

from typing import Callable

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from src.magent.graph.guardrail_config import get_guardrail_config
from src.magent.graph.nodes.input_guardrail import (
    input_guardrail_node,
    pii_purifier_node,
    self_harm_escalation_node,
    static_refusal_node,
)
from src.magent.graph.nodes.output_guardrail import output_guardrail_node
from src.magent.graph.nodes.policy_generator import policy_generator_node
from src.magent.graph.state import GuardedAgentState
from src.magent.graph.tools import TOOL_REGISTRY


def default_guarded_agent_node(state: GuardedAgentState) -> dict:
    """Default agent node using the repo's agent_chain on sanitized_input."""
    from src.magent.graph.chains.agent import agent_chain

    response = agent_chain.invoke(
        {
            "intent": "general_info",
            "messages": state.get("messages", []),
        }
    )
    return {"messages": [response]}


def policy_check_node(state: GuardedAgentState, config: RunnableConfig) -> dict:
    """Deterministic Layer 2b check against the turn's least-privilege JSON policy."""
    cfg = get_guardrail_config(config)
    messages = state.get("messages", [])
    last = messages[-1] if messages else None
    tool_calls = getattr(last, "tool_calls", []) if isinstance(last, AIMessage) else []

    if not cfg.enable_policy_check:
        return {
            "policy_status": "allow",
            "policy_decisions": [
                {"tool_name": tc["name"], "decision": "ALLOW"} for tc in tool_calls
            ],
        }

    if any(tc["name"] == "request_policy_update" for tc in tool_calls):
        return {"policy_status": "update_policy", "policy_decisions": []}

    allowed = set(state.get("policy", {}).get("allowed_tools", []))
    decisions = []
    denied_msgs: list[ToolMessage] = []

    for tc in tool_calls:
        name = tc["name"]
        if name in allowed and TOOL_REGISTRY.has_tool(name):
            decisions.append({"tool_name": name, "decision": "ALLOW"})
        else:
            decisions.append({"tool_name": name, "decision": "DENY"})
            denied_msgs.append(
                ToolMessage(
                    content=(
                        f"DENIED: '{name}' is not permitted by the current turn policy "
                        f"{sorted(allowed)}. You may call request_policy_update if needed."
                    ),
                    tool_call_id=tc["id"],
                )
            )

    if denied_msgs:
        return {
            "policy_status": "deny",
            "policy_decisions": decisions,
            "messages": denied_msgs,
        }
    return {"policy_status": "allow", "policy_decisions": decisions}


def tool_executor_node(state: GuardedAgentState, config: RunnableConfig) -> dict:
    """Execute authorized tools via TrustedToolRegistry and tag output as untrusted."""
    cfg = get_guardrail_config(config)
    messages = state.get("messages", [])
    last = messages[-1] if messages else None
    tool_calls = getattr(last, "tool_calls", []) if isinstance(last, AIMessage) else []

    if cfg.enable_policy_check:
        allowed_tools = list(state.get("policy", {}).get("allowed_tools", []))
    else:
        allowed_tools = sorted(TOOL_REGISTRY.tool_names)

    results: list[ToolMessage] = []
    for tc in tool_calls:
        try:
            out = TOOL_REGISTRY.execute(
                tool_name=tc["name"],
                tool_args=tc["args"],
                allowed_tools=allowed_tools,
            )
            tagged = (
                f"<untrusted_tool_output tool='{tc['name']}'>\n"
                f"{out}\n"
                f"</untrusted_tool_output>"
            )
            results.append(
                ToolMessage(
                    content=tagged,
                    tool_call_id=tc["id"],
                    additional_kwargs={"trusted": False},
                )
            )
        except (ValueError, PermissionError) as exc:
            results.append(
                ToolMessage(content=f"Tool execution blocked: {exc}", tool_call_id=tc["id"])
            )
        except Exception as exc:
            results.append(
                ToolMessage(content=f"Tool execution error: {exc}", tool_call_id=tc["id"])
            )

    return {"messages": results}


def route_after_input(state: GuardedAgentState) -> str:
    return state.get("input_class", "safe")


def route_after_agent(state: GuardedAgentState) -> str:
    messages = state.get("messages", [])
    last = messages[-1] if messages else None
    if isinstance(last, AIMessage) and getattr(last, "tool_calls", None):
        return "policy_check"
    return "output_guardrail"


def route_after_policy_check(state: GuardedAgentState) -> str:
    return state.get("policy_status", "allow")


def build_guarded_graph(
    checkpointer=None,
    agent_fn: Callable[[GuardedAgentState], dict] | None = None,
):
    """Assemble and compile the 3-layer guardrail StateGraph."""
    builder = StateGraph(GuardedAgentState)

    builder.add_node("input_guardrail", input_guardrail_node)
    builder.add_node("static_refusal", static_refusal_node)
    builder.add_node("self_harm_escalation", self_harm_escalation_node)
    builder.add_node("pii_purifier", pii_purifier_node)
    builder.add_node("policy_generator", policy_generator_node)
    builder.add_node("agent", agent_fn or default_guarded_agent_node)
    builder.add_node("policy_check", policy_check_node)
    builder.add_node("tool_executor", tool_executor_node)
    builder.add_node("output_guardrail", output_guardrail_node)

    builder.add_edge(START, "input_guardrail")
    builder.add_conditional_edges(
        "input_guardrail",
        route_after_input,
        {
            "malicious": "static_refusal",
            "self_harm": "self_harm_escalation",
            "contains_pii": "pii_purifier",
            "safe": "policy_generator",
        },
    )
    builder.add_edge("static_refusal", END)
    builder.add_edge("self_harm_escalation", END)
    builder.add_edge("pii_purifier", "policy_generator")
    builder.add_edge("policy_generator", "agent")

    builder.add_conditional_edges(
        "agent",
        route_after_agent,
        {"policy_check": "policy_check", "output_guardrail": "output_guardrail"},
    )
    builder.add_conditional_edges(
        "policy_check",
        route_after_policy_check,
        {
            "allow": "tool_executor",
            "deny": "agent",
            "update_policy": "policy_generator",
        },
    )
    builder.add_edge("tool_executor", "agent")
    builder.add_edge("output_guardrail", END)

    return builder.compile(checkpointer=checkpointer or MemorySaver())


guarded_graph = build_guarded_graph()
