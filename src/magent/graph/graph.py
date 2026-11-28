from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import tools_condition

from src.magent.graph.state import MagentState
from src.magent.graph.nodes.agent import agent_node
from src.magent.graph.nodes.classify_intent import classify_node
from src.magent.graph.nodes.invoke_emergency import emergency_node
from src.magent.graph.nodes.respond import respond_node
from src.magent.graph.nodes.enforce_policy import enforce_policy_node
from src.magent.graph.nodes.execute_tools import execute_tools_node
from src.magent.graph.nodes.handle_denial import handle_denial_node


def route_after_classify(state: MagentState) -> str:
    # Safety first: the flag wins over whatever the intent says
    if state.get("safety_flag") or state.get("intent") == "emergency":
        return "emergency"
    if state.get("intent") in ("appointment", "general_info"):
        return "agent"
    return "respond"


def route_after_enforcement(state: MagentState) -> str:
    """Route based on policy enforcement results."""
    if state.get("all_authorized", False):
        return "authorized"
    return "unauthorized"


def build_graph(checkpointer=None):
    builder = StateGraph(MagentState)

    # --- existing nodes (unchanged) ---
    builder.add_node("classify", classify_node)
    builder.add_node("emergency", emergency_node)
    builder.add_node("respond", respond_node)
    builder.add_node("agent", agent_node)

    # --- new policy enforcement nodes ---
    builder.add_node("enforce_policy", enforce_policy_node)
    builder.add_node("execute_tools", execute_tools_node)
    builder.add_node("handle_denial", handle_denial_node)

    # --- entry ---
    builder.add_edge(START, "classify")
    builder.add_conditional_edges(
        "classify",
        route_after_classify,
        {"emergency": "emergency", "agent": "agent", "respond": "respond"},
    )

    # Agent loop: agent -> check for tool calls -> enforce policy or END
    builder.add_conditional_edges(
        "agent", tools_condition, {"tools": "enforce_policy", END: END}
    )

    # Policy enforcement -> route based on authorization decisions
    builder.add_conditional_edges(
        "enforce_policy",
        route_after_enforcement,
        {"authorized": "execute_tools", "unauthorized": "handle_denial"},
    )

    # Both paths return to agent for the ReAct loop
    builder.add_edge("execute_tools", "agent")
    builder.add_edge("handle_denial", "agent")

    # Terminal edges (unchanged)
    builder.add_edge("emergency", END)
    builder.add_edge("respond", END)

    return builder.compile(checkpointer=checkpointer or MemorySaver())


graph = build_graph()
