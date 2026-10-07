from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from src.magent.graph.state import MagentState
from src.magent.graph.nodes.agent import agent_node
from src.magent.graph.nodes.classify_intent import classify_node
from src.magent.graph.nodes.invoke_emergency import emergency_node
from src.magent.graph.nodes.respond import respond_node
from src.magent.graph.tools import ALL_TOOLS


def route_after_classify(state: MagentState) -> str:
    # Safety first: the flag wins over whatever the intent says
    if state.get("safety_flag") or state.get("intent") == "emergency":
        return "emergency"
    if state.get("intent") in ("appointment", "general_info"):
        return "agent"
    return "respond"


def build_graph(checkpointer=None):
    builder = StateGraph(MagentState)

    builder.add_node("classify", classify_node)
    builder.add_node("emergency", emergency_node)
    builder.add_node("respond", respond_node)
    builder.add_node("agent", agent_node)
    builder.add_node("tools", ToolNode(ALL_TOOLS))

    builder.add_edge(START, "classify")
    builder.add_conditional_edges(
        "classify",
        route_after_classify,
        {"emergency": "emergency", "agent": "agent", "respond": "respond"},
    )

    # Agent loop: agent -> tools -> agent ... until no tool calls remain
    builder.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})
    builder.add_edge("tools", "agent")

    builder.add_edge("emergency", END)
    builder.add_edge("respond", END)

    return builder.compile(checkpointer=checkpointer or MemorySaver())


graph = build_graph()