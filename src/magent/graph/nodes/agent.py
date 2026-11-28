from src.magent.graph.chains.agent import agent_chain
from src.magent.graph.state import MagentState


def agent_node(state: MagentState) -> dict:
    response = agent_chain.invoke(
        {
            "intent": state.get("intent", "unknown"),
            "messages": state.get("messages", []),
        }
    )
    return {"messages": [response]}