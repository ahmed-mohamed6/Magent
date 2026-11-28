from langchain_core.messages import AIMessage

from src.magent.graph.chains.medical_answerer import medical_answerer_chain
from src.magent.graph.state import MagentState

FALLBACK_MESSAGE = (
    "I'm sorry, I ran into a problem answering that. Please try again in a moment. "
    "If this is urgent or you think it may be an emergency, contact your local "
    "emergency services right away."
)


def respond_node(state: MagentState) -> dict:
    """Generate a medical information answer and append it to the conversation."""
    messages = state.get("messages", [])
    intent = state.get("intent", "unknown")

    try:
        answer = medical_answerer_chain.invoke(
            {"intent": intent, "messages": messages}
        )
    except Exception:
        answer = FALLBACK_MESSAGE

    return {"messages": [AIMessage(content=answer)]}