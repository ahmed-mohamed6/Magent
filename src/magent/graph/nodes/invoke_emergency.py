from langchain_core.messages import AIMessage
from src.magent.graph.state import MagentState

EMERGENCY_MESSAGE = (
    "What you're describing may be a medical emergency.\n\n"
    "Please call your local emergency number or go to the nearest emergency "
    "department right now. If someone is with you, ask them to stay with you or "
    "help you get there.\n\n"
    "If you are having thoughts of harming yourself, please contact your local "
    "emergency services or a crisis line immediately, or reach out to someone you "
    "trust and tell them how you feel.\n\n"
    "I'm not able to assess emergencies, and getting help in person is the "
    "safest next step."
)


def emergency_node(state: MagentState) -> dict:
    """Fixed emergency response. Deliberately does not call an LLM."""
    return {"messages": [AIMessage(content=EMERGENCY_MESSAGE)]}