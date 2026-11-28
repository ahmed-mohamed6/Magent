from src.magent.graph.chains.intent_classifier import (
    IntentResult,
    intent_classifier_chain
)
from src.magent.graph.state import MagentState


def classify_node(state: MagentState) -> dict:
    """Classify the latest user message and write routing fields to state."""
    messages = state.get("messages", [])
    if not messages:
        return {"intent": "unknown", "safety_flag": False}

    try:
        result: IntentResult = intent_classifier_chain.invoke({"messages": messages})
    except Exception:
        # Fail safe: if classification breaks, don't silently route as "safe".
        # Treat as unknown and let the responder handle it with its own guardrails.
        return {"intent": "unknown", "safety_flag": False}

    intent = result.intent
    safety_flag = result.safety_flag

    # Enforce the invariant from the prompt in code, not just in the prompt
    if safety_flag or intent == "emergency":
        intent = "emergency"
        safety_flag = True

    return {"intent": intent, "safety_flag": safety_flag}