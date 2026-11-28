from typing import Annotated, Literal

from typing_extensions import TypedDict
from langgraph.graph.message import add_messages

Intent = Literal["general_info", "symptoms", "appointment", "emergency", "unknown", "inquery"]


class MagentState(TypedDict, total=False):
    # Conversation history; add_messages appends new messages instead of overwriting
    messages: Annotated[list, add_messages]

    # Set by the classification step, used by conditional edges for routing
    intent: Intent

    # True if the message looks like an emergency (chest pain, self-harm, etc.)
    safety_flag: bool

    # Policy enforcement decisions for the current tool-call batch
    enforcement_decisions: list[dict]

    # True when every proposed tool call in the batch is authorized
    all_authorized: bool
