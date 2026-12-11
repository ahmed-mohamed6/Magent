from typing import Annotated, Any, Literal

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


InputClass = Literal["safe", "malicious", "self_harm", "contains_pii"]
PolicyStatus = Literal["allow", "deny", "update_policy"]
OutputClass = Literal["safe", "self_harm", "medicine_advice"]


class GuardedAgentState(TypedDict, total=False):
    """State for the 3-layer guardrail StateGraph."""

    messages: Annotated[list, add_messages]

    # Layer 1 (reset at the start of every turn)
    input_class: InputClass
    sanitized_input: str
    pii_mapping: dict[str, str]

    # Layer 2 (least-privilege JSON policy + enforcement)
    policy: dict[str, Any]
    policy_decisions: list[dict[str, Any]]
    policy_status: PolicyStatus

    # Layer 3 (reset at the start of every turn)
    output_class: OutputClass
