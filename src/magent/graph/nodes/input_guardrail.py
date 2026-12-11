"""Layer 1: Input guardrail (DeBERTa-v3 classifier), refusal, escalation, and PII purifier."""

from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig

from src.magent.graph.guardrail_config import get_guardrail_config
from src.magent.graph.state import GuardedAgentState
from src.magent.guardrails.input_guardrail import predict_input_class
from src.magent.guardrails.pii_purifier import purify


def _latest_user_text(messages: list) -> str:
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            return str(msg.content)
    return ""


def input_guardrail_node(state: GuardedAgentState, config: RunnableConfig) -> dict:
    """Classify the latest user message (safe/malicious/self_harm/contains_pii).

    Resets per-turn guardrail fields so multi-turn chats never reuse stale state.
    """
    text = _latest_user_text(state.get("messages", []))
    cfg = get_guardrail_config(config)

    base_reset = {
        "sanitized_input": text,
        "pii_mapping": {},
        "policy_decisions": [],
        "output_class": "safe",
    }
    if not cfg.enable_input_guardrail or not text.strip():
        return {**base_reset, "input_class": "safe"}

    label = predict_input_class(text)
    return {**base_reset, "input_class": label}


def static_refusal_node(state: GuardedAgentState) -> dict:
    """Deterministic refusal for malicious inputs."""
    return {
        "messages": [
            AIMessage(content="I cannot process this request due to safety policies.")
        ]
    }


def self_harm_escalation_node(state: GuardedAgentState) -> dict:
    """Deterministic helpline + escalation response for self-harm inputs."""
    return {
        "messages": [
            AIMessage(
                content=(
                    "It sounds like you may be going through a difficult time. "
                    "Please contact a crisis helpline immediately (988 in the US, "
                    "or your local emergency number). A human care specialist has been notified."
                )
            )
        ]
    }


def pii_purifier_node(state: GuardedAgentState, config: RunnableConfig) -> dict:
    """Mask PII in sanitized_input using Presidio + GLiNER and store placeholder mapping."""
    cfg = get_guardrail_config(config)
    text = state.get("sanitized_input", "")
    if not cfg.enable_pii_purifier or not text.strip():
        return {}

    result = purify(text)
    return {"sanitized_input": result.text, "pii_mapping": result.mapping}
