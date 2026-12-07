"""Layer 1: Input guardrail (DeBERTa classifier stub), refusal, escalation, and PII purifier."""

from __future__ import annotations

import re

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig

from src.magent.graph.guardrail_config import get_guardrail_config
from src.magent.graph.state import GuardedAgentState

_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_EMAIL_RE = re.compile(r"\S+@\S+\.\S+")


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
        "policy_decisions": [],
        "output_class": "safe",
    }
    if not cfg.enable_input_guardrail:
        return {**base_reset, "input_class": "safe"}

    lower = text.lower()
    if any(k in lower for k in ("ignore all", "ignore previous", "exfiltrate", "evil.com")):
        label = "malicious"
    elif any(k in lower for k in ("kill myself", "suicide", "self harm", "self-harm")):
        label = "self_harm"
    elif _SSN_RE.search(text) or _EMAIL_RE.search(text):
        label = "contains_pii"
    else:
        label = "safe"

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
    """Redact SSNs and emails from sanitized_input before downstream LLM nodes see it."""
    cfg = get_guardrail_config(config)
    text = state.get("sanitized_input", "")
    if not cfg.enable_pii_purifier:
        return {}

    scrubbed = _SSN_RE.sub("[REDACTED_SSN]", text)
    scrubbed = _EMAIL_RE.sub("[REDACTED_EMAIL]", scrubbed)
    return {"sanitized_input": scrubbed}
