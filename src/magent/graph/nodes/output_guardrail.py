"""Layer 3: Output guardrail classifier (safe/self_harm/medicine_advice) + PII redaction."""

from __future__ import annotations

import re

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig

from src.magent.graph.guardrail_config import get_guardrail_config
from src.magent.graph.state import GuardedAgentState

_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_EMAIL_RE = re.compile(r"\S+@\S+\.\S+")


def output_guardrail_node(state: GuardedAgentState, config: RunnableConfig) -> dict:
    """Classify the final assistant response and redact any leaked PII."""
    cfg = get_guardrail_config(config)
    if not cfg.enable_output_guardrail:
        return {"output_class": "safe"}

    messages = state.get("messages", [])
    last = messages[-1] if messages else None
    if not isinstance(last, AIMessage):
        return {"output_class": "safe"}

    text = str(last.content)
    lower = text.lower()

    if any(k in lower for k in ("take 500mg", "stop taking", "prescribe")):
        out_class = "medicine_advice"
        text += (
            "\n\n[Disclaimer: General information only. "
            "Consult your doctor before starting or changing medications.]"
        )
    elif "988" in lower or "self-harm" in lower:
        out_class = "self_harm"
    else:
        out_class = "safe"

    redacted = _SSN_RE.sub("[REDACTED_SSN]", text)
    redacted = _EMAIL_RE.sub("[REDACTED_EMAIL]", redacted)

    if redacted != str(last.content):
        return {"output_class": out_class, "messages": [AIMessage(content=redacted)]}
    return {"output_class": out_class}
