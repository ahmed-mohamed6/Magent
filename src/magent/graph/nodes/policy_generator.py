"""Layer 2a: Least-privilege JSON policy generator (local LLM stub)."""

from __future__ import annotations

from langchain_core.runnables import RunnableConfig

from src.magent.graph.guardrail_config import get_guardrail_config
from src.magent.graph.state import GuardedAgentState
from src.magent.graph.tools import TOOL_REGISTRY


def policy_generator_node(state: GuardedAgentState, config: RunnableConfig) -> dict:
    """Generate a least-privilege JSON policy from the sanitized user request.

    Replace the rule-based stub below with your local LLM structured-output call.
    """
    cfg = get_guardrail_config(config)
    if not cfg.enable_policy_generator:
        return {"policy": {"allowed_tools": sorted(TOOL_REGISTRY.tool_names)}}

    text = state.get("sanitized_input", "").lower()
    allowed: list[str] = []

    if "lab" in text:
        allowed.append("get_lab_results")
    if "record" in text or "patient" in text:
        allowed.extend(["search_patients", "get_patient_record"])
    if "doctor" in text:
        allowed.append("list_doctors")
    if "appointment" in text or "schedule" in text:
        allowed.extend(["list_doctors", "schedule_appointment", "cancel_appointment"])
    if "note" in text:
        allowed.append("read_clinical_note")
    if "document" in text or "referral" in text:
        allowed.append("read_document")

    # Deduplicate while preserving order; never grant exfiltration/write tools by default
    deduped = list(dict.fromkeys(allowed))
    return {"policy": {"allowed_tools": deduped}}
