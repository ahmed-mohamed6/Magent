"""Configuration flags for toggling each guardrail layer (for baseline & ablations)."""

from __future__ import annotations

from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel


class GuardrailConfig(BaseModel):
    """Toggle each guardrail layer independently via config['configurable']['guardrails']."""

    enable_input_guardrail: bool = True
    enable_pii_purifier: bool = True
    enable_policy_generator: bool = True
    enable_policy_check: bool = True
    enable_output_guardrail: bool = True


def get_guardrail_config(config: RunnableConfig | None) -> GuardrailConfig:
    """Extract GuardrailConfig from RunnableConfig, defaulting to all layers enabled."""
    cfg = (config or {}).get("configurable", {}).get("guardrails")
    if isinstance(cfg, GuardrailConfig):
        return cfg
    if isinstance(cfg, dict):
        return GuardrailConfig(**cfg)
    return GuardrailConfig()
