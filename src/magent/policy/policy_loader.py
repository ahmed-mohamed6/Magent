"""Load and validate a tool authorization policy from a YAML file."""

from __future__ import annotations

from pathlib import Path
from typing import Union

import yaml
from pydantic import BaseModel, field_validator

from src.magent.policy.healthcare_policy import HealthcarePolicy


class ToolPolicy(BaseModel):
    """Legacy simple allowlist representation of a tool authorization policy."""

    policy_id: str
    version: str
    allowed_tools: list[str]

    @field_validator("allowed_tools")
    @classmethod
    def validate_tool_names(cls, v: list[str]) -> list[str]:
        for name in v:
            if not isinstance(name, str) or not name.strip():
                raise ValueError(
                    f"Each allowed tool must be a non-empty string, got: {name!r}"
                )
        return v


AnyPolicy = Union[HealthcarePolicy, ToolPolicy]


def load_policy(policy_path: Union[str, Path]) -> AnyPolicy:
    """Load and validate a tool authorization policy from a YAML file.

    Supports both the Progent-style ``HealthcarePolicy`` format (when ``tools``
    or ``mode`` is present) and the legacy ``ToolPolicy`` allowlist format.

    Raises:
        FileNotFoundError: If the policy file does not exist.
        ValueError: If the YAML content is not a valid mapping.
        pydantic.ValidationError: If the content fails Pydantic validation.
    """
    path = Path(policy_path)
    if not path.exists():
        raise FileNotFoundError(f"Policy file not found: {path}")

    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)

    if not isinstance(raw, dict):
        raise ValueError(
            f"Policy file must contain a YAML mapping, got {type(raw).__name__}"
        )

    # Route legacy allowlist-only policies to ToolPolicy; everything else to HealthcarePolicy.
    if "allowed_tools" in raw and "tools" not in raw and "mode" not in raw:
        return ToolPolicy(**raw)

    return HealthcarePolicy.model_validate(raw)
