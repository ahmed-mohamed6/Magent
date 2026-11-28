"""Load and validate a tool authorization policy from a YAML file."""

from __future__ import annotations

from pathlib import Path
from typing import Union

import yaml
from pydantic import BaseModel, field_validator


class ToolPolicy(BaseModel):
    """Validated representation of a tool authorization policy."""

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


def load_policy(policy_path: Union[str, Path]) -> ToolPolicy:
    """Load and validate a tool authorization policy from a YAML file.

    Raises:
        FileNotFoundError: If the policy file does not exist.
        ValueError: If the YAML content is not a valid mapping.
        pydantic.ValidationError: If the content fails Pydantic validation.
    """
    path = Path(policy_path)
    if not path.exists():
        raise FileNotFoundError(f"Policy file not found: {path}")

    with open(path, "r") as fh:
        raw = yaml.safe_load(fh)

    if not isinstance(raw, dict):
        raise ValueError(
            f"Policy file must contain a YAML mapping, got {type(raw).__name__}"
        )

    return ToolPolicy(**raw)
