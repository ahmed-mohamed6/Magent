"""Deterministic policy loader and validator that rejects malformed YAML policies."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import ValidationError

from policy_design.models import HealthcarePolicy


class PolicyValidationError(ValueError):
    """Raised when a YAML policy fails syntax, schema, or security invariant checks."""


def load_and_validate_policy(yaml_text: str) -> HealthcarePolicy:
    """Parse YAML text and validate it against the HealthcarePolicy model.

    Raises PolicyValidationError if the YAML is malformed, not a mapping,
    or violates any schema or security invariant.
    """
    try:
        raw = yaml.safe_load(yaml_text)
    except yaml.YAMLError as exc:
        raise PolicyValidationError(f"Malformed YAML syntax: {exc}") from exc

    if not isinstance(raw, dict):
        raise PolicyValidationError("Policy YAML root must be a key-value mapping")

    try:
        return HealthcarePolicy.model_validate(raw)
    except ValidationError as exc:
        raise PolicyValidationError(f"Invalid policy:\n{exc}") from exc


def load_policy_file(path: str | Path) -> HealthcarePolicy:
    """Read a YAML file from disk and validate it."""
    text = Path(path).read_text(encoding="utf-8")
    return load_and_validate_policy(text)
