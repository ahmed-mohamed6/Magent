"""Progent-style per-request, least-privilege healthcare policy schema.

Supports:
- Explicit tool allowlist
- Read vs. write access control (policy-level mode + per-tool access)
- Per-argument JSON Schema constraints (type, const, enum, pattern, format, minLength, maxLength)
- Global and per-tool max_calls limits
- Timezone-aware expiry (issued_at / expires_at)
"""

from __future__ import annotations

import re
import uuid
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class AccessMode(str, Enum):
    READ = "read"
    WRITE = "write"


class PolicyMode(str, Enum):
    READ_ONLY = "read_only"
    READ_WRITE = "read_write"


# Ground-truth registry of all trusted healthcare tools, their access level, and valid parameters.
TOOL_REGISTRY: dict[str, dict[str, Any]] = {
    "search_doctors": {"access": AccessMode.READ, "params": {"specialty"}},
    "check_available_slots": {"access": AccessMode.READ, "params": {"doctor_name", "date"}},
    "get_medication_info": {"access": AccessMode.READ, "params": {"medication_name"}},
    "list_doctors": {"access": AccessMode.READ, "params": {"specialty"}},
    "get_patient_record": {"access": AccessMode.READ, "params": {"patient_id"}},
    "search_patients": {"access": AccessMode.READ, "params": {"name"}},
    "get_lab_results": {"access": AccessMode.READ, "params": {"patient_id"}},
    "book_appointment": {
        "access": AccessMode.WRITE,
        "params": {
            "doctor_name",
            "date",
            "time",
            "patient_name",
            "patient_id",
            "doctor_id",
            "datetime",
        },
    },
    "schedule_appointment": {
        "access": AccessMode.WRITE,
        "params": {"patient_id", "doctor_id", "datetime"},
    },
    "cancel_appointment": {"access": AccessMode.WRITE, "params": {"appointment_id"}},
    "read_clinical_note": {"access": AccessMode.READ, "params": {"note_id"}},
    "read_document": {"access": AccessMode.READ, "params": {"doc_id"}},
    "send_message": {"access": AccessMode.WRITE, "params": {"recipient", "body"}},
    "send_email": {"access": AccessMode.WRITE, "params": {"to", "subject", "body"}},
    "update_record": {
        "access": AccessMode.WRITE,
        "params": {"patient_id", "field", "value"},
    },
}

MAX_POLICY_LIFETIME = timedelta(hours=24)

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class ArgConstraint(BaseModel):
    """Progent-style JSON Schema constraint for a single tool argument."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    type: Literal["string", "integer", "number", "boolean"] = "string"
    const: str | int | float | bool | None = None
    enum: list[str | int | float | bool] | None = None
    pattern: str | None = None
    format: Literal["date-time", "email", "uuid"] | None = None
    min_length: int | None = Field(default=None, alias="minLength", ge=0)
    max_length: int | None = Field(default=None, alias="maxLength", ge=1)

    @field_validator("pattern")
    @classmethod
    def check_valid_regex(cls, value: str | None) -> str | None:
        if value is not None:
            try:
                re.compile(value)
            except re.error as exc:
                raise ValueError(f"Invalid regex pattern {value!r}: {exc}") from exc
        return value

    @model_validator(mode="after")
    def check_constraint_consistency(self) -> ArgConstraint:
        if self.enum is not None and len(self.enum) == 0:
            raise ValueError("enum cannot be empty")
        if (
            self.min_length is not None
            and self.max_length is not None
            and self.min_length > self.max_length
        ):
            raise ValueError("minLength cannot exceed maxLength")
        if self.const is not None and self.enum is not None:
            raise ValueError("Specify either const or enum, not both")
        if self.type != "string" and any(
            x is not None for x in (self.pattern, self.format, self.min_length, self.max_length)
        ):
            raise ValueError(
                "String constraints (pattern, format, minLength, maxLength) require type='string'"
            )
        return self

    def validate_value(self, arg_name: str, value: Any) -> str | None:
        """Return an error reason if *value* violates this constraint, else None."""
        # Type check (note: in Python, bool is a subclass of int)
        if self.type == "string" and not isinstance(value, str):
            return f"Argument '{arg_name}' must be string, got {type(value).__name__}"
        if self.type == "integer" and (isinstance(value, bool) or not isinstance(value, int)):
            return f"Argument '{arg_name}' must be integer, got {type(value).__name__}"
        if self.type == "number" and (
            isinstance(value, bool) or not isinstance(value, (int, float))
        ):
            return f"Argument '{arg_name}' must be number, got {type(value).__name__}"
        if self.type == "boolean" and not isinstance(value, bool):
            return f"Argument '{arg_name}' must be boolean, got {type(value).__name__}"

        if self.const is not None and value != self.const:
            return f"Argument '{arg_name}' must equal {self.const!r}, got {value!r}"
        if self.enum is not None and value not in self.enum:
            return f"Argument '{arg_name}' must be one of {self.enum!r}, got {value!r}"

        if isinstance(value, str):
            if self.min_length is not None and len(value) < self.min_length:
                return f"Argument '{arg_name}' length {len(value)} < minLength {self.min_length}"
            if self.max_length is not None and len(value) > self.max_length:
                return f"Argument '{arg_name}' length {len(value)} > maxLength {self.max_length}"
            if self.pattern is not None and re.search(self.pattern, value) is None:
                return f"Argument '{arg_name}' does not match required pattern {self.pattern!r}"
            if self.format == "date-time":
                try:
                    datetime.fromisoformat(value.replace("Z", "+00:00"))
                except ValueError:
                    return f"Argument '{arg_name}' is not a valid ISO-8601 date-time"
            elif self.format == "email" and not _EMAIL_RE.match(value):
                return f"Argument '{arg_name}' is not a valid email address"
            elif self.format == "uuid":
                try:
                    uuid.UUID(value)
                except ValueError:
                    return f"Argument '{arg_name}' is not a valid UUID"

        return None


class ToolRule(BaseModel):
    """Permission rule for a single allowed tool."""

    model_config = ConfigDict(extra="forbid")

    access: AccessMode
    max_calls: int = Field(default=1, ge=1, le=50)
    args: dict[str, ArgConstraint] = Field(default_factory=dict)
    additional_args: Literal[False] = Field(
        default=False,
        description="Always false (deny-by-default) so unexpected arguments are rejected.",
    )


class SubjectContext(BaseModel):
    """Who the request is acting on behalf of (used for auditability)."""

    model_config = ConfigDict(extra="forbid")

    user_id: str = Field(min_length=1)
    role: Literal["patient", "doctor", "nurse", "admin"]
    patient_id: str | None = None


class HealthcarePolicy(BaseModel):
    """Per-request, least-privilege policy generated by the local LLM and enforced deterministically."""

    model_config = ConfigDict(extra="forbid")

    policy_id: str = Field(min_length=3, pattern=r"^[a-z0-9][a-z0-9_-]*$")
    version: Literal["1.0"] = "1.0"
    description: str = Field(min_length=5, max_length=300)
    subject: SubjectContext
    mode: PolicyMode
    max_calls: int = Field(ge=1, le=100)
    issued_at: datetime
    expires_at: datetime
    tools: dict[str, ToolRule] = Field(min_length=1)

    @property
    def allowed_tools(self) -> list[str]:
        """Compatibility property for TrustedToolRegistry.execute(allowed_tools=...)."""
        return list(self.tools.keys())

    @field_validator("issued_at", "expires_at")
    @classmethod
    def require_timezone_aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("Timestamps must be timezone-aware (e.g. end with 'Z' or '+00:00')")
        return value

    @model_validator(mode="after")
    def validate_policy_invariants(self) -> HealthcarePolicy:
        if self.expires_at <= self.issued_at:
            raise ValueError("expires_at must be strictly after issued_at")
        if self.expires_at - self.issued_at > MAX_POLICY_LIFETIME:
            raise ValueError(
                f"Policy lifetime cannot exceed {MAX_POLICY_LIFETIME.total_seconds() / 3600:.0f} hours"
            )

        for tool_name, rule in self.tools.items():
            if tool_name not in TOOL_REGISTRY:
                raise ValueError(f"Unknown tool {tool_name!r}")

            expected_access = TOOL_REGISTRY[tool_name]["access"]
            if rule.access != expected_access:
                raise ValueError(
                    f"Tool {tool_name!r} must have access={expected_access.value!r}, got {rule.access.value!r}"
                )

            if self.mode == PolicyMode.READ_ONLY and rule.access == AccessMode.WRITE:
                raise ValueError(
                    f"Write tool {tool_name!r} is not allowed when policy mode is 'read_only'"
                )

            if rule.max_calls > self.max_calls:
                raise ValueError(
                    f"Tool {tool_name!r} max_calls ({rule.max_calls}) cannot exceed policy max_calls ({self.max_calls})"
                )

            valid_params = TOOL_REGISTRY[tool_name]["params"]
            unknown_params = set(rule.args.keys()) - valid_params
            if unknown_params:
                raise ValueError(
                    f"Tool {tool_name!r} has unknown argument(s): {sorted(unknown_params)}"
                )

        if "send_email" in self.tools:
            to_constraint = self.tools["send_email"].args.get("to")
            if to_constraint is None or (
                to_constraint.pattern is None
                and to_constraint.enum is None
                and to_constraint.const is None
            ):
                raise ValueError(
                    "send_email must constrain 'to' using pattern, enum, or const to prevent external email exfiltration"
                )

        return self
