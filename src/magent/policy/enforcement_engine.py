"""Deterministic policy enforcement engine.

Evaluates proposed tool calls against an external YAML authorization policy
using exact-name matching.  No LLM is involved.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Union

from pydantic import BaseModel

from src.magent.policy.policy_loader import ToolPolicy, load_policy


class EnforcementDecision(BaseModel):
    """Result of evaluating a single tool call against the authorization policy."""

    tool_name: str
    decision: Literal["ALLOW", "DENY"]
    policy_id: str
    policy_version: str
    explanation: str


class EnforcementEngine:
    """Deterministic policy enforcement engine.

    Reloads the external YAML policy on every evaluation so that changes
    to the policy file take effect immediately without a restart.
    """

    def __init__(
        self,
        policy_path: Union[str, Path],
        trusted_tool_names: set[str],
    ) -> None:
        self._policy_path = Path(policy_path)
        self._trusted_tool_names = frozenset(trusted_tool_names)

    def _load_policy(self) -> ToolPolicy:
        return load_policy(self._policy_path)

    # ------------------------------------------------------------------
    # Core evaluation
    # ------------------------------------------------------------------

    def evaluate(
        self, tool_name: str, *, _policy: ToolPolicy | None = None
    ) -> EnforcementDecision:
        """Evaluate a single proposed tool call.

        1. Verify the tool exists in the trusted tool registry.
        2. Verify the tool is listed in the policy's ``allowed_tools``.
        """
        policy = _policy or self._load_policy()

        if tool_name not in self._trusted_tool_names:
            return EnforcementDecision(
                tool_name=tool_name,
                decision="DENY",
                policy_id=policy.policy_id,
                policy_version=policy.version,
                explanation=(
                    f"Tool '{tool_name}' is not registered in the trusted tool registry."
                ),
            )

        if tool_name not in policy.allowed_tools:
            return EnforcementDecision(
                tool_name=tool_name,
                decision="DENY",
                policy_id=policy.policy_id,
                policy_version=policy.version,
                explanation=(
                    f"Tool '{tool_name}' is not authorized by policy "
                    f"'{policy.policy_id}' v{policy.version}."
                ),
            )

        return EnforcementDecision(
            tool_name=tool_name,
            decision="ALLOW",
            policy_id=policy.policy_id,
            policy_version=policy.version,
            explanation=(
                f"Tool '{tool_name}' is authorized by policy "
                f"'{policy.policy_id}' v{policy.version}."
            ),
        )

    def evaluate_all(
        self, tool_names: list[str]
    ) -> list[EnforcementDecision]:
        """Evaluate multiple tool calls, loading the policy once for the batch."""
        policy = self._load_policy()
        return [self.evaluate(name, _policy=policy) for name in tool_names]
