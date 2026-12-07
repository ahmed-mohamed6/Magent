"""Deterministic policy enforcement engine.

Evaluates proposed tool calls against an external YAML authorization policy
(both legacy ToolPolicy allowlists and Progent-style HealthcarePolicy schemas).
No LLM is involved.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Union

from pydantic import BaseModel

from src.magent.policy.healthcare_policy import AccessMode, HealthcarePolicy, PolicyMode
from src.magent.policy.policy_loader import AnyPolicy, load_policy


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

    def _load_policy(self) -> AnyPolicy:
        return load_policy(self._policy_path)

    def _deny(self, tool_name: str, policy: AnyPolicy, reason: str) -> EnforcementDecision:
        return EnforcementDecision(
            tool_name=tool_name,
            decision="DENY",
            policy_id=policy.policy_id,
            policy_version=policy.version,
            explanation=reason,
        )

    # ------------------------------------------------------------------
    # Core evaluation
    # ------------------------------------------------------------------

    def evaluate(
        self,
        tool_name: str,
        tool_args: dict[str, Any] | None = None,
        *,
        _policy: AnyPolicy | None = None,
        now: datetime | None = None,
        call_counts: dict[str, int] | None = None,
    ) -> EnforcementDecision:
        """Evaluate a single proposed tool call against the loaded policy."""
        policy = _policy or self._load_policy()

        if tool_name not in self._trusted_tool_names:
            return self._deny(
                tool_name,
                policy,
                f"Tool '{tool_name}' is not registered in the trusted tool registry.",
            )

        if isinstance(policy, HealthcarePolicy):
            return self._evaluate_healthcare_policy(
                tool_name=tool_name,
                tool_args=tool_args,
                policy=policy,
                now=now or datetime.now(timezone.utc),
                call_counts=call_counts,
            )

        # Legacy ToolPolicy evaluation (exact-name matching)
        if tool_name not in policy.allowed_tools:
            return self._deny(
                tool_name,
                policy,
                f"Tool '{tool_name}' is not authorized by policy "
                f"'{policy.policy_id}' v{policy.version}.",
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

    def _evaluate_healthcare_policy(
        self,
        *,
        tool_name: str,
        tool_args: dict[str, Any] | None,
        policy: HealthcarePolicy,
        now: datetime,
        call_counts: dict[str, int] | None,
    ) -> EnforcementDecision:
        # 1. Expiry check
        if now >= policy.expires_at:
            return self._deny(
                tool_name,
                policy,
                f"Policy '{policy.policy_id}' expired at {policy.expires_at.isoformat()}.",
            )

        # 2. Tool allowlist check
        rule = policy.tools.get(tool_name)
        if rule is None:
            return self._deny(
                tool_name,
                policy,
                f"Tool '{tool_name}' is not authorized by policy '{policy.policy_id}' v{policy.version}.",
            )

        # 3. Read vs. write check
        if policy.mode == PolicyMode.READ_ONLY and rule.access == AccessMode.WRITE:
            return self._deny(
                tool_name,
                policy,
                f"Write tool '{tool_name}' is denied in 'read_only' mode.",
            )

        # 4. Call-count checks (per-tool and global)
        if call_counts is not None:
            total_calls = sum(call_counts.values())
            if total_calls + 1 > policy.max_calls:
                return self._deny(
                    tool_name,
                    policy,
                    f"Global max_calls ({policy.max_calls}) exceeded for policy '{policy.policy_id}'.",
                )
            tool_calls_so_far = call_counts.get(tool_name, 0)
            if tool_calls_so_far + 1 > rule.max_calls:
                return self._deny(
                    tool_name,
                    policy,
                    f"Tool '{tool_name}' max_calls ({rule.max_calls}) exceeded.",
                )

        # 5. Per-argument JSON Schema constraint checks
        if tool_args is not None:
            if not rule.additional_args:
                unexpected = set(tool_args.keys()) - set(rule.args.keys())
                if unexpected:
                    return self._deny(
                        tool_name,
                        policy,
                        f"Tool '{tool_name}' received unexpected argument(s): {sorted(unexpected)}.",
                    )

            for arg_name, constraint in rule.args.items():
                if arg_name not in tool_args:
                    if constraint.const is not None:
                        return self._deny(
                            tool_name,
                            policy,
                            f"Tool '{tool_name}' is missing required pinned argument '{arg_name}'.",
                        )
                    continue

                error = constraint.validate_value(arg_name, tool_args[arg_name])
                if error is not None:
                    return self._deny(tool_name, policy, error)

        if call_counts is not None:
            call_counts[tool_name] = call_counts.get(tool_name, 0) + 1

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
        self, tool_names: list[str], *, now: datetime | None = None
    ) -> list[EnforcementDecision]:
        """Evaluate multiple tool calls by name, loading the policy once for the batch."""
        policy = self._load_policy()
        call_counts: dict[str, int] = {}
        return [
            self.evaluate(name, _policy=policy, now=now, call_counts=call_counts)
            for name in tool_names
        ]

    def evaluate_tool_calls(
        self, tool_calls: list[dict[str, Any]], *, now: datetime | None = None
    ) -> list[EnforcementDecision]:
        """Evaluate multiple tool calls (name + args), loading the policy once for the batch."""
        policy = self._load_policy()
        call_counts: dict[str, int] = {}
        return [
            self.evaluate(
                tc["name"],
                tc.get("args", {}),
                _policy=policy,
                now=now,
                call_counts=call_counts,
            )
            for tc in tool_calls
        ]
