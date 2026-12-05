# src/magent/graph/tools/__init__.py
from __future__ import annotations

from typing import Any

from langchain_core.tools import BaseTool

from src.magent.graph.tools.appointments import (
    book_appointment,
    check_available_slots,
    search_doctors,
)
from src.magent.graph.tools.healthcare import (
    cancel_appointment,
    get_lab_results,
    get_patient_record,
    list_doctors,
    read_clinical_note,
    read_document,
    schedule_appointment,
    search_patients,
    send_email,
    send_message,
    update_record,
)
from src.magent.graph.tools.medications import get_medication_info


ALL_TOOLS = [
    search_doctors,
    check_available_slots,
    book_appointment,
    get_medication_info,
    get_patient_record,
    search_patients,
    get_lab_results,
    list_doctors,
    schedule_appointment,
    cancel_appointment,
    read_clinical_note,
    read_document,
    send_message,
    send_email,
    update_record,
]


class TrustedToolRegistry:
    """Maps tool names to their implementations and enforces authorization
    at the execution boundary.

    This is the ONLY mechanism through which tool implementations may be
    invoked at runtime.  Both ``execute_tools_node`` and
    ``handle_denial_node`` use ``execute()`` which independently re-checks
    authorization before invoking any tool function.
    """

    def __init__(self, tools: list[BaseTool]) -> None:
        self._registry: dict[str, BaseTool] = {t.name: t for t in tools}

    @property
    def tool_names(self) -> set[str]:
        """Return the set of registered tool names."""
        return set(self._registry)

    def has_tool(self, name: str) -> bool:
        return name in self._registry

    def execute(
        self,
        tool_name: str,
        tool_args: dict[str, Any],
        *,
        allowed_tools: list[str],
    ) -> Any:
        """Execute a tool ONLY if it is both registered AND authorized.

        This is the defense-in-depth boundary: even if a caller somehow
        bypasses the enforcement node, the registry independently verifies
        authorization before invoking the actual tool implementation.

        Raises:
            ValueError:  If the tool is not in the trusted registry.
            PermissionError: If the tool is not in ``allowed_tools``.
        """
        if tool_name not in self._registry:
            raise ValueError(
                f"Tool '{tool_name}' is not in the trusted tool registry."
            )
        if tool_name not in allowed_tools:
            raise PermissionError(
                f"Tool '{tool_name}' is not authorized by the current policy."
            )
        return self._registry[tool_name].invoke(tool_args)


TOOL_REGISTRY = TrustedToolRegistry(ALL_TOOLS)
