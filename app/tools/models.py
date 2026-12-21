"""Structured result model for deterministic tool invocations (Section 6.1 & Annex D compatible)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from app.audit.store import AuditToolEntry
from app.security.guardrails import sanitize_for_logging

ToolStatus = Literal["ok", "not_found", "clarification_needed", "conflict_flagged", "refused", "error"]


@dataclass
class ToolExecutionResult:
    """Authoritative result of one deterministic tool call."""

    tool: str
    input: dict[str, Any]
    output: dict[str, Any]
    status: ToolStatus = "ok"
    ms: int = 0
    applied_rules: list[dict[str, Any]] = field(default_factory=list)
    citations: list[dict[str, Any]] = field(default_factory=list)
    conflicts_detected: list[dict[str, Any]] = field(default_factory=list)
    upcoming_changes: list[dict[str, Any]] = field(default_factory=list)
    precedence_notes: list[str] = field(default_factory=list)

    def to_api_entry(self) -> dict[str, Any]:
        """Return Section 6.1 `tools_invoked` entry."""
        return {
            "tool": self.tool,
            "input": sanitize_for_logging(self.input),
            "output": sanitize_for_logging(self.output),
        }

    def to_audit_entry(self) -> AuditToolEntry:
        """Return Annex D / R10 `AuditToolEntry`."""
        return AuditToolEntry(
            tool=self.tool,
            input=sanitize_for_logging(self.input),
            output=sanitize_for_logging(self.output),
            status=self.status,
            ms=self.ms,
        )
