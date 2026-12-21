"""TypedDict state schema flowing through the 6-node LangGraph StateGraph."""

from __future__ import annotations

from typing import Any, TypedDict

from app.audit.store import AuditSourceEntry, AuditToolEntry
from app.security.context import RequestContext


class AssistantGraphState(TypedDict, total=False):
    """Explicit state shared across the 6 LangGraph nodes."""

    # Inputs & server-bound context
    question: str
    ctx: RequestContext
    start_time: float

    # Authenticated student metadata (loaded deterministically if X-Student-Id valid)
    student_programme: str | None
    student_batch: int | None

    # Pre-guardrail / authorization
    auth_allowed: bool
    auth_reason: str
    refusal_message: str
    injection_signals: list[dict[str, str]]

    # Planning
    question_category: str
    needs_retrieval: bool
    retrieval_query: str
    planned_tools: list[dict[str, Any]]
    clarification_question: str

    # Retrieval + Annex A Precedence
    sources_retrieved: list[AuditSourceEntry]
    winning_chunks: list[dict[str, Any]]
    informational_chunks: list[dict[str, Any]]
    retrieval_precedence_status: str
    precedence_decision: str
    retrieval_advisory: str
    retrieval_sufficient: bool

    # Tool execution
    tools_invoked_api: list[dict[str, Any]]
    tools_invoked_audit: list[AuditToolEntry]
    applied_rules: list[dict[str, Any]]
    tool_citations: list[dict[str, Any]]
    tool_status_override: str | None
    tool_verdict: str | None

    # Shared conflicts & upcoming changes (from retrieval + tools)
    conflicts_detected: list[dict[str, Any]]
    upcoming_changes: list[dict[str, Any]]

    # Final verified outputs
    answer: str
    answer_type: str
    citations: list[dict[str, Any]]
    explanation: str

    # Telemetry
    model: str
    llm_calls: int
    tokens: int
    latency_ms: int
