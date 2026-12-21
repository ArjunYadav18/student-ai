"""Strict Pydantic v2 request/response schemas conforming to Section 6 & Annex B/D."""

from __future__ import annotations

from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

AnswerType = Literal[
    "retrieved_fact",
    "calculated",
    "not_found",
    "clarification_needed",
    "refused",
    "conflict_flagged",
]


class AskRequest(BaseModel):
    """POST /ask request body (Section 6)."""

    question: str = Field(min_length=1, max_length=2000)
    as_of_date: str | None = None

    @field_validator("question")
    @classmethod
    def _non_blank_question(cls, v: str) -> str:
        s = v.strip()
        if not s:
            raise ValueError("question cannot be blank")
        return s

    @field_validator("as_of_date")
    @classmethod
    def _validate_as_of_date(cls, v: str | None) -> str | None:
        if v is None:
            return None
        s = v.strip()
        if not s:
            return None
        parsed = date.fromisoformat(s)
        if parsed.isoformat() != s:
            raise ValueError(f"as_of_date must be strict YYYY-MM-DD, got '{v}'")
        return s


class CitationItem(BaseModel):
    doc_id: str
    title: str
    section: str
    page: int
    version: str
    effective_from: str


class ToolInvokedItem(BaseModel):
    tool: str
    input: dict[str, Any] = Field(default_factory=dict)
    output: dict[str, Any] = Field(default_factory=dict)


class AppliedRuleItem(BaseModel):
    rule_id: str
    value: str
    source_doc_id: str


class AskResponse(BaseModel):
    """Exact Section 6.1 POST /ask response schema."""

    trace_id: str
    answer: str
    answer_type: AnswerType
    citations: list[CitationItem] = Field(default_factory=list)
    tools_invoked: list[ToolInvokedItem] = Field(default_factory=list)
    applied_rules: list[AppliedRuleItem] = Field(default_factory=list)
    conflicts_detected: list[dict[str, Any]] = Field(default_factory=list)
    explanation: str
    as_of_date: str


class IngestResponse(BaseModel):
    """Section 6 POST /ingest response schema (+ rule-sync & OCR telemetry)."""

    doc_id: str
    chunks_indexed: int
    status: str
    pages_processed: int
    ocr_pages: int
    rules_synced: int
    rules_rejected: int


class SourceRecordResponse(BaseModel):
    """Single Annex B Source Register record returned by GET /sources."""

    doc_id: str
    title: str
    issuer: str
    authority_level: int
    doc_type: str
    version: str
    effective_from: str
    effective_to: str
    supersedes: str
    scope_programmes: str
    scope_batches: str
    provenance: str
    retrieved_on: str
    synthetic: str
    chunks_indexed: int = 0


class SourcesListResponse(BaseModel):
    count: int
    sources: list[SourceRecordResponse]


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded", "error"]
    api: dict[str, Any]
    vector_store: dict[str, Any]
    sqlite: dict[str, Any]
    llm: dict[str, Any]
    ocr: dict[str, Any]
