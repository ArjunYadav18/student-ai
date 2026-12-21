"""Strict Pydantic v2 structured output models for LLM planning and grounded synthesis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Generic, Literal, TypeVar

from pydantic import BaseModel, Field

T = TypeVar("T", bound=BaseModel)

QuestionCategory = Literal[
    "policy_fact",
    "procedure",
    "personal_data",
    "personal_eligibility",
    "multi_step_what_if",
    "not_answerable",
    "ambiguous",
]


class ToolPlanCall(BaseModel):
    """Single LLM-selected deterministic tool call (student_id is NEVER an allowed arg)."""

    tool: str = Field(min_length=1)
    args: dict[str, Any] = Field(default_factory=dict)


class QueryPlan(BaseModel):
    """Structured plan emitted by the Intent & Plan node."""

    question_category: QuestionCategory
    needs_retrieval: bool = True
    retrieval_query: str = ""
    tool_calls: list[ToolPlanCall] = Field(default_factory=list)
    clarification_question: str = ""


class GroundedSynthesis(BaseModel):
    """Structured grounded answer emitted by the Synthesis node."""

    answer: str = Field(min_length=1)
    explanation: str = ""
    cited_doc_ids: list[str] = Field(default_factory=list)
    evidence_sufficient: bool = True
    partial_evidence_note: str = ""


@dataclass
class LLMCallResult(Generic[T]):
    """Telemetry-enriched result of a structured LLM call."""

    parsed: T
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: int = 0
    attempts: int = 1
    used_fallback: bool = False
