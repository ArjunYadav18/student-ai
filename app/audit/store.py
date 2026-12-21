"""R10 & Annex D AuditRecord contract and SQLite persistence repository.

Guarantees:
- Captures every field mandated by R10 and Annex D (`trace_id`, `timestamp`, `student_id`,
  `as_of_date`, `question_category`, `sources_retrieved`, `precedence_decision`, `tools_invoked`
  with inputs/outputs/status/ms, `applied_rules`, `conflicts_detected`, `answer_type`, `model`,
  `llm_calls`, `tokens`, `latency_ms`).
- Strictly forbids storing chain-of-thought (`extra="forbid"`).
- Sanitizes unnecessary PII before persistence.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.config import get_settings
from app.db.database import db_session, init_db
from app.security.guardrails import sanitize_for_logging

AnswerType = Literal[
    "retrieved_fact",
    "calculated",
    "not_found",
    "clarification_needed",
    "refused",
    "conflict_flagged",
]


class AuditSourceEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    doc_id: str
    section: str = ""
    page: int | None = None
    score: float = 0.0


class AuditToolEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tool: str
    input: dict[str, Any] = Field(default_factory=dict)
    output: dict[str, Any] = Field(default_factory=dict)
    status: str = "ok"
    ms: int = Field(default=0, ge=0)


class AuditRecord(BaseModel):
    """Complete Annex D + R10 audit record (no chain-of-thought permitted)."""

    model_config = ConfigDict(extra="forbid")

    trace_id: str = Field(min_length=1)
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    student_id: str | None = None
    as_of_date: str
    question_category: str = Field(min_length=1)
    sources_retrieved: list[AuditSourceEntry] = Field(default_factory=list)
    precedence_decision: str = ""
    tools_invoked: list[AuditToolEntry] = Field(default_factory=list)
    applied_rules: list[dict[str, Any]] = Field(default_factory=list)
    conflicts_detected: list[dict[str, Any]] = Field(default_factory=list)
    answer_type: AnswerType
    model: str = Field(min_length=1)
    llm_calls: int = Field(default=0, ge=0)
    tokens: int = Field(default=0, ge=0)
    latency_ms: int = Field(default=0, ge=0)


class AuditRepository:
    """SQLite persistence layer for R10 audit records powering GET /audit/{trace_id}."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else get_settings().sqlite_path
        init_db(self.db_path)

    def save(self, record: AuditRecord) -> AuditRecord:
        sanitized_tools = [
            AuditToolEntry(
                tool=t.tool,
                input=sanitize_for_logging(t.input),
                output=sanitize_for_logging(t.output),
                status=t.status,
                ms=t.ms,
            )
            for t in record.tools_invoked
        ]
        clean = record.model_copy(update={"tools_invoked": sanitized_tools})

        with db_session(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO audit_logs (
                    trace_id, timestamp, student_id, as_of_date, question_category,
                    sources_retrieved_json, precedence_decision, tools_invoked_json,
                    applied_rules_json, conflicts_detected_json, answer_type,
                    model, llm_calls, tokens, latency_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(trace_id) DO UPDATE SET
                    timestamp = excluded.timestamp,
                    student_id = excluded.student_id,
                    as_of_date = excluded.as_of_date,
                    question_category = excluded.question_category,
                    sources_retrieved_json = excluded.sources_retrieved_json,
                    precedence_decision = excluded.precedence_decision,
                    tools_invoked_json = excluded.tools_invoked_json,
                    applied_rules_json = excluded.applied_rules_json,
                    conflicts_detected_json = excluded.conflicts_detected_json,
                    answer_type = excluded.answer_type,
                    model = excluded.model,
                    llm_calls = excluded.llm_calls,
                    tokens = excluded.tokens,
                    latency_ms = excluded.latency_ms
                """,
                (
                    clean.trace_id,
                    clean.timestamp,
                    clean.student_id,
                    clean.as_of_date,
                    clean.question_category,
                    json.dumps([s.model_dump() for s in clean.sources_retrieved]),
                    clean.precedence_decision,
                    json.dumps([t.model_dump() for t in clean.tools_invoked]),
                    json.dumps(clean.applied_rules),
                    json.dumps(clean.conflicts_detected),
                    clean.answer_type,
                    clean.model,
                    clean.llm_calls,
                    clean.tokens,
                    clean.latency_ms,
                ),
            )
        return clean

    def get(self, trace_id: str) -> AuditRecord | None:
        with db_session(self.db_path) as conn:
            row = conn.execute(
                "SELECT * FROM audit_logs WHERE trace_id = ?", (trace_id,)
            ).fetchone()
            if row is None:
                return None
            return AuditRecord(
                trace_id=row["trace_id"],
                timestamp=row["timestamp"],
                student_id=row["student_id"],
                as_of_date=row["as_of_date"],
                question_category=row["question_category"],
                sources_retrieved=[
                    AuditSourceEntry.model_validate(x)
                    for x in json.loads(row["sources_retrieved_json"])
                ],
                precedence_decision=row["precedence_decision"],
                tools_invoked=[
                    AuditToolEntry.model_validate(x)
                    for x in json.loads(row["tools_invoked_json"])
                ],
                applied_rules=json.loads(row["applied_rules_json"]),
                conflicts_detected=json.loads(row["conflicts_detected_json"]),
                answer_type=row["answer_type"],
                model=row["model"],
                llm_calls=int(row["llm_calls"]),
                tokens=int(row["tokens"]),
                latency_ms=int(row["latency_ms"]),
            )
