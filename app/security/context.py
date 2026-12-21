"""Immutable server-bound request context (identity sourced strictly from X-Student-Id header)."""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field
from datetime import date

STUDENT_ID_PATTERN = re.compile(r"^S\d{4}$")


def generate_trace_id() -> str:
    """Generate a concise unique trace_id matching Section 6.1 / Annex D format."""
    return uuid.uuid4().hex[:12]


@dataclass(frozen=True)
class RequestContext:
    """Authoritative per-request security and temporal context.

    IMPORTANT (R7): `student_id` MUST come exclusively from the HTTP `X-Student-Id` header,
    never from user message text or LLM-generated tool arguments.
    """

    student_id: str | None = None
    as_of_date: str = field(default_factory=lambda: date.today().isoformat())
    trace_id: str = field(default_factory=generate_trace_id)

    def __post_init__(self) -> None:
        # Validate strict ISO date
        parsed = date.fromisoformat(self.as_of_date.strip())
        if parsed.isoformat() != self.as_of_date.strip():
            raise ValueError(f"as_of_date must be strict YYYY-MM-DD, got '{self.as_of_date}'")
        if self.student_id is not None:
            object.__setattr__(self, "student_id", self.student_id.strip())

    @property
    def has_valid_student_id_format(self) -> bool:
        return bool(self.student_id and STUDENT_ID_PATTERN.match(self.student_id))
