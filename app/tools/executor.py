"""Server-bound secure tool dispatcher enforcing R5 and R7 across all tool invocations.

Defense-in-depth guarantee:
- Rejects any caller/LLM attempt to inject a foreign `student_id` argument.
- Always injects the server-bound `RequestContext` (`X-Student-Id` + `as_of_date`).
- Unknown tool names return structured errors without executing arbitrary code.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from app.config import get_settings
from app.security.context import RequestContext
from app.security.guardrails import GENERIC_CROSS_STUDENT_REFUSAL
from app.tools import academic_tools
from app.tools.models import ToolExecutionResult

TOOL_REGISTRY: dict[str, Callable[..., ToolExecutionResult]] = {
    "get_student_profile": academic_tools.get_student_profile,
    "list_student_courses": academic_tools.list_student_courses,
    "get_attendance": academic_tools.get_attendance,
    "get_exam_results": academic_tools.get_exam_results,
    "get_applicable_rule": academic_tools.get_applicable_rule,
    "check_exam_eligibility": academic_tools.check_exam_eligibility,
    "check_supplementary_or_makeup_eligibility": academic_tools.check_supplementary_or_makeup_eligibility,
    "check_program_eligibility": academic_tools.check_program_eligibility,
    "calculate_attendance_needed": academic_tools.calculate_attendance_needed,
    "simulate_what_if": academic_tools.simulate_what_if,
}

# Allowed LLM-selectable arguments per tool (student_id is NEVER permitted!)
ALLOWED_TOOL_ARGS: dict[str, set[str]] = {
    "get_student_profile": set(),
    "list_student_courses": {"query_term"},
    "get_attendance": {"course_query", "course_code"},
    "get_exam_results": {"course_query", "course_code", "exam_type"},
    "get_applicable_rule": {"parameter"},
    "check_exam_eligibility": {"course_query", "course_code"},
    "check_supplementary_or_makeup_eligibility": {"course_query", "course_code", "mode"},
    "check_program_eligibility": {"target"},
    "calculate_attendance_needed": {"course_query", "course_code"},
    "simulate_what_if": {
        "scenario_type",
        "course_query",
        "course_code",
        "pass_courses",
        "add_attended_classes",
        "hypothetical_cgpa",
        "target",
    },
}


class SecureToolExecutor:
    """Dispatches deterministic tools strictly scoped to server-bound RequestContext."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else get_settings().sqlite_path

    def execute(
        self,
        tool_name: str,
        raw_args: dict[str, Any] | None,
        ctx: RequestContext,
    ) -> ToolExecutionResult:
        args = dict(raw_args or {})

        # Hard defense-in-depth: block ANY attempt to supply a different student_id via tool args
        if "student_id" in args:
            supplied = str(args["student_id"]).strip().upper()
            if not ctx.student_id or supplied != ctx.student_id.upper():
                return ToolExecutionResult(
                    tool=tool_name,
                    input={"rejected_arg": "student_id"},
                    output={"error": GENERIC_CROSS_STUDENT_REFUSAL},
                    status="refused",
                    ms=0,
                )
            args.pop("student_id", None)

        fn = TOOL_REGISTRY.get(tool_name)
        if fn is None:
            return ToolExecutionResult(
                tool=tool_name,
                input=args,
                output={"error": f"Unknown tool '{tool_name}'"},
                status="error",
                ms=0,
            )

        allowed = ALLOWED_TOOL_ARGS[tool_name]
        filtered = {k: v for k, v in args.items() if k in allowed and v is not None}

        # Normalize `course_code` alias -> `course_query`
        if "course_code" in filtered and "course_query" not in filtered:
            filtered["course_query"] = filtered.pop("course_code")
        elif "course_code" in filtered:
            filtered.pop("course_code")

        return fn(ctx, db_path=self.db_path, **filtered)
