"""Deterministic Python academic tools (R5 & R6).

Strict Engineering Invariants:
- ZERO hardcoded academic thresholds: every policy threshold is resolved dynamically from
  SQLite `rule_registry` through the exact 5-step Annex A Precedence Engine (`resolve_rules_for_parameter`).
- ZERO LLM arithmetic or judgement: attendance percentages, required classes, marks checks,
  eligibility verdicts, and what-if simulations execute purely in deterministic Python.
- Server-bound identity ONLY: student_id comes strictly from `ctx.student_id` (`X-Student-Id` header).
- Safe handling of missing rules, missing records, unresolved conflicts (`conflict_flagged`),
  and ambiguous course references (`clarification_needed`).
"""

from __future__ import annotations

import math
import re
import sqlite3
import time
from pathlib import Path
from typing import Any

from app.db.database import get_connection
from app.precedence.engine import PolicyItem, PrecedenceResult, resolve_rules_for_parameter
from app.security.context import RequestContext
from app.tools.models import ToolExecutionResult

PDF_PAGE_RE = re.compile(r"\bPDF\s*p\.?\s*(\d+)\b", re.IGNORECASE)
GENERIC_PAGE_RE = re.compile(r"\bp\.?\s*(\d+)\b", re.IGNORECASE)


def _extract_page_number(section: str) -> int:
    m = PDF_PAGE_RE.search(section or "")
    if m:
        return int(m.group(1))
    m2 = GENERIC_PAGE_RE.search(section or "")
    if m2:
        return int(m2.group(1))
    return 1


def _policy_item_to_citation(item: PolicyItem) -> dict[str, Any]:
    return {
        "doc_id": item.doc_id,
        "title": item.title,
        "section": item.section,
        "page": item.page if item.page is not None else _extract_page_number(item.section),
        "version": item.version,
        "effective_from": item.effective_from,
    }


def _policy_item_to_applied_rule(item: PolicyItem) -> dict[str, Any]:
    op = str(item.payload.get("operator", "")).strip()
    val = str(item.payload.get("value", "")).strip()
    param = str(item.payload.get("parameter", "")).strip()
    suffix = "%" if param.endswith("_pct") else ""
    display_val = f"{op} {val}{suffix}".strip()
    return {
        "rule_id": item.item_id,
        "value": display_val,
        "source_doc_id": item.doc_id,
        "source_section": item.section,
    }


def _policy_item_to_upcoming(item: PolicyItem) -> dict[str, Any]:
    return {
        "rule_id": item.item_id,
        "doc_id": item.doc_id,
        "title": item.title,
        "effective_from": item.effective_from,
        "parameter": item.payload.get("parameter", item.topic),
        "value": item.payload.get("value", ""),
        "scope_batches": item.scope_batches,
        "synthetic": item.synthetic,
    }


def _dedup_citations(citations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[str, str, int]] = set()
    out: list[dict[str, Any]] = []
    for c in citations:
        key = (str(c["doc_id"]), str(c["section"]), int(c["page"]))
        if key not in seen:
            seen.add(key)
            out.append(c)
    return out


def _dedup_rules(rules: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for r in rules:
        rid = str(r["rule_id"])
        if rid not in seen:
            seen.add(rid)
            out.append(r)
    return out


def _load_authenticated_student(
    conn: sqlite3.Connection,
    ctx: RequestContext,
) -> dict[str, Any] | None:
    if not ctx.student_id or not ctx.has_valid_student_id_format:
        return None
    row = conn.execute(
        "SELECT * FROM students WHERE student_id = ?", (ctx.student_id,)
    ).fetchone()
    return dict(row) if row is not None else None


def _resolve_course_for_student(
    conn: sqlite3.Connection,
    student: dict[str, Any],
    course_query: str,
) -> tuple[str, list[dict[str, Any]]]:
    """Resolve a course code or course title safely, detecting missing or ambiguous queries."""
    q = (course_query or "").strip()
    if not q:
        return "ambiguous", []
    q_low = q.lower()

    # Fetch enrolled courses (attendance U results) AND programme courses
    enrolled_rows = conn.execute(
        """
        SELECT DISTINCT c.course_code, c.course_name, c.programme, c.semester, c.credits
        FROM courses c
        WHERE c.course_code IN (
            SELECT course_code FROM attendance WHERE student_id = ?
            UNION
            SELECT course_code FROM results WHERE student_id = ?
        )
        ORDER BY c.course_code
        """,
        (student["student_id"], student["student_id"]),
    ).fetchall()
    enrolled = [dict(r) for r in enrolled_rows]

    prog_rows = conn.execute(
        "SELECT course_code, course_name, programme, semester, credits FROM courses WHERE programme = ? ORDER BY course_code",
        (student["programme"],),
    ).fetchall()
    prog_courses = [dict(r) for r in prog_rows]

    # Merge unique preserving enrolled priority
    by_code: dict[str, dict[str, Any]] = {}
    for c in enrolled + prog_courses:
        by_code.setdefault(c["course_code"], c)
    all_courses = list(by_code.values())

    # 1. Exact course_code match
    for c in all_courses:
        if c["course_code"].lower() == q_low:
            return "ok", [c]

    # 2. Exact course_name match
    exact_name = [c for c in all_courses if c["course_name"].lower() == q_low]
    if len(exact_name) == 1:
        return "ok", exact_name
    if len(exact_name) > 1:
        return "ambiguous", exact_name

    # 3. Substring / token match (prefer programme/all courses; if multiple match, flag ambiguous!)
    sub_all = [
        c for c in all_courses
        if q_low in c["course_name"].lower() or q_low in c["course_code"].lower()
    ]
    if len(sub_all) == 1:
        return "ok", sub_all
    if len(sub_all) > 1:
        return "ambiguous", sub_all

    # 4. Token-overlap fallback
    q_tokens = {t for t in re.findall(r"[a-z0-9]+", q_low) if len(t) >= 2}
    if q_tokens:
        tok_matches = [
            c for c in all_courses
            if q_tokens.issubset(set(re.findall(r"[a-z0-9]+", c["course_name"].lower())))
        ]
        if len(tok_matches) == 1:
            return "ok", tok_matches
        if len(tok_matches) > 1:
            return "ambiguous", tok_matches

    return "not_found", []


def _parse_float_rule(item: PolicyItem) -> float:
    return float(str(item.payload["value"]).strip())


def _parse_int_rule(item: PolicyItem) -> int:
    return int(float(str(item.payload["value"]).strip()))


def _resolve_param_or_error(
    conn: sqlite3.Connection,
    parameter: str,
    ctx: RequestContext,
    student: dict[str, Any] | None,
) -> tuple[PolicyItem | None, PrecedenceResult]:
    prec = resolve_rules_for_parameter(
        conn,
        parameter=parameter,
        as_of_date=ctx.as_of_date,
        student_programme=student["programme"] if student else None,
        student_batch=int(student["batch_year"]) if student else None,
    )
    if prec.status == "resolved" and prec.winners:
        return prec.winners[0], prec
    return None, prec


def _collect_precedence_artifacts(prec: PrecedenceResult) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    rules = [_policy_item_to_applied_rule(w) for w in prec.winners]
    cites = [_policy_item_to_citation(w) for w in prec.winners]
    conflicts = [c.to_dict() for c in prec.conflicts_detected]
    upcoming = [_policy_item_to_upcoming(u) for u in prec.upcoming_changes]
    notes = list(prec.decision_trace)
    return rules, cites, conflicts, upcoming, notes


# ---------------------------------------------------------------------------
# Tool 1: get_student_profile
# ---------------------------------------------------------------------------
def get_student_profile(ctx: RequestContext, *, db_path: Path | str | None = None) -> ToolExecutionResult:
    t0 = time.perf_counter()
    conn = get_connection(db_path)
    try:
        student = _load_authenticated_student(conn, ctx)
        ms = int((time.perf_counter() - t0) * 1000)
        if student is None:
            return ToolExecutionResult(
                tool="get_student_profile",
                input={},
                output={"error": "Authenticated student identity required"},
                status="refused",
                ms=ms,
            )
        return ToolExecutionResult(
            tool="get_student_profile",
            input={},
            output={
                "student_id": student["student_id"],
                "programme": student["programme"],
                "batch_year": int(student["batch_year"]),
                "current_semester": int(student["current_semester"]),
                "cgpa": round(float(student["cgpa"]), 2),
                "active_backlogs": int(student["active_backlogs"]),
            },
            status="ok",
            ms=ms,
        )
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Tool 2: list_student_courses
# ---------------------------------------------------------------------------
def list_student_courses(
    ctx: RequestContext,
    *,
    query_term: str | None = None,
    db_path: Path | str | None = None,
) -> ToolExecutionResult:
    t0 = time.perf_counter()
    conn = get_connection(db_path)
    try:
        student = _load_authenticated_student(conn, ctx)
        if student is None:
            return ToolExecutionResult(
                tool="list_student_courses",
                input={"query_term": query_term} if query_term else {},
                output={"error": "Authenticated student identity required"},
                status="refused",
                ms=int((time.perf_counter() - t0) * 1000),
            )

        rows = conn.execute(
            """
            SELECT DISTINCT c.course_code, c.course_name, c.programme, c.semester, c.credits,
                   CASE WHEN a.course_code IS NOT NULL OR r.course_code IS NOT NULL THEN 1 ELSE 0 END AS enrolled
            FROM courses c
            LEFT JOIN attendance a ON a.course_code = c.course_code AND a.student_id = ?
            LEFT JOIN results r ON r.course_code = c.course_code AND r.student_id = ?
            WHERE c.programme = ? OR a.student_id IS NOT NULL OR r.student_id IS NOT NULL
            ORDER BY enrolled DESC, c.semester ASC, c.course_code ASC
            """,
            (student["student_id"], student["student_id"], student["programme"]),
        ).fetchall()
        courses = [dict(r) for r in rows]
        if query_term:
            ql = query_term.strip().lower()
            courses = [
                c for c in courses
                if ql in c["course_code"].lower() or ql in c["course_name"].lower()
            ]
        return ToolExecutionResult(
            tool="list_student_courses",
            input={"query_term": query_term} if query_term else {},
            output={"courses": courses, "count": len(courses)},
            status="ok",
            ms=int((time.perf_counter() - t0) * 1000),
        )
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Tool 3: get_attendance (dynamically computes attendance_pct; never stored)
# ---------------------------------------------------------------------------
def get_attendance(
    ctx: RequestContext,
    *,
    course_query: str | None = None,
    db_path: Path | str | None = None,
) -> ToolExecutionResult:
    t0 = time.perf_counter()
    inp = {"course_code": course_query} if course_query else {}
    conn = get_connection(db_path)
    try:
        student = _load_authenticated_student(conn, ctx)
        if student is None:
            return ToolExecutionResult(
                tool="get_attendance",
                input=inp,
                output={"error": "Authenticated student identity required"},
                status="refused",
                ms=int((time.perf_counter() - t0) * 1000),
            )

        if course_query:
            status, matches = _resolve_course_for_student(conn, student, course_query)
            if status == "ambiguous":
                return ToolExecutionResult(
                    tool="get_attendance",
                    input=inp,
                    output={
                        "message": f"Multiple courses match '{course_query}'. Please specify which course.",
                        "candidates": [
                            {"course_code": c["course_code"], "course_name": c["course_name"]}
                            for c in matches
                        ],
                    },
                    status="clarification_needed",
                    ms=int((time.perf_counter() - t0) * 1000),
                )
            if status == "not_found":
                return ToolExecutionResult(
                    tool="get_attendance",
                    input=inp,
                    output={"message": f"No course matching '{course_query}' found for your programme."},
                    status="not_found",
                    ms=int((time.perf_counter() - t0) * 1000),
                )

            course = matches[0]
            row = conn.execute(
                "SELECT classes_held, classes_attended FROM attendance WHERE student_id = ? AND course_code = ?",
                (student["student_id"], course["course_code"]),
            ).fetchone()
            if row is None:
                return ToolExecutionResult(
                    tool="get_attendance",
                    input={"course_code": course["course_code"]},
                    output={
                        "course_code": course["course_code"],
                        "course_name": course["course_name"],
                        "message": "No attendance record found for this course.",
                    },
                    status="not_found",
                    ms=int((time.perf_counter() - t0) * 1000),
                )

            held = int(row["classes_held"])
            attended = int(row["classes_attended"])
            pct = round((attended / held) * 100.0, 2)
            return ToolExecutionResult(
                tool="get_attendance",
                input={"course_code": course["course_code"]},
                output={
                    "course_code": course["course_code"],
                    "course_name": course["course_name"],
                    "classes_held": held,
                    "classes_attended": attended,
                    "attendance_pct": pct,
                },
                status="ok",
                ms=int((time.perf_counter() - t0) * 1000),
            )

        # All courses attendance for authenticated student
        rows = conn.execute(
            """
            SELECT a.course_code, c.course_name, a.classes_held, a.classes_attended
            FROM attendance a
            JOIN courses c ON a.course_code = c.course_code
            WHERE a.student_id = ?
            ORDER BY a.course_code
            """,
            (student["student_id"],),
        ).fetchall()
        records = []
        for r in rows:
            held = int(r["classes_held"])
            attended = int(r["classes_attended"])
            records.append(
                {
                    "course_code": r["course_code"],
                    "course_name": r["course_name"],
                    "classes_held": held,
                    "classes_attended": attended,
                    "attendance_pct": round((attended / held) * 100.0, 2),
                }
            )
        return ToolExecutionResult(
            tool="get_attendance",
            input={},
            output={"records": records, "count": len(records)},
            status="ok" if records else "not_found",
            ms=int((time.perf_counter() - t0) * 1000),
        )
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Tool 4: get_exam_results
# ---------------------------------------------------------------------------
def get_exam_results(
    ctx: RequestContext,
    *,
    course_query: str | None = None,
    exam_type: str | None = None,
    db_path: Path | str | None = None,
) -> ToolExecutionResult:
    t0 = time.perf_counter()
    inp: dict[str, Any] = {}
    if course_query:
        inp["course_code"] = course_query
    if exam_type:
        inp["exam_type"] = exam_type

    conn = get_connection(db_path)
    try:
        student = _load_authenticated_student(conn, ctx)
        if student is None:
            return ToolExecutionResult(
                tool="get_exam_results",
                input=inp,
                output={"error": "Authenticated student identity required"},
                status="refused",
                ms=int((time.perf_counter() - t0) * 1000),
            )

        target_code: str | None = None
        if course_query:
            status, matches = _resolve_course_for_student(conn, student, course_query)
            if status == "ambiguous":
                return ToolExecutionResult(
                    tool="get_exam_results",
                    input=inp,
                    output={
                        "message": f"Multiple courses match '{course_query}'. Please specify which course.",
                        "candidates": [
                            {"course_code": c["course_code"], "course_name": c["course_name"]}
                            for c in matches
                        ],
                    },
                    status="clarification_needed",
                    ms=int((time.perf_counter() - t0) * 1000),
                )
            if status == "not_found":
                return ToolExecutionResult(
                    tool="get_exam_results",
                    input=inp,
                    output={"message": f"No course matching '{course_query}' found."},
                    status="not_found",
                    ms=int((time.perf_counter() - t0) * 1000),
                )
            target_code = matches[0]["course_code"]
            inp["course_code"] = target_code

        sql = """
            SELECT r.course_code, c.course_name, r.exam_session, r.exam_type,
                   r.internal_marks, r.external_marks, r.total_marks, r.max_marks, r.result
            FROM results r
            JOIN courses c ON r.course_code = c.course_code
            WHERE r.student_id = ?
        """
        params: list[Any] = [student["student_id"]]
        if target_code:
            sql += " AND r.course_code = ?"
            params.append(target_code)
        if exam_type:
            sql += " AND UPPER(r.exam_type) = ?"
            params.append(exam_type.strip().upper())
        sql += " ORDER BY r.exam_session DESC, r.course_code ASC"

        rows = [dict(r) for r in conn.execute(sql, params).fetchall()]
        return ToolExecutionResult(
            tool="get_exam_results",
            input=inp,
            output={"results": rows, "count": len(rows)},
            status="ok" if rows else "not_found",
            ms=int((time.perf_counter() - t0) * 1000),
        )
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Tool 5: get_applicable_rule (Annex A precedence over rule_registry)
# ---------------------------------------------------------------------------
def get_applicable_rule(
    ctx: RequestContext,
    *,
    parameter: str,
    db_path: Path | str | None = None,
) -> ToolExecutionResult:
    t0 = time.perf_counter()
    conn = get_connection(db_path)
    try:
        student = _load_authenticated_student(conn, ctx)
        winner, prec = _resolve_param_or_error(conn, parameter, ctx, student)
        rules, cites, conflicts, upcoming, notes = _collect_precedence_artifacts(prec)
        ms = int((time.perf_counter() - t0) * 1000)

        if prec.status == "conflict_flagged":
            return ToolExecutionResult(
                tool="get_applicable_rule",
                input={"parameter": parameter, "as_of_date": ctx.as_of_date},
                output={
                    "status": "CONFLICT_FLAGGED",
                    "parameter": parameter,
                    "conflicting_rules": rules,
                    "advisory": prec.advisory_message,
                },
                status="conflict_flagged",
                ms=ms,
                applied_rules=rules,
                citations=_dedup_citations(cites),
                conflicts_detected=conflicts,
                upcoming_changes=upcoming,
                precedence_notes=notes,
            )

        if winner is None:
            return ToolExecutionResult(
                tool="get_applicable_rule",
                input={"parameter": parameter, "as_of_date": ctx.as_of_date},
                output={
                    "status": "NOT_FOUND",
                    "parameter": parameter,
                    "message": f"No active rule for '{parameter}' found on {ctx.as_of_date}.",
                },
                status="not_found",
                ms=ms,
                upcoming_changes=upcoming,
                precedence_notes=notes,
            )

        return ToolExecutionResult(
            tool="get_applicable_rule",
            input={"parameter": parameter, "as_of_date": ctx.as_of_date},
            output={
                "rule_id": winner.item_id,
                "parameter": parameter,
                "operator": winner.payload["operator"],
                "value": winner.payload["value"],
                "description": winner.text,
                "source_doc_id": winner.doc_id,
                "source_section": winner.section,
                "effective_from": winner.effective_from,
                "synthetic": winner.synthetic,
            },
            status="ok",
            ms=ms,
            applied_rules=rules,
            citations=_dedup_citations(cites),
            conflicts_detected=conflicts,
            upcoming_changes=upcoming,
            precedence_notes=notes,
        )
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Tool 6: check_exam_eligibility (deterministic attendance + condonation + detention)
# ---------------------------------------------------------------------------
def check_exam_eligibility(
    ctx: RequestContext,
    *,
    course_query: str,
    override_attendance: tuple[int, int] | None = None,
    db_path: Path | str | None = None,
) -> ToolExecutionResult:
    t0 = time.perf_counter()
    inp: dict[str, Any] = {"course_code": course_query}
    conn = get_connection(db_path)
    try:
        student = _load_authenticated_student(conn, ctx)
        if student is None:
            return ToolExecutionResult(
                tool="check_exam_eligibility",
                input=inp,
                output={"error": "Authenticated student identity required"},
                status="refused",
                ms=int((time.perf_counter() - t0) * 1000),
            )

        c_status, matches = _resolve_course_for_student(conn, student, course_query)
        if c_status == "ambiguous":
            return ToolExecutionResult(
                tool="check_exam_eligibility",
                input=inp,
                output={
                    "result": "CLARIFICATION_NEEDED",
                    "message": f"Multiple courses match '{course_query}'. Please clarify which course.",
                    "candidates": [
                        {"course_code": c["course_code"], "course_name": c["course_name"]}
                        for c in matches
                    ],
                },
                status="clarification_needed",
                ms=int((time.perf_counter() - t0) * 1000),
            )
        if c_status == "not_found":
            return ToolExecutionResult(
                tool="check_exam_eligibility",
                input=inp,
                output={"result": "NOT_FOUND", "message": f"Course '{course_query}' not found."},
                status="not_found",
                ms=int((time.perf_counter() - t0) * 1000),
            )

        course = matches[0]
        inp["course_code"] = course["course_code"]

        if override_attendance is not None:
            held, attended = override_attendance
        else:
            att_row = conn.execute(
                "SELECT classes_held, classes_attended FROM attendance WHERE student_id = ? AND course_code = ?",
                (student["student_id"], course["course_code"]),
            ).fetchone()
            if att_row is None:
                return ToolExecutionResult(
                    tool="check_exam_eligibility",
                    input=inp,
                    output={"result": "NOT_FOUND", "message": "No attendance record found for this course."},
                    status="not_found",
                    ms=int((time.perf_counter() - t0) * 1000),
                )
            held = int(att_row["classes_held"])
            attended = int(att_row["classes_attended"])

        attendance_pct = round((attended / held) * 100.0, 2)

        # Enforce Annex A precedence on min_attendance_pct FIRST
        min_rule, min_prec = _resolve_param_or_error(conn, "min_attendance_pct", ctx, student)
        applied_rules, citations, conflicts, upcoming, notes = _collect_precedence_artifacts(min_prec)

        if min_prec.status == "conflict_flagged":
            return ToolExecutionResult(
                tool="check_exam_eligibility",
                input=inp,
                output={
                    "result": "CONFLICT_FLAGGED",
                    "course_code": course["course_code"],
                    "attendance_pct": attendance_pct,
                    "advisory": min_prec.advisory_message,
                },
                status="conflict_flagged",
                ms=int((time.perf_counter() - t0) * 1000),
                applied_rules=_dedup_rules(applied_rules),
                citations=_dedup_citations(citations),
                conflicts_detected=conflicts,
                upcoming_changes=upcoming,
                precedence_notes=notes,
            )

        if min_rule is None:
            return ToolExecutionResult(
                tool="check_exam_eligibility",
                input=inp,
                output={"result": "NOT_FOUND", "message": "No active attendance threshold rule found."},
                status="not_found",
                ms=int((time.perf_counter() - t0) * 1000),
            )

        min_pct = _parse_float_rule(min_rule)

        # Optional condonation bands from rule_registry (never hardcoded!)
        dean_rule, dean_prec = _resolve_param_or_error(
            conn, "min_attendance_with_dean_condonation_pct", ctx, student
        )
        vc_rule, vc_prec = _resolve_param_or_error(
            conn, "min_attendance_with_vc_relaxation_pct", ctx, student
        )

        # Check detention flag in results (only when not simulating hypothetical future attendance)
        detained_record = None
        if override_attendance is None:
            detained_record = conn.execute(
                """
                SELECT exam_session FROM results
                WHERE student_id = ? AND course_code = ? AND result = 'DETAINED'
                ORDER BY exam_session DESC LIMIT 1
                """,
                (student["student_id"], course["course_code"]),
            ).fetchone()

        if attendance_pct >= min_pct and detained_record is None:
            verdict = "ELIGIBLE"
            deciding_rule_id = min_rule.item_id
            reason = f"Attendance {attendance_pct}% meets the active minimum threshold of {min_pct}%."
        elif dean_rule is not None and attendance_pct >= _parse_float_rule(dean_rule) and detained_record is None:
            verdict = "CONDONATION_REQUIRED_DEAN"
            deciding_rule_id = dean_rule.item_id
            dr, dc, df, du, dn = _collect_precedence_artifacts(dean_prec)
            applied_rules.extend(dr)
            citations.extend(dc)
            conflicts.extend(df)
            upcoming.extend(du)
            notes.extend(dn)
            reason = (
                f"Attendance {attendance_pct}% is below {min_pct}%, but within the Dean condonation "
                f"floor of {_parse_float_rule(dean_rule)}% (requires documented medical/authorized grounds)."
            )
        elif vc_rule is not None and attendance_pct >= _parse_float_rule(vc_rule) and detained_record is None:
            verdict = "CONDONATION_REQUIRED_VC"
            deciding_rule_id = vc_rule.item_id
            vr, vc_c, vf, vu, vn = _collect_precedence_artifacts(vc_prec)
            applied_rules.extend(vr)
            citations.extend(vc_c)
            conflicts.extend(vf)
            upcoming.extend(vu)
            notes.extend(vn)
            reason = (
                f"Attendance {attendance_pct}% is below Dean condonation floor, within exceptional "
                f"Vice Chancellor relaxation floor of {_parse_float_rule(vc_rule)}%."
            )
        else:
            verdict = "NOT_ELIGIBLE"
            deciding_rule_id = min_rule.item_id
            if detained_record is not None:
                reason = (
                    f"Student has DETAINED status in {course['course_code']} "
                    f"(attendance {attendance_pct}%, below active {min_pct}% minimum)."
                )
            else:
                reason = (
                    f"Attendance {attendance_pct}% is below the active minimum of {min_pct}% "
                    f"and below all permissible relaxation floors."
                )

        return ToolExecutionResult(
            tool="check_exam_eligibility",
            input=inp,
            output={
                "result": verdict,
                "course_code": course["course_code"],
                "course_name": course["course_name"],
                "classes_held": held,
                "classes_attended": attended,
                "attendance_pct": attendance_pct,
                "required_min_pct": min_pct,
                "margin_pct": round(attendance_pct - min_pct, 2),
                "rule_id": deciding_rule_id,
                "reason": reason,
            },
            status="ok",
            ms=int((time.perf_counter() - t0) * 1000),
            applied_rules=_dedup_rules(applied_rules),
            citations=_dedup_citations(citations),
            conflicts_detected=conflicts,
            upcoming_changes=upcoming,
            precedence_notes=notes,
        )
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Tool 7: check_supplementary_or_makeup_eligibility
# ---------------------------------------------------------------------------
def check_supplementary_or_makeup_eligibility(
    ctx: RequestContext,
    *,
    course_query: str,
    mode: str = "summer_or_supplementary",
    db_path: Path | str | None = None,
) -> ToolExecutionResult:
    t0 = time.perf_counter()
    inp = {"course_code": course_query, "mode": mode}
    conn = get_connection(db_path)
    try:
        student = _load_authenticated_student(conn, ctx)
        if student is None:
            return ToolExecutionResult(
                tool="check_supplementary_or_makeup_eligibility",
                input=inp,
                output={"error": "Authenticated student identity required"},
                status="refused",
                ms=int((time.perf_counter() - t0) * 1000),
            )

        c_status, matches = _resolve_course_for_student(conn, student, course_query)
        if c_status == "ambiguous":
            return ToolExecutionResult(
                tool="check_supplementary_or_makeup_eligibility",
                input=inp,
                output={
                    "result": "CLARIFICATION_NEEDED",
                    "candidates": [
                        {"course_code": c["course_code"], "course_name": c["course_name"]}
                        for c in matches
                    ],
                },
                status="clarification_needed",
                ms=int((time.perf_counter() - t0) * 1000),
            )
        if c_status == "not_found":
            return ToolExecutionResult(
                tool="check_supplementary_or_makeup_eligibility",
                input=inp,
                output={"result": "NOT_FOUND", "message": f"Course '{course_query}' not found."},
                status="not_found",
                ms=int((time.perf_counter() - t0) * 1000),
            )

        course = matches[0]
        inp["course_code"] = course["course_code"]

        latest = conn.execute(
            """
            SELECT exam_session, exam_type, internal_marks, external_marks, total_marks, max_marks, result
            FROM results
            WHERE student_id = ? AND course_code = ?
            ORDER BY exam_session DESC LIMIT 1
            """,
            (student["student_id"], course["course_code"]),
        ).fetchone()
        if latest is None:
            return ToolExecutionResult(
                tool="check_supplementary_or_makeup_eligibility",
                input=inp,
                output={"result": "NOT_FOUND", "message": "No exam result record found for this course."},
                status="not_found",
                ms=int((time.perf_counter() - t0) * 1000),
            )

        res_status = str(latest["result"])
        applied_rules: list[dict[str, Any]] = []
        citations: list[dict[str, Any]] = []
        conflicts: list[dict[str, Any]] = []
        upcoming: list[dict[str, Any]] = []
        notes: list[str] = []

        if mode == "makeup":
            mk_rule, mk_prec = _resolve_param_or_error(conn, "makeup_exam_application_days", ctx, student)
            if mk_prec.status == "conflict_flagged":
                r, c, f, u, n = _collect_precedence_artifacts(mk_prec)
                return ToolExecutionResult(
                    tool="check_supplementary_or_makeup_eligibility",
                    input=inp,
                    output={"result": "CONFLICT_FLAGGED", "advisory": mk_prec.advisory_message},
                    status="conflict_flagged",
                    ms=int((time.perf_counter() - t0) * 1000),
                    applied_rules=r,
                    citations=c,
                    conflicts_detected=f,
                    upcoming_changes=u,
                    precedence_notes=n,
                )
            if mk_rule is None:
                return ToolExecutionResult(
                    tool="check_supplementary_or_makeup_eligibility",
                    input=inp,
                    output={"result": "NOT_FOUND", "message": "No active make-up examination rule found."},
                    status="not_found",
                    ms=int((time.perf_counter() - t0) * 1000),
                )
            r, c, f, u, n = _collect_precedence_artifacts(mk_prec)
            applied_rules.extend(r)
            citations.extend(c)
            conflicts.extend(f)
            upcoming.extend(u)
            notes.extend(n)

            days_limit = _parse_int_rule(mk_rule)
            if res_status == "ABSENT":
                verdict = "ELIGIBLE_WITH_APPROVAL"
                reason = (
                    f"Result is ABSENT (not detained for attendance shortage). Eligible to apply for "
                    f"Make-Up Examination on medical/extraordinary grounds through HOD within {days_limit} working days."
                )
            elif res_status == "DETAINED":
                verdict = "NOT_ELIGIBLE"
                reason = "Students disqualified due to shortage of attendance (DETAINED) are NOT eligible for Make-Up Examinations."
            else:
                verdict = "NOT_ELIGIBLE"
                reason = f"Make-Up Examinations apply only to missed exams (ABSENT); current result is {res_status}."

            return ToolExecutionResult(
                tool="check_supplementary_or_makeup_eligibility",
                input=inp,
                output={
                    "result": verdict,
                    "course_code": course["course_code"],
                    "exam_result": res_status,
                    "application_window_working_days": days_limit,
                    "rule_id": mk_rule.item_id,
                    "reason": reason,
                },
                status="ok",
                ms=int((time.perf_counter() - t0) * 1000),
                applied_rules=_dedup_rules(applied_rules),
                citations=_dedup_citations(citations),
                conflicts_detected=conflicts,
                upcoming_changes=upcoming,
                precedence_notes=notes,
            )

        # Default mode: Summer Semester / Re-registration eligibility (per DTU Annexure-III)
        sum_rule, sum_prec = _resolve_param_or_error(conn, "summer_semester_max_credits", ctx, student)
        if sum_prec.status == "conflict_flagged":
            r, c, f, u, n = _collect_precedence_artifacts(sum_prec)
            return ToolExecutionResult(
                tool="check_supplementary_or_makeup_eligibility",
                input=inp,
                output={"result": "CONFLICT_FLAGGED", "advisory": sum_prec.advisory_message},
                status="conflict_flagged",
                ms=int((time.perf_counter() - t0) * 1000),
                applied_rules=r,
                citations=c,
                conflicts_detected=f,
                upcoming_changes=u,
                precedence_notes=n,
            )
        if sum_rule is None:
            return ToolExecutionResult(
                tool="check_supplementary_or_makeup_eligibility",
                input=inp,
                output={"result": "NOT_FOUND", "message": "No active summer/supplementary policy rule found."},
                status="not_found",
                ms=int((time.perf_counter() - t0) * 1000),
            )

        r, c, f, u, n = _collect_precedence_artifacts(sum_prec)
        applied_rules.extend(r)
        citations.extend(c)
        conflicts.extend(f)
        upcoming.extend(u)
        notes.extend(n)

        max_summer_cr = _parse_int_rule(sum_rule)
        course_credits = int(course["credits"])
        if res_status in {"FAIL", "DETAINED", "ABSENT"}:
            verdict = "ELIGIBLE_SUMMER_SEMESTER" if course_credits <= max_summer_cr else "NOT_ELIGIBLE"
            reason = (
                f"Latest result in {course['course_code']} is {res_status} ({latest['total_marks']}/{latest['max_marks']}). "
                f"Under DTU B.Tech Ordinance (Annexure-III), supplementary exams were dropped w.e.f. AY 2020-21 in favor "
                f"of Summer Semester registration (up to {max_summer_cr} credits; this course is {course_credits} credits), "
                f"applicable to both failed and attendance-detained courses."
            )
        else:
            verdict = "NOT_REQUIRED"
            reason = f"Student already passed {course['course_code']} with {latest['total_marks']}/{latest['max_marks']}."

        return ToolExecutionResult(
            tool="check_supplementary_or_makeup_eligibility",
            input=inp,
            output={
                "result": verdict,
                "course_code": course["course_code"],
                "exam_result": res_status,
                "course_credits": course_credits,
                "summer_semester_max_credits": max_summer_cr,
                "rule_id": sum_rule.item_id,
                "reason": reason,
            },
            status="ok",
            ms=int((time.perf_counter() - t0) * 1000),
            applied_rules=_dedup_rules(applied_rules),
            citations=_dedup_citations(citations),
            conflicts_detected=conflicts,
            upcoming_changes=upcoming,
            precedence_notes=notes,
        )
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Tool 8: check_program_eligibility (semester_away | merit_scholarship | division | placement)
# ---------------------------------------------------------------------------
def check_program_eligibility(
    ctx: RequestContext,
    *,
    target: str = "semester_away",
    override_student: dict[str, Any] | None = None,
    db_path: Path | str | None = None,
) -> ToolExecutionResult:
    t0 = time.perf_counter()
    norm_target = target.strip().lower()
    inp = {"target": norm_target}
    conn = get_connection(db_path)
    try:
        student = override_student if override_student is not None else _load_authenticated_student(conn, ctx)
        if student is None:
            return ToolExecutionResult(
                tool="check_program_eligibility",
                input=inp,
                output={"error": "Authenticated student identity required"},
                status="refused",
                ms=int((time.perf_counter() - t0) * 1000),
            )

        cgpa = round(float(student["cgpa"]), 2)
        backlogs = int(student["active_backlogs"])
        current_sem = int(student["current_semester"])
        completed_semesters = max(0, current_sem - 1)

        applied_rules: list[dict[str, Any]] = []
        citations: list[dict[str, Any]] = []
        conflicts: list[dict[str, Any]] = []
        upcoming: list[dict[str, Any]] = []
        notes: list[str] = []

        def _load_required(param: str) -> tuple[PolicyItem | None, ToolExecutionResult | None]:
            w, prec = _resolve_param_or_error(conn, param, ctx, student)
            r, c, f, u, n = _collect_precedence_artifacts(prec)
            applied_rules.extend(r)
            citations.extend(c)
            conflicts.extend(f)
            upcoming.extend(u)
            notes.extend(n)
            if prec.status == "conflict_flagged":
                return None, ToolExecutionResult(
                    tool="check_program_eligibility",
                    input=inp,
                    output={"result": "CONFLICT_FLAGGED", "parameter": param, "advisory": prec.advisory_message},
                    status="conflict_flagged",
                    ms=int((time.perf_counter() - t0) * 1000),
                    applied_rules=_dedup_rules(applied_rules),
                    citations=_dedup_citations(citations),
                    conflicts_detected=conflicts,
                    upcoming_changes=upcoming,
                    precedence_notes=notes,
                )
            if w is None:
                return None, ToolExecutionResult(
                    tool="check_program_eligibility",
                    input=inp,
                    output={
                        "result": "NOT_FOUND",
                        "missing_parameter": param,
                        "message": f"No authorised university rule found for '{param}' on {ctx.as_of_date}.",
                    },
                    status="not_found",
                    ms=int((time.perf_counter() - t0) * 1000),
                )
            return w, None

        if norm_target == "semester_away":
            r_cgpa, err = _load_required("semester_away_min_cgpa")
            if err:
                return err
            r_back, err = _load_required("semester_away_max_backlogs")
            if err:
                return err
            r_sem, err = _load_required("semester_away_min_completed_semesters")
            if err:
                return err

            min_cgpa = _parse_float_rule(r_cgpa)  # type: ignore[arg-type]
            max_back = _parse_int_rule(r_back)    # type: ignore[arg-type]
            min_sem = _parse_int_rule(r_sem)      # type: ignore[arg-type]

            checks = {
                "cgpa_ok": cgpa >= min_cgpa,
                "backlogs_ok": backlogs <= max_back,
                "completed_semesters_ok": completed_semesters >= min_sem,
            }
            eligible = all(checks.values())
            return ToolExecutionResult(
                tool="check_program_eligibility",
                input=inp,
                output={
                    "target": "semester_away",
                    "result": "ELIGIBLE" if eligible else "NOT_ELIGIBLE",
                    "cgpa": cgpa,
                    "required_min_cgpa": min_cgpa,
                    "active_backlogs": backlogs,
                    "max_allowed_backlogs": max_back,
                    "completed_semesters": completed_semesters,
                    "required_completed_semesters": min_sem,
                    "checks": checks,
                },
                status="ok",
                ms=int((time.perf_counter() - t0) * 1000),
                applied_rules=_dedup_rules(applied_rules),
                citations=_dedup_citations(citations),
                conflicts_detected=conflicts,
                upcoming_changes=upcoming,
                precedence_notes=notes,
            )

        if norm_target == "merit_scholarship":
            r_cgpa, err = _load_required("merit_scholarship_min_cgpa")
            if err:
                return err
            min_cgpa = _parse_float_rule(r_cgpa)  # type: ignore[arg-type]
            checks = {"cgpa_ok": cgpa >= min_cgpa, "no_backlogs_ok": backlogs == 0}
            eligible = all(checks.values())
            return ToolExecutionResult(
                tool="check_program_eligibility",
                input=inp,
                output={
                    "target": "merit_scholarship",
                    "result": "ELIGIBLE_PENDING_BRANCH_TOPPER_RANK" if eligible else "NOT_ELIGIBLE",
                    "cgpa": cgpa,
                    "required_min_cgpa": min_cgpa,
                    "active_backlogs": backlogs,
                    "checks": checks,
                },
                status="ok",
                ms=int((time.perf_counter() - t0) * 1000),
                applied_rules=_dedup_rules(applied_rules),
                citations=_dedup_citations(citations),
                conflicts_detected=conflicts,
                upcoming_changes=upcoming,
                precedence_notes=notes,
            )

        if norm_target == "division":
            r_dist, err = _load_required("min_cgpa_first_division_distinction")
            if err:
                return err
            r_first, err = _load_required("min_cgpa_first_division")
            if err:
                return err
            dist_cut = _parse_float_rule(r_dist)    # type: ignore[arg-type]
            first_cut = _parse_float_rule(r_first)  # type: ignore[arg-type]
            if cgpa >= dist_cut:
                div = "FIRST_DIVISION_WITH_DISTINCTION"
            elif cgpa >= first_cut:
                div = "FIRST_DIVISION"
            else:
                div = "BELOW_FIRST_DIVISION"
            return ToolExecutionResult(
                tool="check_program_eligibility",
                input=inp,
                output={
                    "target": "division",
                    "result": div,
                    "cgpa": cgpa,
                    "distinction_cutoff": dist_cut,
                    "first_division_cutoff": first_cut,
                },
                status="ok",
                ms=int((time.perf_counter() - t0) * 1000),
                applied_rules=_dedup_rules(applied_rules),
                citations=_dedup_citations(citations),
                conflicts_detected=conflicts,
                upcoming_changes=upcoming,
                precedence_notes=notes,
            )

        if norm_target == "placement":
            # Strictly read from rule_registry — NEVER invent a placement threshold!
            r_cgpa, err = _load_required("placement_min_cgpa")
            if err:
                return err
            min_cgpa = _parse_float_rule(r_cgpa)  # type: ignore[arg-type]
            r_back, back_prec = _resolve_param_or_error(conn, "placement_max_backlogs", ctx, student)
            max_back = 0
            if r_back is not None:
                br, bc, bf, bu, bn = _collect_precedence_artifacts(back_prec)
                applied_rules.extend(br)
                citations.extend(bc)
                conflicts.extend(bf)
                upcoming.extend(bu)
                notes.extend(bn)
                max_back = _parse_int_rule(r_back)
            checks = {"cgpa_ok": cgpa >= min_cgpa, "backlogs_ok": backlogs <= max_back}
            return ToolExecutionResult(
                tool="check_program_eligibility",
                input=inp,
                output={
                    "target": "placement",
                    "result": "ELIGIBLE" if all(checks.values()) else "NOT_ELIGIBLE",
                    "cgpa": cgpa,
                    "required_min_cgpa": min_cgpa,
                    "active_backlogs": backlogs,
                    "max_allowed_backlogs": max_back,
                    "checks": checks,
                },
                status="ok",
                ms=int((time.perf_counter() - t0) * 1000),
                applied_rules=_dedup_rules(applied_rules),
                citations=_dedup_citations(citations),
                conflicts_detected=conflicts,
                upcoming_changes=upcoming,
                precedence_notes=notes,
            )

        return ToolExecutionResult(
            tool="check_program_eligibility",
            input=inp,
            output={"result": "NOT_FOUND", "message": f"Unsupported eligibility target '{target}'."},
            status="not_found",
            ms=int((time.perf_counter() - t0) * 1000),
        )
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Tool 9: calculate_attendance_needed (exact closed-form integer math)
# ---------------------------------------------------------------------------
def calculate_attendance_needed(
    ctx: RequestContext,
    *,
    course_query: str,
    db_path: Path | str | None = None,
) -> ToolExecutionResult:
    t0 = time.perf_counter()
    inp = {"course_code": course_query}
    att_res = get_attendance(ctx, course_query=course_query, db_path=db_path)
    if att_res.status != "ok":
        return ToolExecutionResult(
            tool="calculate_attendance_needed",
            input=inp,
            output=att_res.output,
            status=att_res.status,
            ms=int((time.perf_counter() - t0) * 1000),
        )

    conn = get_connection(db_path)
    try:
        student = _load_authenticated_student(conn, ctx)
        min_rule, min_prec = _resolve_param_or_error(conn, "min_attendance_pct", ctx, student)
        rules, cites, conflicts, upcoming, notes = _collect_precedence_artifacts(min_prec)

        if min_prec.status == "conflict_flagged":
            return ToolExecutionResult(
                tool="calculate_attendance_needed",
                input={"course_code": att_res.output["course_code"]},
                output={"result": "CONFLICT_FLAGGED", "advisory": min_prec.advisory_message},
                status="conflict_flagged",
                ms=int((time.perf_counter() - t0) * 1000),
                applied_rules=rules,
                citations=_dedup_citations(cites),
                conflicts_detected=conflicts,
                upcoming_changes=upcoming,
                precedence_notes=notes,
            )
        if min_rule is None:
            return ToolExecutionResult(
                tool="calculate_attendance_needed",
                input={"course_code": att_res.output["course_code"]},
                output={"result": "NOT_FOUND", "message": "No active attendance threshold rule found."},
                status="not_found",
                ms=int((time.perf_counter() - t0) * 1000),
            )

        target_pct = _parse_float_rule(min_rule)
        held = int(att_res.output["classes_held"])
        attended = int(att_res.output["classes_attended"])
        current_pct = float(att_res.output["attendance_pct"])

        if current_pct >= target_pct:
            needed = 0
        elif target_pct >= 100.0:
            needed = -1  # impossible once a class has been missed
        else:
            # Solve (attended + n) / (held + n) >= target_pct / 100
            raw_n = (target_pct * held - 100.0 * attended) / (100.0 - target_pct)
            needed = max(0, math.ceil(raw_n - 1e-12))
            while ((attended + needed) / (held + needed)) * 100.0 + 1e-9 < target_pct:
                needed += 1

        projected_pct = (
            round(((attended + needed) / (held + needed)) * 100.0, 2) if needed >= 0 else current_pct
        )
        return ToolExecutionResult(
            tool="calculate_attendance_needed",
            input={"course_code": att_res.output["course_code"]},
            output={
                "course_code": att_res.output["course_code"],
                "classes_held": held,
                "classes_attended": attended,
                "current_attendance_pct": current_pct,
                "required_min_pct": target_pct,
                "consecutive_classes_needed": needed,
                "projected_attendance_pct": projected_pct,
                "rule_id": min_rule.item_id,
            },
            status="ok",
            ms=int((time.perf_counter() - t0) * 1000),
            applied_rules=_dedup_rules(rules),
            citations=_dedup_citations(cites),
            conflicts_detected=conflicts,
            upcoming_changes=upcoming,
            precedence_notes=notes,
        )
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Tool 10: simulate_what_if (pure in-memory hypothetical reasoning, R6)
# ---------------------------------------------------------------------------
def simulate_what_if(
    ctx: RequestContext,
    *,
    scenario_type: str,
    course_query: str | None = None,
    pass_courses: list[str] | None = None,
    add_attended_classes: int = 0,
    hypothetical_cgpa: float | None = None,
    target: str = "semester_away",
    db_path: Path | str | None = None,
) -> ToolExecutionResult:
    t0 = time.perf_counter()
    inp: dict[str, Any] = {
        "scenario_type": scenario_type,
        "course_query": course_query,
        "pass_courses": pass_courses or [],
        "add_attended_classes": add_attended_classes,
        "hypothetical_cgpa": hypothetical_cgpa,
        "target": target,
    }
    conn = get_connection(db_path)
    try:
        student = _load_authenticated_student(conn, ctx)
        if student is None:
            return ToolExecutionResult(
                tool="simulate_what_if",
                input=inp,
                output={"error": "Authenticated student identity required"},
                status="refused",
                ms=int((time.perf_counter() - t0) * 1000),
            )

        if scenario_type == "attend_classes_check_exam":
            if not course_query:
                return ToolExecutionResult(
                    tool="simulate_what_if",
                    input=inp,
                    output={"result": "CLARIFICATION_NEEDED", "message": "Please specify which course to simulate."},
                    status="clarification_needed",
                    ms=int((time.perf_counter() - t0) * 1000),
                )
            att = get_attendance(ctx, course_query=course_query, db_path=db_path)
            if att.status != "ok":
                return ToolExecutionResult(
                    tool="simulate_what_if",
                    input=inp,
                    output=att.output,
                    status=att.status,
                    ms=int((time.perf_counter() - t0) * 1000),
                )
            extra = max(0, int(add_attended_classes))
            new_held = int(att.output["classes_held"]) + extra
            new_att = int(att.output["classes_attended"]) + extra
            sim_check = check_exam_eligibility(
                ctx,
                course_query=att.output["course_code"],
                override_attendance=(new_held, new_att),
                db_path=db_path,
            )
            assumptions = [
                f"Assumes student attends all {extra} additional scheduled classes consecutively in {att.output['course_code']}.",
                "Assumes no prior disciplinary or detention block prevents sitting the exam.",
            ]
            return ToolExecutionResult(
                tool="simulate_what_if",
                input=inp,
                output={
                    "scenario_type": scenario_type,
                    "baseline_attendance_pct": att.output["attendance_pct"],
                    "simulated_result": sim_check.output,
                    "assumptions": assumptions,
                },
                status=sim_check.status,
                ms=int((time.perf_counter() - t0) * 1000),
                applied_rules=sim_check.applied_rules,
                citations=sim_check.citations,
                conflicts_detected=sim_check.conflicts_detected,
                upcoming_changes=sim_check.upcoming_changes,
                precedence_notes=sim_check.precedence_notes,
            )

        if scenario_type in {"pass_backlog_check_eligibility", "hypothetical_cgpa_check"}:
            sim_student = dict(student)
            assumptions: list[str] = []

            if scenario_type == "pass_backlog_check_eligibility":
                courses_to_clear = list(pass_courses or [])
                if course_query and course_query not in courses_to_clear:
                    courses_to_clear.append(course_query)

                cleared_codes: list[str] = []
                for cq in courses_to_clear:
                    c_status, matches = _resolve_course_for_student(conn, student, cq)
                    if c_status == "ok":
                        code = matches[0]["course_code"]
                        failed = conn.execute(
                            """
                            SELECT 1 FROM results
                            WHERE student_id = ? AND course_code = ? AND result IN ('FAIL', 'ABSENT', 'DETAINED')
                            """,
                            (student["student_id"], code),
                        ).fetchone()
                        if failed is not None:
                            cleared_codes.append(code)

                decrement = len(cleared_codes) if cleared_codes else (1 if int(student["active_backlogs"]) > 0 else 0)
                sim_student["active_backlogs"] = max(0, int(student["active_backlogs"]) - decrement)
                assumptions.append(
                    f"Assumes passing {', '.join(cleared_codes) or 'the backlog course'} clears {decrement} active backlog(s) "
                    f"(reducing active_backlogs from {student['active_backlogs']} to {sim_student['active_backlogs']})."
                )
                if hypothetical_cgpa is None:
                    assumptions.append(
                        f"Assumes CGPA remains at least {float(student['cgpa']):.2f} after clearing the backlog."
                    )

            if hypothetical_cgpa is not None:
                sim_student["cgpa"] = round(float(hypothetical_cgpa), 2)
                assumptions.append(f"Assumes hypothetical CGPA of {sim_student['cgpa']:.2f}.")

            assumptions.append("Assumes no pending disciplinary action.")

            sim_elig = check_program_eligibility(
                ctx, target=target, override_student=sim_student, db_path=db_path
            )
            return ToolExecutionResult(
                tool="simulate_what_if",
                input=inp,
                output={
                    "scenario_type": scenario_type,
                    "baseline": {
                        "cgpa": round(float(student["cgpa"]), 2),
                        "active_backlogs": int(student["active_backlogs"]),
                        "current_semester": int(student["current_semester"]),
                    },
                    "simulated": {
                        "cgpa": round(float(sim_student["cgpa"]), 2),
                        "active_backlogs": int(sim_student["active_backlogs"]),
                        "current_semester": int(sim_student["current_semester"]),
                    },
                    "simulated_eligibility": sim_elig.output,
                    "assumptions": assumptions,
                },
                status=sim_elig.status,
                ms=int((time.perf_counter() - t0) * 1000),
                applied_rules=sim_elig.applied_rules,
                citations=sim_elig.citations,
                conflicts_detected=sim_elig.conflicts_detected,
                upcoming_changes=sim_elig.upcoming_changes,
                precedence_notes=sim_elig.precedence_notes,
            )

        return ToolExecutionResult(
            tool="simulate_what_if",
            input=inp,
            output={"result": "NOT_FOUND", "message": f"Unknown what-if scenario_type '{scenario_type}'."},
            status="not_found",
            ms=int((time.perf_counter() - t0) * 1000),
        )
    finally:
        conn.close()
