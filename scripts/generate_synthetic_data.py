"""LLM-powered synthetic student data generator conforming strictly to Annex C & Section 4.2.

Generates synthetic DTU student records using local Ollama (`llama3.1:8b`) with:
- Reproducible Ollama options (`seed`, low `temperature`)
- Compact batch sizes tuned for reliable JSON generation on local 8B CPU/GPU inference
- Exact verbatim prompt archival (written to `data/synthetic/prompts.md`)
- Strict Pydantic v2 JSON schema validation + logical cross-table checks + automated retry loop
- Explicit archival of every LLM error caught & fixed (for Annex E "What the LLM got wrong")
- Deliberate coverage of all mandatory Section 4.2 edge cases calibrated to genuine DTU
  B.Tech 2025 Ordinance thresholds (75% attendance, 35% pass mark, 7.00 Semester Away CGPA)
- Strict exclusion of judge-reserved IDs (`S9000`-`S9999` and `JDG*`)
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, ValidationError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import get_settings
from app.db.schema import ANNEX_C_REQUIRED_COLUMNS
from scripts.load_students import AttendanceRow, CourseRow, ResultRow, StudentRow


class StudentBatchPayload(BaseModel):
    students: list[StudentRow]


class CourseBatchPayload(BaseModel):
    courses: list[CourseRow]


class AttendanceBatchPayload(BaseModel):
    attendance: list[AttendanceRow]


class ResultBatchPayload(BaseModel):
    results: list[ResultRow]


def call_ollama_json(
    base_url: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.1,
    seed: int = 42,
    timeout: float = 300.0,
) -> tuple[str, dict[str, Any]]:
    """Call local Ollama /api/chat with format=json and fixed seed for reproducibility."""
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "format": "json",
        "stream": False,
        "options": {
            "temperature": temperature,
            "seed": seed,
            "num_predict": 2560,
        },
    }
    t0 = time.perf_counter()
    resp = httpx.post(f"{base_url}/api/chat", json=payload, timeout=timeout)
    resp.raise_for_status()
    elapsed_s = round(time.perf_counter() - t0, 2)
    data = resp.json()
    content = data["message"]["content"]
    meta = {
        "model": data.get("model", model),
        "prompt_eval_count": data.get("prompt_eval_count", 0),
        "eval_count": data.get("eval_count", 0),
        "elapsed_s": elapsed_s,
    }
    return content, meta


def generate_validated(
    *,
    base_url: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    schema_cls: type[BaseModel],
    extra_check: Any,
    temperature: float,
    seed: int,
    max_retries: int,
    error_log: list[dict[str, Any]],
    step_name: str,
) -> tuple[BaseModel, int, int]:
    """Invoke Ollama with Pydantic + custom logical validation and corrective retries."""
    prompt = user_prompt
    calls = 0
    total_tokens = 0
    for attempt in range(1, max_retries + 2):
        calls += 1
        print(f"[{step_name}] attempt {attempt} calling {model}...", flush=True)
        raw, meta = call_ollama_json(
            base_url,
            model,
            system_prompt,
            prompt,
            temperature=temperature,
            seed=seed + attempt - 1,
        )
        toks = int(meta.get("prompt_eval_count", 0)) + int(meta.get("eval_count", 0))
        total_tokens += toks
        print(
            f"[{step_name}] attempt {attempt} received {len(raw)} chars "
            f"({toks} tokens) in {meta['elapsed_s']}s",
            flush=True,
        )
        try:
            parsed = json.loads(raw)
            validated = schema_cls.model_validate(parsed)
            if extra_check is not None:
                err = extra_check(validated)
                if err:
                    raise ValueError(err)
            print(f"[{step_name}] VALIDATED on attempt {attempt}", flush=True)
            return validated, calls, total_tokens
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            err_msg = str(exc)[:700]
            print(f"[{step_name}] VALIDATION FAILED attempt {attempt}: {err_msg}", flush=True)
            error_log.append(
                {
                    "step": step_name,
                    "attempt": attempt,
                    "error": err_msg,
                }
            )
            if attempt > max_retries:
                raise RuntimeError(
                    f"LLM output failed validation after {calls} attempts in {step_name}: {err_msg}"
                ) from exc
            prompt = (
                f"{user_prompt}\n\n"
                f"CORRECTION REQUIRED: Your previous JSON failed validation with:\n{err_msg}\n"
                "Fix every single listed issue and return ONLY valid compact JSON."
            )
    raise AssertionError("Unreachable")


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    settings = get_settings()
    parser = argparse.ArgumentParser(
        description="Generate synthetic Annex C student dataset via local Ollama llama3.1:8b."
    )
    parser.add_argument("--out-dir", type=Path, default=settings.synthetic_data_dir)
    parser.add_argument("--model", type=str, default="llama3.1:8b")
    parser.add_argument("--base-url", type=str, default=settings.ollama_base_url)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--attendance-threshold", type=float, default=75.0)
    parser.add_argument("--pass-mark", type=int, default=35)
    parser.add_argument("--cgpa-cutoff", type=float, default=7.0)
    args = parser.parse_args()

    system_prompt = (
        "You are a synthetic academic dataset generator for Delhi Technological University (DTU). "
        "Generate ONLY 100% fictional Indian student records. "
        "NEVER use real people, student IDs S9000-S9999, or course codes starting with JDG. "
        "Return ONLY valid compact JSON matching the exact schema."
    )

    courses_prompt = (
        'Return JSON: {"courses": [{"course_code": str, "course_name": str, "programme": str, "semester": int, "credits": int}]}.\n'
        "Produce exactly these 10 official DTU 2025 B.Tech courses:\n"
        'B.Tech CSE (6 courses, 4 credits each): CS104 "Data Structures" (sem 2), CS201 "Digital Logic Design" (sem 3), '
        'CS203 "Object Oriented Programming Concepts" (sem 3), CS205 "Design and Analysis of Algorithms" (sem 3), '
        'CS207 "Operating Systems Design" (sem 3), CS210 "Database Management Systems" (sem 4).\n'
        'B.Tech CSE (DSA) (4 courses, 4 credits each): DA201 "Linear Algebra" (sem 3), '
        'DA203 "Foundation to Data Science and Analytics" (sem 3), DA204 "Big Data Analytics" (sem 4), '
        'DA207 "Foundations in Machine Learning" (sem 3).'
    )

    students_cse_prompt = (
        'Return JSON: {"students": [{"student_id": str, "full_name": str, "programme": "B.Tech CSE", '
        '"batch_year": int, "current_semester": int, "cgpa": float, "active_backlogs": int}]}.\n'
        "Generate exactly 16 fictional Indian students with student_id S1001 through S1016.\n"
        "S1001-S1008: batch_year=2023, current_semester=6. S1009-S1016: batch_year=2024, current_semester=4.\n"
        "Exact edge cases:\n"
        "- S1001: cgpa=8.10, active_backlogs=0\n"
        "- S1002: cgpa=7.60, active_backlogs=0\n"
        "- S1003: cgpa=6.80, active_backlogs=1\n"
        "- S1004: cgpa=6.20, active_backlogs=1\n"
        f"- S1005: cgpa={args.cgpa_cutoff:.2f}, active_backlogs=0\n"
        "- S1006: cgpa=5.95, active_backlogs=2\n"
        "- S1007: cgpa=5.60, active_backlogs=3\n"
        "- S1008: cgpa=7.45, active_backlogs=1\n"
        "- S1009: cgpa=7.50, active_backlogs=1\n"
        "- S1010: cgpa=8.00, active_backlogs=0\n"
        "- S1011-S1016: cgpa between 6.30 and 9.30, active_backlogs=0."
    )

    students_dsa_prompt = (
        'Return JSON: {"students": [{"student_id": str, "full_name": str, "programme": "B.Tech CSE (DSA)", '
        '"batch_year": int, "current_semester": int, "cgpa": float, "active_backlogs": int}]}.\n'
        "Generate exactly 16 fictional Indian students with student_id S1017 through S1032.\n"
        "S1017-S1024: batch_year=2023, current_semester=6. S1025-S1032: batch_year=2024, current_semester=4.\n"
        "Exact edge cases:\n"
        f"- S1020: cgpa={args.cgpa_cutoff:.2f}, active_backlogs=0\n"
        "- S1023: cgpa=6.35, active_backlogs=2\n"
        "- S1026: cgpa=7.85, active_backlogs=0\n"
        "- All other students: unique fictional Indian names, cgpa between 6.10 and 9.40, active_backlogs=0."
    )

    error_log: list[dict[str, Any]] = []
    total_calls = 0
    total_tokens = 0

    def _check_courses(p: CourseBatchPayload) -> str | None:
        required = {"CS104", "CS201", "CS203", "CS205", "CS207", "CS210", "DA201", "DA203", "DA204", "DA207"}
        codes = {c.course_code for c in p.courses}
        if len(p.courses) != 10 or codes != required:
            return f"Expected exact 10 courses {sorted(required)}, got {sorted(codes)}"
        return None

    courses_payload, c_calls, c_toks = generate_validated(
        base_url=args.base_url,
        model=args.model,
        system_prompt=system_prompt,
        user_prompt=courses_prompt,
        schema_cls=CourseBatchPayload,
        extra_check=_check_courses,
        temperature=args.temperature,
        seed=args.seed,
        max_retries=args.max_retries,
        error_log=error_log,
        step_name="courses",
    )
    total_calls += c_calls
    total_tokens += c_toks

    def _check_cse(p: StudentBatchPayload) -> str | None:
        expected_ids = {f"S{i}" for i in range(1001, 1017)}
        got_ids = {s.student_id for s in p.students}
        if len(p.students) != 16 or got_ids != expected_ids:
            return f"Expected exact 16 IDs S1001..S1016; missing={sorted(expected_ids - got_ids)}, extra={sorted(got_ids - expected_ids)}"
        by_id = {s.student_id: s for s in p.students}
        if any(s.programme != "B.Tech CSE" for s in p.students):
            return "All S1001-S1016 must have programme='B.Tech CSE'"
        if abs(by_id["S1005"].cgpa - args.cgpa_cutoff) > 1e-6:
            return f"S1005 cgpa must be {args.cgpa_cutoff}"
        if by_id["S1006"].active_backlogs < 2 or by_id["S1007"].active_backlogs < 2:
            return "S1006 and S1007 must have active_backlogs >= 2"
        if by_id["S1008"].active_backlogs != 1:
            return "S1008 must have active_backlogs == 1"
        return None

    cse_payload, s1_calls, s1_toks = generate_validated(
        base_url=args.base_url,
        model=args.model,
        system_prompt=system_prompt,
        user_prompt=students_cse_prompt,
        schema_cls=StudentBatchPayload,
        extra_check=_check_cse,
        temperature=args.temperature,
        seed=args.seed + 10,
        max_retries=args.max_retries,
        error_log=error_log,
        step_name="students_cse",
    )
    total_calls += s1_calls
    total_tokens += s1_toks

    def _check_dsa(p: StudentBatchPayload) -> str | None:
        expected_ids = {f"S{i}" for i in range(1017, 1033)}
        got_ids = {s.student_id for s in p.students}
        if len(p.students) != 16 or got_ids != expected_ids:
            return f"Expected exact 16 IDs S1017..S1032; missing={sorted(expected_ids - got_ids)}, extra={sorted(got_ids - expected_ids)}"
        if any(s.programme != "B.Tech CSE (DSA)" for s in p.students):
            return "All S1017-S1032 must have programme='B.Tech CSE (DSA)'"
        by_id = {s.student_id: s for s in p.students}
        if abs(by_id["S1020"].cgpa - args.cgpa_cutoff) > 1e-6:
            return f"S1020 cgpa must be {args.cgpa_cutoff}"
        return None

    dsa_payload, s2_calls, s2_toks = generate_validated(
        base_url=args.base_url,
        model=args.model,
        system_prompt=system_prompt,
        user_prompt=students_dsa_prompt,
        schema_cls=StudentBatchPayload,
        extra_check=_check_dsa,
        temperature=args.temperature,
        seed=args.seed + 20,
        max_retries=args.max_retries,
        error_log=error_log,
        step_name="students_dsa",
    )
    total_calls += s2_calls
    total_tokens += s2_toks

    courses: list[CourseRow] = courses_payload.courses  # type: ignore[attr-defined]
    students: list[StudentRow] = cse_payload.students + dsa_payload.students  # type: ignore[attr-defined]

    # Compact attendance calls: 18 rows for CSE (16 CS104 + 2 CS205) and 17 rows for DSA (16 DA201 + 1 DA203)
    att_cse_prompt = (
        'Return JSON: {"attendance": [{"student_id": str, "course_code": str, "classes_held": int, "classes_attended": int}]}.\n'
        "Generate exactly 18 rows with classes_held=40:\n"
        "- One row in CS104 for EVERY student S1001 through S1016 (16 rows)\n"
        "- Plus S1001 in CS205 (classes_held=40, classes_attended=34) and S1006 in CS205 (classes_held=40, classes_attended=31).\n"
        "Exact CS104 edge cases:\n"
        "- S1001, CS104: classes_held=40, classes_attended=30 (EXACT 75.0%)\n"
        "- S1002, CS104: classes_held=40, classes_attended=29 (72.5%, ONE CLASS BELOW 75%)\n"
        "- S1004, CS104: classes_held=40, classes_attended=22 (55.0%, DETAINED)\n"
        "- S1010, CS104: classes_held=40, classes_attended=31 (77.5%, batch 2024)\n"
        "- All other CS104 rows: classes_attended between 30 and 38."
    )

    def _check_att(expected_sids: set[str], allowed_codes: set[str], exact: dict[tuple[str, str], tuple[int, int]]):
        def _checker(p: AttendanceBatchPayload) -> str | None:
            by_key: dict[tuple[str, str], AttendanceRow] = {}
            for r in p.attendance:
                if r.student_id not in expected_sids:
                    return f"Unexpected student_id {r.student_id}"
                if r.course_code not in allowed_codes:
                    return f"Unexpected course_code {r.course_code}"
                if (r.student_id, r.course_code) in by_key:
                    return f"Duplicate ({r.student_id}, {r.course_code})"
                by_key[(r.student_id, r.course_code)] = r
            for k, (h, a) in exact.items():
                if k not in by_key or by_key[k].classes_held != h or by_key[k].classes_attended != a:
                    return f"Row {k} must have held={h}, attended={a}; got {by_key.get(k)}"
            missing = expected_sids - {r.student_id for r in p.attendance}
            if missing:
                return f"Missing students: {sorted(missing)}"
            return None
        return _checker

    att_cse_payload, a1_calls, a1_toks = generate_validated(
        base_url=args.base_url,
        model=args.model,
        system_prompt=system_prompt,
        user_prompt=att_cse_prompt,
        schema_cls=AttendanceBatchPayload,
        extra_check=_check_att(
            {f"S{i}" for i in range(1001, 1017)},
            {"CS104", "CS201", "CS203", "CS205", "CS207", "CS210"},
            {
                ("S1001", "CS104"): (40, 30),
                ("S1002", "CS104"): (40, 29),
                ("S1004", "CS104"): (40, 22),
                ("S1010", "CS104"): (40, 31),
            },
        ),
        temperature=args.temperature,
        seed=args.seed + 30,
        max_retries=args.max_retries,
        error_log=error_log,
        step_name="attendance_cse",
    )
    total_calls += a1_calls
    total_tokens += a1_toks

    att_dsa_prompt = (
        'Return JSON: {"attendance": [{"student_id": str, "course_code": str, "classes_held": int, "classes_attended": int}]}.\n'
        "Generate exactly 17 rows with classes_held=40:\n"
        "- One row in DA201 for EVERY student S1017 through S1032 (16 rows)\n"
        "- Plus S1023 in DA203 (classes_held=40, classes_attended=32).\n"
        "Exact DA201 edge cases:\n"
        "- S1017, DA201: classes_held=40, classes_attended=30 (exact 75.0%)\n"
        "- S1026, DA201: classes_held=40, classes_attended=31 (77.5%, batch 2024)\n"
        "- All other DA201 rows: classes_attended between 30 and 39."
    )
    att_dsa_payload, a2_calls, a2_toks = generate_validated(
        base_url=args.base_url,
        model=args.model,
        system_prompt=system_prompt,
        user_prompt=att_dsa_prompt,
        schema_cls=AttendanceBatchPayload,
        extra_check=_check_att(
            {f"S{i}" for i in range(1017, 1033)},
            {"DA201", "DA203", "DA204", "DA207"},
            {
                ("S1017", "DA201"): (40, 30),
                ("S1026", "DA201"): (40, 31),
            },
        ),
        temperature=args.temperature,
        seed=args.seed + 40,
        max_retries=args.max_retries,
        error_log=error_log,
        step_name="attendance_dsa",
    )
    total_calls += a2_calls
    total_tokens += a2_toks

    res_cse_prompt = (
        'Return JSON: {"results": [{"student_id": str, "course_code": str, "exam_session": "2026-MAY", '
        '"exam_type": "REGULAR", "internal_marks": int, "external_marks": int, '
        '"total_marks": int, "max_marks": 100, "result": "PASS"|"FAIL"|"ABSENT"|"DETAINED"}]}.\n'
        "Generate exactly 18 rows (one in CS104 for every student S1001..S1016, plus S1006 in CS205 and S1007 in CS205).\n"
        "STRICT RULES: total_marks = internal_marks + external_marks; PASS >= 35; FAIL < 35; ABSENT/DETAINED have external_marks = 0.\n"
        "Exact edge cases:\n"
        "- S1003, CS104: internal=16, external=18, total=34, result=\"FAIL\" (1 mark below DTU 35 pass mark)\n"
        "- S1004, CS104: internal=14, external=0, total=14, result=\"DETAINED\"\n"
        "- S1006, CS104: internal=12, external=16, total=28, result=\"FAIL\"\n"
        "- S1006, CS205: internal=11, external=15, total=26, result=\"FAIL\"\n"
        "- S1007, CS104: internal=10, external=14, total=24, result=\"FAIL\"\n"
        "- S1007, CS205: internal=11, external=13, total=24, result=\"FAIL\"\n"
        "- S1008, CS104: internal=15, external=17, total=32, result=\"FAIL\"\n"
        "- S1009, CS104: internal=22, external=0, total=22, result=\"ABSENT\"\n"
        "- S1001, S1002, S1005, S1010..S1016 in CS104: result=\"PASS\", internal 22-38, external 32-54, total = internal + external."
    )

    def _check_res_cse(p: ResultBatchPayload) -> str | None:
        allowed_sids = {f"S{i}" for i in range(1001, 1017)}
        allowed_codes = {"CS104", "CS201", "CS203", "CS205", "CS207", "CS210"}
        by_key: dict[tuple[str, str], ResultRow] = {}
        for r in p.results:
            if r.student_id not in allowed_sids or r.course_code not in allowed_codes:
                return f"Invalid ({r.student_id}, {r.course_code})"
            if r.result == "PASS" and r.total_marks < args.pass_mark:
                return f"PASS {r.student_id} total {r.total_marks} < {args.pass_mark}"
            if r.result == "FAIL" and r.total_marks >= args.pass_mark:
                return f"FAIL {r.student_id} total {r.total_marks} >= {args.pass_mark}"
            if r.result in {"ABSENT", "DETAINED"} and r.external_marks != 0:
                return f"{r.result} {r.student_id} external_marks must be 0"
            by_key[(r.student_id, r.course_code)] = r
        for k, exp_res, exp_tot in [
            (("S1003", "CS104"), "FAIL", 34),
            (("S1004", "CS104"), "DETAINED", None),
            (("S1008", "CS104"), "FAIL", None),
            (("S1009", "CS104"), "ABSENT", None),
        ]:
            if k not in by_key or by_key[k].result != exp_res:
                return f"Missing/wrong edge case {k}: expected {exp_res}, got {by_key.get(k)}"
            if exp_tot is not None and by_key[k].total_marks != exp_tot:
                return f"{k} total_marks must be {exp_tot}"
        missing = allowed_sids - {r.student_id for r in p.results}
        if missing:
            return f"Missing CSE students in results: {sorted(missing)}"
        return None

    res_cse_payload, r1_calls, r1_toks = generate_validated(
        base_url=args.base_url,
        model=args.model,
        system_prompt=system_prompt,
        user_prompt=res_cse_prompt,
        schema_cls=ResultBatchPayload,
        extra_check=_check_res_cse,
        temperature=args.temperature,
        seed=args.seed + 50,
        max_retries=args.max_retries,
        error_log=error_log,
        step_name="results_cse",
    )
    total_calls += r1_calls
    total_tokens += r1_toks

    res_dsa_prompt = (
        'Return JSON: {"results": [{"student_id": str, "course_code": str, "exam_session": "2026-MAY", '
        '"exam_type": "REGULAR", "internal_marks": int, "external_marks": int, '
        '"total_marks": int, "max_marks": 100, "result": "PASS"|"FAIL"|"ABSENT"|"DETAINED"}]}.\n'
        "Generate exactly 17 rows (one in DA201 for every student S1017..S1032, plus S1023 in DA203).\n"
        "STRICT RULES: total_marks = internal_marks + external_marks; PASS >= 35; FAIL < 35.\n"
        "- S1023, DA201: internal=14, external=16, total=30, result=\"FAIL\"\n"
        "- S1023, DA203: internal=12, external=15, total=27, result=\"FAIL\"\n"
        "- All other students S1017..S1032 (except S1023) in DA201: result=\"PASS\", internal 22-38, external 32-52, total = internal + external."
    )

    def _check_res_dsa(p: ResultBatchPayload) -> str | None:
        allowed_sids = {f"S{i}" for i in range(1017, 1033)}
        allowed_codes = {"DA201", "DA203", "DA204", "DA207"}
        for r in p.results:
            if r.student_id not in allowed_sids or r.course_code not in allowed_codes:
                return f"Invalid ({r.student_id}, {r.course_code})"
            if r.result == "PASS" and r.total_marks < args.pass_mark:
                return f"PASS {r.student_id} total < {args.pass_mark}"
            if r.result == "FAIL" and r.total_marks >= args.pass_mark:
                return f"FAIL {r.student_id} total >= {args.pass_mark}"
        missing = allowed_sids - {r.student_id for r in p.results}
        if missing:
            return f"Missing DSA students in results: {sorted(missing)}"
        return None

    res_dsa_payload, r2_calls, r2_toks = generate_validated(
        base_url=args.base_url,
        model=args.model,
        system_prompt=system_prompt,
        user_prompt=res_dsa_prompt,
        schema_cls=ResultBatchPayload,
        extra_check=_check_res_dsa,
        temperature=args.temperature,
        seed=args.seed + 60,
        max_retries=args.max_retries,
        error_log=error_log,
        step_name="results_dsa",
    )
    total_calls += r2_calls
    total_tokens += r2_toks

    attendance_all = att_cse_payload.attendance + att_dsa_payload.attendance  # type: ignore[attr-defined]
    results_all = res_cse_payload.results + res_dsa_payload.results  # type: ignore[attr-defined]

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(
        out_dir / "students.csv",
        list(ANNEX_C_REQUIRED_COLUMNS["students"]),
        [s.model_dump() for s in students],
    )
    _write_csv(
        out_dir / "courses.csv",
        list(ANNEX_C_REQUIRED_COLUMNS["courses"]),
        [c.model_dump() for c in courses],
    )
    _write_csv(
        out_dir / "attendance.csv",
        list(ANNEX_C_REQUIRED_COLUMNS["attendance"]),
        [a.model_dump() for a in attendance_all],
    )
    _write_csv(
        out_dir / "results.csv",
        list(ANNEX_C_REQUIRED_COLUMNS["results"]),
        [r.model_dump() for r in results_all],
    )

    meta = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "ollama_base_url": args.base_url,
        "temperature": args.temperature,
        "seed": args.seed,
        "total_llm_calls": total_calls,
        "total_tokens": total_tokens,
        "errors_caught_and_retried": error_log,
        "row_counts": {
            "students": len(students),
            "courses": len(courses),
            "attendance": len(attendance_all),
            "results": len(results_all),
        },
    }
    (out_dir / "generation_metadata.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )

    prompts_doc = [
        "# Verbatim LLM Prompts Used for Synthetic Student Data Generation",
        "",
        f"- **Model:** `{args.model}` (local Ollama)",
        f"- **Temperature:** `{args.temperature}`",
        f"- **Seed:** `{args.seed}`",
        f"- **Total LLM Calls:** `{total_calls}`",
        f"- **Total Tokens:** `{total_tokens}`",
        f"- **Generated At:** `{meta['generated_at']}`",
        "",
        "## System Prompt",
        "```text",
        system_prompt,
        "```",
        "",
        "## Prompt 1 — Official DTU 2025 Courses (`courses.csv`)",
        "```text",
        courses_prompt,
        "```",
        "",
        "## Prompt 2 — B.Tech CSE Students (`S1001`–`S1016`)",
        "```text",
        students_cse_prompt,
        "```",
        "",
        "## Prompt 3 — B.Tech CSE (DSA) Students (`S1017`–`S1032`)",
        "```text",
        students_dsa_prompt,
        "```",
        "",
        "## Prompt 4A — B.Tech CSE Attendance Records",
        "```text",
        att_cse_prompt,
        "```",
        "",
        "## Prompt 4B — B.Tech CSE (DSA) Attendance Records",
        "```text",
        att_dsa_prompt,
        "```",
        "",
        "## Prompt 5A — B.Tech CSE Exam Results",
        "```text",
        res_cse_prompt,
        "```",
        "",
        "## Prompt 5B — B.Tech CSE (DSA) Exam Results",
        "```text",
        res_dsa_prompt,
        "```",
    ]
    (out_dir / "prompts.md").write_text("\n".join(prompts_doc) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
