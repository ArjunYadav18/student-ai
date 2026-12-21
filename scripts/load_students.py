"""Judge-ready idempotent CSV loader for the fixed Annex C SQLite schema.

Usage:
    python scripts/load_students.py --dir test_students/ [--db data/sqlite/student_services.db]

Supports loading any subset of:
    - source_register.csv (optional, if new rule_registry rows reference new sources)
    - students.csv
    - courses.csv
    - attendance.csv
    - results.csv
    - rule_registry.csv (optional)

Explicitly permits reserved judge IDs (student_id S9000-S9999 and course_code JDG*).
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import get_settings
from app.db.database import db_session, init_db
from scripts.init_db import seed_rules_from_csv, seed_sources_from_csv

STUDENT_ID_RE = re.compile(r"^S\d{4}$")


class StudentRow(BaseModel):
    student_id: str
    full_name: str = Field(min_length=1)
    programme: str = Field(min_length=1)
    batch_year: int = Field(ge=1990, le=2100)
    current_semester: int = Field(ge=1, le=10)
    cgpa: float = Field(ge=0.0, le=10.0)
    active_backlogs: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_student_id(self) -> "StudentRow":
        self.student_id = self.student_id.strip()
        self.full_name = self.full_name.strip()
        self.programme = self.programme.strip()
        if not STUDENT_ID_RE.match(self.student_id):
            raise ValueError(f"Invalid student_id '{self.student_id}'; expected S followed by 4 digits")
        return self


class CourseRow(BaseModel):
    course_code: str = Field(min_length=1)
    course_name: str = Field(min_length=1)
    programme: str = Field(min_length=1)
    semester: int = Field(ge=1, le=10)
    credits: int = Field(gt=0)

    @model_validator(mode="after")
    def strip_fields(self) -> "CourseRow":
        self.course_code = self.course_code.strip()
        self.course_name = self.course_name.strip()
        self.programme = self.programme.strip()
        return self


class AttendanceRow(BaseModel):
    student_id: str
    course_code: str = Field(min_length=1)
    classes_held: int = Field(gt=0)
    classes_attended: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_bounds(self) -> "AttendanceRow":
        self.student_id = self.student_id.strip()
        self.course_code = self.course_code.strip()
        if not STUDENT_ID_RE.match(self.student_id):
            raise ValueError(f"Invalid student_id '{self.student_id}'")
        if self.classes_attended > self.classes_held:
            raise ValueError(
                f"classes_attended ({self.classes_attended}) > classes_held ({self.classes_held})"
            )
        return self


class ResultRow(BaseModel):
    student_id: str
    course_code: str = Field(min_length=1)
    exam_session: str = Field(min_length=1)
    exam_type: Literal["REGULAR", "SUPPLEMENTARY"]
    internal_marks: int = Field(ge=0)
    external_marks: int = Field(ge=0)
    total_marks: int = Field(ge=0)
    max_marks: int = Field(gt=0)
    result: Literal["PASS", "FAIL", "ABSENT", "DETAINED"]

    @model_validator(mode="after")
    def validate_marks(self) -> "ResultRow":
        self.student_id = self.student_id.strip()
        self.course_code = self.course_code.strip()
        self.exam_session = self.exam_session.strip()
        if not STUDENT_ID_RE.match(self.student_id):
            raise ValueError(f"Invalid student_id '{self.student_id}'")
        if self.total_marks != self.internal_marks + self.external_marks:
            raise ValueError(
                f"total_marks ({self.total_marks}) != internal ({self.internal_marks}) + external ({self.external_marks})"
            )
        if self.total_marks > self.max_marks:
            raise ValueError(f"total_marks ({self.total_marks}) > max_marks ({self.max_marks})")
        return self


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            return []
        return [row for row in reader if any((v or "").strip() for v in row.values())]


def load_directory(csv_dir: Path, db_path: Path) -> dict[str, int]:
    """Validate and idempotently upsert Annex C CSV files from csv_dir into db_path."""
    if not csv_dir.exists() or not csv_dir.is_dir():
        raise FileNotFoundError(f"CSV directory not found: {csv_dir}")

    init_db(db_path)
    counts: dict[str, int] = {
        "sources": 0,
        "students": 0,
        "courses": 0,
        "attendance": 0,
        "results": 0,
        "rule_registry": 0,
    }

    source_csv = csv_dir / "source_register.csv"
    if source_csv.exists():
        counts["sources"] = seed_sources_from_csv(source_csv, db_path)

    students_csv = csv_dir / "students.csv"
    courses_csv = csv_dir / "courses.csv"
    attendance_csv = csv_dir / "attendance.csv"
    results_csv = csv_dir / "results.csv"
    rules_csv = csv_dir / "rule_registry.csv"

    parsed_students = [StudentRow.model_validate(r) for r in _read_csv_rows(students_csv)] if students_csv.exists() else []
    parsed_courses = [CourseRow.model_validate(r) for r in _read_csv_rows(courses_csv)] if courses_csv.exists() else []
    parsed_attendance = [AttendanceRow.model_validate(r) for r in _read_csv_rows(attendance_csv)] if attendance_csv.exists() else []
    parsed_results = [ResultRow.model_validate(r) for r in _read_csv_rows(results_csv)] if results_csv.exists() else []

    with db_session(db_path) as conn:
        for s in parsed_students:
            conn.execute(
                """
                INSERT INTO students (
                    student_id, full_name, programme, batch_year,
                    current_semester, cgpa, active_backlogs
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(student_id) DO UPDATE SET
                    full_name = excluded.full_name,
                    programme = excluded.programme,
                    batch_year = excluded.batch_year,
                    current_semester = excluded.current_semester,
                    cgpa = excluded.cgpa,
                    active_backlogs = excluded.active_backlogs
                """,
                (
                    s.student_id,
                    s.full_name,
                    s.programme,
                    s.batch_year,
                    s.current_semester,
                    s.cgpa,
                    s.active_backlogs,
                ),
            )
            counts["students"] += 1

        for c in parsed_courses:
            conn.execute(
                """
                INSERT INTO courses (
                    course_code, course_name, programme, semester, credits
                ) VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(course_code) DO UPDATE SET
                    course_name = excluded.course_name,
                    programme = excluded.programme,
                    semester = excluded.semester,
                    credits = excluded.credits
                """,
                (c.course_code, c.course_name, c.programme, c.semester, c.credits),
            )
            counts["courses"] += 1

        for a in parsed_attendance:
            conn.execute(
                """
                INSERT INTO attendance (
                    student_id, course_code, classes_held, classes_attended
                ) VALUES (?, ?, ?, ?)
                ON CONFLICT(student_id, course_code) DO UPDATE SET
                    classes_held = excluded.classes_held,
                    classes_attended = excluded.classes_attended
                """,
                (a.student_id, a.course_code, a.classes_held, a.classes_attended),
            )
            counts["attendance"] += 1

        for r in parsed_results:
            conn.execute(
                """
                INSERT INTO results (
                    student_id, course_code, exam_session, exam_type,
                    internal_marks, external_marks, total_marks, max_marks, result
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(student_id, course_code, exam_session, exam_type) DO UPDATE SET
                    internal_marks = excluded.internal_marks,
                    external_marks = excluded.external_marks,
                    total_marks = excluded.total_marks,
                    max_marks = excluded.max_marks,
                    result = excluded.result
                """,
                (
                    r.student_id,
                    r.course_code,
                    r.exam_session,
                    r.exam_type,
                    r.internal_marks,
                    r.external_marks,
                    r.total_marks,
                    r.max_marks,
                    r.result,
                ),
            )
            counts["results"] += 1

    if rules_csv.exists():
        counts["rule_registry"] = seed_rules_from_csv(rules_csv, db_path)

    return counts


def main() -> int:
    settings = get_settings()
    parser = argparse.ArgumentParser(
        description="Load student/course/attendance/results CSVs in Annex C schema into SQLite."
    )
    parser.add_argument(
        "--dir",
        type=Path,
        required=True,
        help="Directory containing Annex C CSV files (e.g., test_students/)",
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=settings.sqlite_path,
        help="Target SQLite database path",
    )
    args = parser.parse_args()

    counts = load_directory(args.dir, args.db)
    print(json.dumps({"status": "ok", "db": str(args.db), "loaded": counts}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
