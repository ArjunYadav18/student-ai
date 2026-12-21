"""Schema, logical-constraint, and Section 4.2 edge-case validator for Annex B & Annex C data.

Usage:
    python scripts/validate_data.py --dir data/synthetic/
    python scripts/validate_data.py --db data/sqlite/student_services.db
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sqlite3
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import get_settings
from app.db.schema import ANNEX_B_REQUIRED_FIELDS, ANNEX_C_REQUIRED_COLUMNS

STUDENT_ID_RE = re.compile(r"^S(\d{4})$")
ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
VALID_EXAM_TYPES = {"REGULAR", "SUPPLEMENTARY"}
VALID_RESULTS = {"PASS", "FAIL", "ABSENT", "DETAINED"}
VALID_DOC_TYPES = {"regulation", "circular", "notice", "faq", "handbook", "unofficial"}


@dataclass
class ValidationReport:
    violations: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)
    edge_cases: dict[str, list[str]] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return len(self.violations) == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": "PASS" if self.ok else "FAIL",
            "violation_count": len(self.violations),
            "violations": self.violations,
            "warnings": self.warnings,
            "summary": self.summary,
            "edge_cases": self.edge_cases,
        }


def _load_tables_from_csv_dir(csv_dir: Path) -> tuple[dict[str, list[str]], dict[str, list[dict[str, Any]]]]:
    headers: dict[str, list[str]] = {}
    tables: dict[str, list[dict[str, Any]]] = {}
    for name in ("students", "courses", "attendance", "results", "rule_registry"):
        path = csv_dir / f"{name}.csv"
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            headers[name] = list(reader.fieldnames or [])
            tables[name] = [
                row for row in reader if any((v or "").strip() for v in row.values())
            ]
    return headers, tables


def _load_tables_from_sqlite(db_path: Path) -> tuple[dict[str, list[str]], dict[str, list[dict[str, Any]]]]:
    headers: dict[str, list[str]] = {}
    tables: dict[str, list[dict[str, Any]]] = {}
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        existing = {
            r["name"]
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        for name in ("students", "courses", "attendance", "results", "rule_registry", "sources"):
            if name not in existing:
                continue
            cols = [r["name"] for r in conn.execute(f"PRAGMA table_info({name})").fetchall()]
            headers[name] = cols
            tables[name] = [dict(r) for r in conn.execute(f"SELECT * FROM {name}").fetchall()]
    finally:
        conn.close()
    return headers, tables


def validate_source_register(
    source_register_path: Path,
    documents_dir: Path | None = None,
) -> tuple[list[str], set[str]]:
    """Validate Annex B source_register.csv fields, authority levels, dates, and synthetic cap."""
    violations: list[str] = []
    doc_ids: set[str] = set()
    if not source_register_path.exists():
        violations.append(f"Source register not found: {source_register_path}")
        return violations, doc_ids

    with source_register_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = list(reader.fieldnames or [])
        missing = [col for col in ANNEX_B_REQUIRED_FIELDS if col not in fields]
        if missing:
            violations.append(f"source_register.csv missing Annex B columns: {missing}")
            return violations, doc_ids

        genuine_count = 0
        synthetic_count = 0
        for idx, row in enumerate(reader, start=2):
            if not any((v or "").strip() for v in row.values()):
                continue
            doc_id = (row.get("doc_id") or "").strip()
            if not doc_id:
                violations.append(f"source_register.csv row {idx}: empty doc_id")
                continue
            if doc_id in doc_ids:
                violations.append(f"source_register.csv row {idx}: duplicate doc_id '{doc_id}'")
            doc_ids.add(doc_id)

            try:
                auth = int(row["authority_level"])
                if not (1 <= auth <= 5):
                    violations.append(f"source_register.csv {doc_id}: authority_level {auth} not in 1..5")
            except (TypeError, ValueError):
                violations.append(f"source_register.csv {doc_id}: non-integer authority_level")

            doc_type = (row.get("doc_type") or "").strip()
            if doc_type not in VALID_DOC_TYPES:
                violations.append(f"source_register.csv {doc_id}: invalid doc_type '{doc_type}'")

            eff_from = (row.get("effective_from") or "").strip()
            eff_to = (row.get("effective_to") or "").strip()
            retrieved_on = (row.get("retrieved_on") or "").strip()
            if not ISO_DATE_RE.match(eff_from):
                violations.append(f"source_register.csv {doc_id}: invalid effective_from '{eff_from}'")
            if eff_to and not ISO_DATE_RE.match(eff_to):
                violations.append(f"source_register.csv {doc_id}: invalid effective_to '{eff_to}'")
            if eff_to and ISO_DATE_RE.match(eff_from) and ISO_DATE_RE.match(eff_to) and eff_to < eff_from:
                violations.append(f"source_register.csv {doc_id}: effective_to < effective_from")
            if not ISO_DATE_RE.match(retrieved_on):
                violations.append(f"source_register.csv {doc_id}: invalid retrieved_on '{retrieved_on}'")

            synth = (row.get("synthetic") or "").strip().upper()
            if synth == "Y":
                synthetic_count += 1
            elif synth == "N":
                genuine_count += 1
            else:
                violations.append(f"source_register.csv {doc_id}: synthetic must be Y or N, got '{synth}'")

            if not (row.get("provenance") or "").strip():
                violations.append(f"source_register.csv {doc_id}: missing provenance")

            if documents_dir is not None and "file_path" in row and (row.get("file_path") or "").strip():
                fp = Path(row["file_path"].strip())
                resolved = fp if fp.is_absolute() else (PROJECT_ROOT / fp)
                if not resolved.exists():
                    violations.append(f"source_register.csv {doc_id}: referenced file missing at {resolved}")

        if genuine_count < 3:
            violations.append(
                f"Section 4.1 requires at least 3 genuine official documents (synthetic=N); found {genuine_count}"
            )
        if synthetic_count > 2:
            violations.append(
                f"Section 4.1 allows at most 2 synthetic documents (synthetic=Y); found {synthetic_count}"
            )

    return violations, doc_ids


def validate_dataset(
    headers: dict[str, list[str]],
    tables: dict[str, list[dict[str, Any]]],
    *,
    attendance_threshold: float = 75.0,
    pass_mark: int = 40,
    placement_cgpa: float | None = 7.0,
    allow_judge_ids: bool = False,
    check_min_scale: bool = True,
    source_doc_ids: set[str] | None = None,
) -> ValidationReport:
    """Validate Annex C schema, referential & logical constraints, and Section 4.2 edge cases."""
    report = ValidationReport()

    # 1. Required tables and columns
    for tbl in ("students", "courses", "attendance", "results"):
        if tbl not in headers:
            report.violations.append(f"Missing required Annex C table: {tbl}")
            continue
        missing_cols = [c for c in ANNEX_C_REQUIRED_COLUMNS[tbl] if c not in headers[tbl]]
        if missing_cols:
            report.violations.append(f"Table '{tbl}' missing required columns: {missing_cols}")

    if "attendance" in headers:
        forbidden = [c for c in headers["attendance"] if "pct" in c.lower() or "percent" in c.lower()]
        if forbidden:
            report.violations.append(
                f"Annex C forbids storing attendance percentage in 'attendance'; found columns {forbidden}"
            )

    if "rule_registry" in headers:
        missing_cols = [
            c for c in ANNEX_C_REQUIRED_COLUMNS["rule_registry"] if c not in headers["rule_registry"]
        ]
        if missing_cols:
            report.violations.append(f"Table 'rule_registry' missing required columns: {missing_cols}")

    students_rows = tables.get("students", [])
    courses_rows = tables.get("courses", [])
    attendance_rows = tables.get("attendance", [])
    results_rows = tables.get("results", [])
    rule_rows = tables.get("rule_registry", [])

    # 2. Validate students
    student_ids: set[str] = set()
    student_programmes: set[str] = set()
    student_batches: set[int] = set()
    multi_backlog_ids: list[str] = []
    exact_cgpa_ids: list[str] = []

    for idx, row in enumerate(students_rows, start=1):
        sid = str(row.get("student_id", "")).strip()
        m = STUDENT_ID_RE.match(sid)
        if not m:
            report.violations.append(f"students[{idx}]: invalid student_id '{sid}' (expected S####)")
            continue
        if sid in student_ids:
            report.violations.append(f"students[{idx}]: duplicate student_id '{sid}'")
        student_ids.add(sid)

        num = int(m.group(1))
        if not allow_judge_ids and 9000 <= num <= 9999:
            report.violations.append(
                f"students[{idx}]: student_id '{sid}' is in reserved judge range S9000-S9999"
            )

        if not str(row.get("full_name", "")).strip():
            report.violations.append(f"students[{sid}]: empty full_name")
        prog = str(row.get("programme", "")).strip()
        if not prog:
            report.violations.append(f"students[{sid}]: empty programme")
        else:
            student_programmes.add(prog)

        try:
            batch = int(row["batch_year"])
            student_batches.add(batch)
            if not (1990 <= batch <= 2100):
                report.violations.append(f"students[{sid}]: batch_year {batch} out of range")
        except (KeyError, TypeError, ValueError):
            report.violations.append(f"students[{sid}]: invalid batch_year")

        try:
            sem = int(row["current_semester"])
            if not (1 <= sem <= 10):
                report.violations.append(f"students[{sid}]: current_semester {sem} not in 1..10")
        except (KeyError, TypeError, ValueError):
            report.violations.append(f"students[{sid}]: invalid current_semester")

        try:
            cgpa = float(row["cgpa"])
            if not (0.0 <= cgpa <= 10.0):
                report.violations.append(f"students[{sid}]: cgpa {cgpa} not in 0.00..10.00")
            elif placement_cgpa is not None and math.isclose(cgpa, placement_cgpa, abs_tol=1e-6):
                exact_cgpa_ids.append(sid)
        except (KeyError, TypeError, ValueError):
            report.violations.append(f"students[{sid}]: invalid cgpa")

        try:
            backlogs = int(row["active_backlogs"])
            if backlogs < 0:
                report.violations.append(f"students[{sid}]: negative active_backlogs ({backlogs})")
            elif backlogs >= 2:
                multi_backlog_ids.append(sid)
        except (KeyError, TypeError, ValueError):
            report.violations.append(f"students[{sid}]: invalid active_backlogs")

    # 3. Validate courses
    course_codes: set[str] = set()
    for idx, row in enumerate(courses_rows, start=1):
        code = str(row.get("course_code", "")).strip()
        if not code:
            report.violations.append(f"courses[{idx}]: empty course_code")
            continue
        if code in course_codes:
            report.violations.append(f"courses[{idx}]: duplicate course_code '{code}'")
        course_codes.add(code)

        if not allow_judge_ids and code.upper().startswith("JDG"):
            report.violations.append(
                f"courses[{idx}]: course_code '{code}' uses reserved judge prefix JDG"
            )

        if not str(row.get("course_name", "")).strip():
            report.violations.append(f"courses[{code}]: empty course_name")

        cprog = str(row.get("programme", "")).strip()
        if student_programmes and cprog not in student_programmes:
            report.violations.append(
                f"courses[{code}]: programme '{cprog}' does not match any students.programme {sorted(student_programmes)}"
            )

        try:
            sem = int(row["semester"])
            if not (1 <= sem <= 10):
                report.violations.append(f"courses[{code}]: semester {sem} not in 1..10")
        except (KeyError, TypeError, ValueError):
            report.violations.append(f"courses[{code}]: invalid semester")

        try:
            credits = int(row["credits"])
            if credits <= 0:
                report.violations.append(f"courses[{code}]: credits {credits} must be > 0")
        except (KeyError, TypeError, ValueError):
            report.violations.append(f"courses[{code}]: invalid credits")

    # 4. Validate attendance
    att_keys: set[tuple[str, str]] = set()
    exact_att_threshold_ids: list[str] = []
    one_below_att_ids: list[str] = []

    for idx, row in enumerate(attendance_rows, start=1):
        sid = str(row.get("student_id", "")).strip()
        code = str(row.get("course_code", "")).strip()
        if sid not in student_ids:
            report.violations.append(f"attendance[{idx}]: unknown student_id '{sid}'")
        if code not in course_codes:
            report.violations.append(f"attendance[{idx}]: unknown course_code '{code}'")
        if (sid, code) in att_keys:
            report.violations.append(f"attendance[{idx}]: duplicate (student_id, course_code)=({sid}, {code})")
        att_keys.add((sid, code))

        try:
            held = int(row["classes_held"])
            attended = int(row["classes_attended"])
        except (KeyError, TypeError, ValueError):
            report.violations.append(f"attendance[{sid},{code}]: non-integer held/attended")
            continue

        if held <= 0:
            report.violations.append(f"attendance[{sid},{code}]: classes_held ({held}) must be > 0")
            continue
        if attended < 0 or attended > held:
            report.violations.append(
                f"attendance[{sid},{code}]: classes_attended ({attended}) out of [0, {held}]"
            )
            continue

        pct = (attended / held) * 100.0
        next_pct = ((attended + 1) / held) * 100.0
        if math.isclose(pct, attendance_threshold, abs_tol=1e-6):
            exact_att_threshold_ids.append(f"{sid}:{code}")
        elif pct < attendance_threshold <= next_pct:
            one_below_att_ids.append(f"{sid}:{code}")

    # 5. Validate results
    near_pass_fail_ids: list[str] = []
    absent_ids: list[str] = []
    detained_ids: list[str] = []

    for idx, row in enumerate(results_rows, start=1):
        sid = str(row.get("student_id", "")).strip()
        code = str(row.get("course_code", "")).strip()
        if sid not in student_ids:
            report.violations.append(f"results[{idx}]: unknown student_id '{sid}'")
        if code not in course_codes:
            report.violations.append(f"results[{idx}]: unknown course_code '{code}'")

        exam_type = str(row.get("exam_type", "")).strip()
        if exam_type not in VALID_EXAM_TYPES:
            report.violations.append(f"results[{sid},{code}]: invalid exam_type '{exam_type}'")

        res = str(row.get("result", "")).strip()
        if res not in VALID_RESULTS:
            report.violations.append(f"results[{sid},{code}]: invalid result '{res}'")

        try:
            internal = int(row["internal_marks"])
            external = int(row["external_marks"])
            total = int(row["total_marks"])
            max_marks = int(row["max_marks"])
        except (KeyError, TypeError, ValueError):
            report.violations.append(f"results[{sid},{code}]: non-integer marks")
            continue

        if internal < 0 or external < 0 or max_marks <= 0:
            report.violations.append(f"results[{sid},{code}]: invalid marks range")
        if total != internal + external:
            report.violations.append(
                f"results[{sid},{code}]: total_marks ({total}) != internal ({internal}) + external ({external})"
            )
        if total > max_marks:
            report.violations.append(
                f"results[{sid},{code}]: total_marks ({total}) > max_marks ({max_marks})"
            )

        scaled_pass = pass_mark * (max_marks / 100.0)
        if res == "PASS" and total < scaled_pass:
            report.violations.append(
                f"results[{sid},{code}]: result is PASS but total_marks ({total}) < pass mark ({scaled_pass:.1f})"
            )
        elif res == "ABSENT":
            absent_ids.append(f"{sid}:{code}")
            if external != 0:
                report.violations.append(
                    f"results[{sid},{code}]: result is ABSENT but external_marks ({external}) != 0"
                )
        elif res == "DETAINED":
            detained_ids.append(f"{sid}:{code}")
            if external != 0:
                report.violations.append(
                    f"results[{sid},{code}]: result is DETAINED but external_marks ({external}) != 0"
                )
        elif res == "FAIL":
            if total >= scaled_pass:
                # Could be a component failure, flag as warning only if external is very low; otherwise violation
                if external > 0 and (external / max_marks) >= 0.30:
                    report.violations.append(
                        f"results[{sid},{code}]: result is FAIL but total_marks ({total}) >= pass mark ({scaled_pass:.1f})"
                    )
            if (scaled_pass - 3.0) <= total < scaled_pass:
                near_pass_fail_ids.append(f"{sid}:{code}")

    # 6. Validate rule_registry referential integrity if present
    known_sources = set(source_doc_ids or set())
    if "sources" in tables:
        known_sources.update(str(r.get("doc_id", "")).strip() for r in tables["sources"])

    for idx, row in enumerate(rule_rows, start=1):
        rid = str(row.get("rule_id", "")).strip()
        sdoc = str(row.get("source_doc_id", "")).strip()
        ssec = str(row.get("source_section", "")).strip()
        if not rid:
            report.violations.append(f"rule_registry[{idx}]: empty rule_id")
        if not ssec:
            report.violations.append(f"rule_registry[{rid}]: empty source_section")
        if known_sources and sdoc not in known_sources:
            report.violations.append(
                f"rule_registry[{rid}]: source_doc_id '{sdoc}' not found in Source Register"
            )

    # 7. Section 4.2 minimum scale and deliberate edge cases
    report.summary = {
        "students_count": len(student_ids),
        "programmes": sorted(student_programmes),
        "batches": sorted(student_batches),
        "courses_count": len(course_codes),
        "attendance_rows": len(attendance_rows),
        "results_rows": len(results_rows),
        "rule_registry_rows": len(rule_rows),
    }
    report.edge_cases = {
        "attendance_exact_threshold": exact_att_threshold_ids,
        "attendance_one_class_below": one_below_att_ids,
        "failed_just_below_pass_mark": near_pass_fail_ids,
        "absent_result": absent_ids,
        "detained_student": detained_ids,
        "multiple_backlogs": multi_backlog_ids,
        "cgpa_exact_placement_cutoff": exact_cgpa_ids,
    }

    if check_min_scale:
        if len(student_ids) < 30:
            report.violations.append(f"Section 4.2 requires >= 30 students; found {len(student_ids)}")
        if len(student_programmes) < 2:
            report.violations.append(
                f"Section 4.2 requires >= 2 programmes; found {len(student_programmes)}"
            )
        if len(student_batches) < 2:
            report.violations.append(
                f"Section 4.2 requires >= 2 batches; found {len(student_batches)}"
            )
        if len(course_codes) < 6:
            report.violations.append(f"Section 4.2 requires >= 6 courses; found {len(course_codes)}")

        required_edge_cases = [
            "attendance_exact_threshold",
            "attendance_one_class_below",
            "failed_just_below_pass_mark",
            "absent_result",
            "detained_student",
            "multiple_backlogs",
        ]
        if placement_cgpa is not None:
            required_edge_cases.append("cgpa_exact_placement_cutoff")

        for ec in required_edge_cases:
            if not report.edge_cases[ec]:
                report.violations.append(f"Section 4.2 missing required edge case: {ec}")

    return report


def main() -> int:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Validate Annex C student data and Annex B source register.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--dir", type=Path, help="Directory of CSV files to validate")
    group.add_argument("--db", type=Path, help="SQLite database file to validate")
    parser.add_argument("--source-register", type=Path, default=None, help="Optional Annex B source_register.csv")
    parser.add_argument("--attendance-threshold", type=float, default=75.0)
    parser.add_argument("--pass-mark", type=int, default=40)
    parser.add_argument("--placement-cgpa", type=float, default=7.0)
    parser.add_argument("--allow-judge-ids", action="store_true")
    parser.add_argument("--skip-min-scale", action="store_true")
    parser.add_argument("--out", type=Path, default=None, help="Optional file path to write JSON report (UTF-8, no BOM)")
    args = parser.parse_args()

    source_violations: list[str] = []
    source_doc_ids: set[str] | None = None
    if args.source_register is not None:
        source_violations, source_doc_ids = validate_source_register(
            args.source_register,
            documents_dir=settings.documents_dir,
        )

    if args.dir is not None:
        headers, tables = _load_tables_from_csv_dir(args.dir)
    else:
        headers, tables = _load_tables_from_sqlite(args.db)

    report = validate_dataset(
        headers,
        tables,
        attendance_threshold=args.attendance_threshold,
        pass_mark=args.pass_mark,
        placement_cgpa=args.placement_cgpa,
        allow_judge_ids=args.allow_judge_ids,
        check_min_scale=not args.skip_min_scale,
        source_doc_ids=source_doc_ids,
    )
    report.violations = source_violations + report.violations
    rendered = json.dumps(report.to_dict(), indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
