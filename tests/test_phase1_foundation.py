"""Phase 1 foundation tests: Annex C SQLite schema, constraints, validator, and judge CSV loader."""

from __future__ import annotations

import csv
import sqlite3
from pathlib import Path

import pytest

from app.db.database import db_session, init_db
from app.db.schema import ANNEX_B_REQUIRED_FIELDS, ANNEX_C_REQUIRED_COLUMNS
from scripts.init_db import seed_rules_from_csv, seed_sources_from_csv
from scripts.load_students import load_directory
from scripts.validate_data import _load_tables_from_csv_dir, validate_dataset, validate_source_register


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def test_annex_c_exact_schema_tables_and_columns(tmp_path: Path) -> None:
    db_path = init_db(tmp_path / "test.db")
    conn = sqlite3.connect(str(db_path))
    try:
        tables = {
            r[0]
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        for required_table, required_cols in ANNEX_C_REQUIRED_COLUMNS.items():
            assert required_table in tables, f"Missing Annex C table: {required_table}"
            actual_cols = [
                r[1] for r in conn.execute(f"PRAGMA table_info({required_table})").fetchall()
            ]
            for col in required_cols:
                assert col in actual_cols, f"Missing required column {required_table}.{col}"

        # Attendance % must NEVER be stored
        att_cols = [r[1] for r in conn.execute("PRAGMA table_info(attendance)").fetchall()]
        assert not any("pct" in c.lower() or "percent" in c.lower() for c in att_cols)

        # Supporting tables for Annex B, R10/Annex D, and Decision #2 rule auditability
        assert {"sources", "audit_logs", "rule_audit_logs"}.issubset(tables)
    finally:
        conn.close()


def test_sqlite_check_constraints_reject_invalid_data(tmp_path: Path) -> None:
    db_path = init_db(tmp_path / "constraints.db")

    # Invalid student_id format
    with pytest.raises(sqlite3.IntegrityError):
        with db_session(db_path) as conn:
            conn.execute(
                "INSERT INTO students VALUES ('BAD1', 'Test User', 'B.Tech CSE', 2023, 5, 8.0, 0)"
            )

    # Seed valid student & course for attendance/results constraint tests
    with db_session(db_path) as conn:
        conn.execute(
            "INSERT INTO students VALUES ('S1001', 'Aarav Sharma', 'B.Tech CSE', 2023, 5, 8.2, 0)"
        )
        conn.execute(
            "INSERT INTO courses VALUES ('CO201', 'Data Structures', 'B.Tech CSE', 3, 4)"
        )

    # attended > held must fail
    with pytest.raises(sqlite3.IntegrityError):
        with db_session(db_path) as conn:
            conn.execute("INSERT INTO attendance VALUES ('S1001', 'CO201', 40, 41)")

    # total_marks != internal + external must fail
    with pytest.raises(sqlite3.IntegrityError):
        with db_session(db_path) as conn:
            conn.execute(
                "INSERT INTO results VALUES ('S1001', 'CO201', '2026-MAY', 'REGULAR', 20, 30, 55, 100, 'PASS')"
            )


def test_judge_csv_loader_idempotent_with_reserved_ids(tmp_path: Path) -> None:
    db_path = init_db(tmp_path / "judge_load.db")

    # Pre-existing team student
    with db_session(db_path) as conn:
        conn.execute(
            "INSERT INTO students VALUES ('S1001', 'Existing Student', 'B.Tech CSE', 2023, 5, 7.5, 0)"
        )

    judge_dir = tmp_path / "test_students"
    _write_csv(
        judge_dir / "students.csv",
        list(ANNEX_C_REQUIRED_COLUMNS["students"]),
        [
            {
                "student_id": "S9001",
                "full_name": "Judge Test One",
                "programme": "B.Tech CSE",
                "batch_year": 2024,
                "current_semester": 4,
                "cgpa": 7.0,
                "active_backlogs": 1,
            }
        ],
    )
    _write_csv(
        judge_dir / "courses.csv",
        list(ANNEX_C_REQUIRED_COLUMNS["courses"]),
        [
            {
                "course_code": "JDG101",
                "course_name": "Judge Algorithms",
                "programme": "B.Tech CSE",
                "semester": 4,
                "credits": 4,
            }
        ],
    )
    _write_csv(
        judge_dir / "attendance.csv",
        list(ANNEX_C_REQUIRED_COLUMNS["attendance"]),
        [
            {
                "student_id": "S9001",
                "course_code": "JDG101",
                "classes_held": 40,
                "classes_attended": 30,
            }
        ],
    )
    _write_csv(
        judge_dir / "results.csv",
        list(ANNEX_C_REQUIRED_COLUMNS["results"]),
        [
            {
                "student_id": "S9001",
                "course_code": "JDG101",
                "exam_session": "2026-MAY",
                "exam_type": "REGULAR",
                "internal_marks": 15,
                "external_marks": 24,
                "total_marks": 39,
                "max_marks": 100,
                "result": "FAIL",
            }
        ],
    )

    first = load_directory(judge_dir, db_path)
    second = load_directory(judge_dir, db_path)
    assert first["students"] == 1 and second["students"] == 1
    assert first["courses"] == 1 and first["attendance"] == 1 and first["results"] == 1

    with db_session(db_path) as conn:
        ids = {r["student_id"] for r in conn.execute("SELECT student_id FROM students").fetchall()}
        assert ids == {"S1001", "S9001"}


def test_rule_seeding_enforces_source_fk_and_blocks_level_5(tmp_path: Path) -> None:
    db_path = init_db(tmp_path / "rules.db")
    sr_path = tmp_path / "source_register.csv"
    _write_csv(
        sr_path,
        list(ANNEX_B_REQUIRED_FIELDS),
        [
            {
                "doc_id": "DTU-TEST-L1",
                "title": "Test Regulation",
                "issuer": "Academic Council",
                "authority_level": 1,
                "doc_type": "regulation",
                "version": "1.0",
                "effective_from": "2024-07-01",
                "effective_to": "",
                "supersedes": "",
                "scope_programmes": "ALL",
                "scope_batches": "ALL",
                "provenance": "https://dtu.ac.in/example",
                "retrieved_on": "2026-12-21",
                "synthetic": "N",
            },
            {
                "doc_id": "UNOFFICIAL-L5",
                "title": "Student Forum Post",
                "issuer": "Unofficial Forum",
                "authority_level": 5,
                "doc_type": "unofficial",
                "version": "1.0",
                "effective_from": "2026-01-01",
                "effective_to": "",
                "supersedes": "",
                "scope_programmes": "ALL",
                "scope_batches": "ALL",
                "provenance": "synthetic",
                "retrieved_on": "2026-12-21",
                "synthetic": "Y",
            },
        ],
    )
    assert seed_sources_from_csv(sr_path, db_path) == 2

    # Valid Level 1 rule succeeds and writes audit log
    valid_rules = tmp_path / "valid_rules.csv"
    _write_csv(
        valid_rules,
        list(ANNEX_C_REQUIRED_COLUMNS["rule_registry"]),
        [
            {
                "rule_id": "ATT-MIN-01",
                "description": "Minimum 75% attendance required",
                "parameter": "min_attendance_pct",
                "operator": ">=",
                "value": "75",
                "scope_programmes": "ALL",
                "scope_batches": "ALL",
                "effective_from": "2024-07-01",
                "effective_to": "",
                "source_doc_id": "DTU-TEST-L1",
                "source_section": "Clause 1.1",
            }
        ],
    )
    assert seed_rules_from_csv(valid_rules, db_path) == 1

    with db_session(db_path) as conn:
        audit_row = conn.execute("SELECT action, validation_status FROM rule_audit_logs").fetchone()
        assert audit_row["action"] == "SEED"
        assert audit_row["validation_status"] == "VALID"

    # Level 5 rule must be rejected and audited
    bad_rules = tmp_path / "bad_rules.csv"
    _write_csv(
        bad_rules,
        list(ANNEX_C_REQUIRED_COLUMNS["rule_registry"]),
        [
            {
                "rule_id": "ATT-MIN-BAD",
                "description": "Forum rumor",
                "parameter": "min_attendance_pct",
                "operator": ">=",
                "value": "50",
                "scope_programmes": "ALL",
                "scope_batches": "ALL",
                "effective_from": "2026-01-01",
                "effective_to": "",
                "source_doc_id": "UNOFFICIAL-L5",
                "source_section": "Post 1",
            }
        ],
    )
    with pytest.raises(ValueError, match="authority level 5"):
        seed_rules_from_csv(bad_rules, db_path)


def test_validator_catches_logical_and_reserved_id_violations(tmp_path: Path) -> None:
    bad_dir = tmp_path / "bad_data"
    _write_csv(
        bad_dir / "students.csv",
        list(ANNEX_C_REQUIRED_COLUMNS["students"]),
        [
            {
                "student_id": "S9005",
                "full_name": "Reserved ID Violation",
                "programme": "B.Tech CSE",
                "batch_year": 2023,
                "current_semester": 5,
                "cgpa": 10.5,
                "active_backlogs": -1,
            }
        ],
    )
    _write_csv(
        bad_dir / "courses.csv",
        list(ANNEX_C_REQUIRED_COLUMNS["courses"]),
        [
            {
                "course_code": "JDG999",
                "course_name": "Reserved Course Violation",
                "programme": "B.Tech ME",
                "semester": 5,
                "credits": 4,
            }
        ],
    )
    _write_csv(
        bad_dir / "attendance.csv",
        list(ANNEX_C_REQUIRED_COLUMNS["attendance"]) + ["attendance_pct"],
        [
            {
                "student_id": "S9005",
                "course_code": "JDG999",
                "classes_held": 40,
                "classes_attended": 42,
                "attendance_pct": 105.0,
            }
        ],
    )
    _write_csv(
        bad_dir / "results.csv",
        list(ANNEX_C_REQUIRED_COLUMNS["results"]),
        [
            {
                "student_id": "S9005",
                "course_code": "JDG999",
                "exam_session": "2026-MAY",
                "exam_type": "REGULAR",
                "internal_marks": 10,
                "external_marks": 15,
                "total_marks": 30,
                "max_marks": 100,
                "result": "PASS",
            }
        ],
    )

    headers, tables = _load_tables_from_csv_dir(bad_dir)
    report = validate_dataset(headers, tables, allow_judge_ids=False, check_min_scale=True)
    assert not report.ok
    joined = "\n".join(report.violations)
    assert "reserved judge range S9000-S9999" in joined
    assert "reserved judge prefix JDG" in joined
    assert "forbids storing attendance percentage" in joined
    assert "out of [0, 40]" in joined
    assert "total_marks (30) != internal (10) + external (15)" in joined
    assert "result is PASS but total_marks" in joined


def test_source_register_validator_enforces_section_4_1_rules(tmp_path: Path) -> None:
    sr_path = tmp_path / "source_register.csv"
    _write_csv(
        sr_path,
        list(ANNEX_B_REQUIRED_FIELDS),
        [
            {
                "doc_id": "SYN-1",
                "title": "Synthetic 1",
                "issuer": "Synthetic",
                "authority_level": 2,
                "doc_type": "circular",
                "version": "1.0",
                "effective_from": "2026-08-01",
                "effective_to": "",
                "supersedes": "",
                "scope_programmes": "ALL",
                "scope_batches": "ALL",
                "provenance": "synthetic",
                "retrieved_on": "2026-12-21",
                "synthetic": "Y",
            },
            {
                "doc_id": "SYN-2",
                "title": "Synthetic 2",
                "issuer": "Synthetic",
                "authority_level": 4,
                "doc_type": "faq",
                "version": "1.0",
                "effective_from": "2026-08-01",
                "effective_to": "",
                "supersedes": "",
                "scope_programmes": "ALL",
                "scope_batches": "ALL",
                "provenance": "synthetic",
                "retrieved_on": "2026-12-21",
                "synthetic": "Y",
            },
            {
                "doc_id": "SYN-3",
                "title": "Synthetic 3",
                "issuer": "Synthetic",
                "authority_level": 2,
                "doc_type": "circular",
                "version": "1.0",
                "effective_from": "2026-08-01",
                "effective_to": "",
                "supersedes": "",
                "scope_programmes": "ALL",
                "scope_batches": "ALL",
                "provenance": "synthetic",
                "retrieved_on": "2026-12-21",
                "synthetic": "Y",
            },
        ],
    )
    violations, _ = validate_source_register(sr_path)
    joined = "\n".join(violations)
    assert "at least 3 genuine official documents" in joined
    assert "at most 2 synthetic documents" in joined
