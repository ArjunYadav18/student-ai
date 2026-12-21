"""Phase 1 corpus-dependent acceptance tests: DTU corpus, source register, rule registry, synthetic kit, and SQLite DB."""

from __future__ import annotations

import csv
import json
import shutil
import sqlite3
from pathlib import Path

from app.db.schema import ANNEX_B_REQUIRED_FIELDS, ANNEX_C_REQUIRED_COLUMNS
from scripts.load_students import load_directory
from scripts.validate_data import (
    _load_tables_from_csv_dir,
    _load_tables_from_sqlite,
    validate_dataset,
    validate_source_register,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DOCS_DIR = DATA_DIR / "documents"
SYNTH_DIR = DATA_DIR / "synthetic"
SOURCE_REGISTER = DATA_DIR / "source_register.csv"
MANIFEST_PATH = DATA_DIR / "document_manifest.json"
RULES_SEED = DATA_DIR / "rule_registry_seed.csv"
DB_PATH = DATA_DIR / "sqlite" / "student_services.db"
DATA_CARD = PROJECT_ROOT / "docs" / "data_card.md"


def test_dtu_corpus_and_source_register_integrity() -> None:
    violations, doc_ids = validate_source_register(SOURCE_REGISTER, documents_dir=DOCS_DIR)
    assert violations == [], f"Source register violations: {violations}"
    assert len(doc_ids) >= 3

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    with SOURCE_REGISTER.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        assert list(reader.fieldnames or []) == list(ANNEX_B_REQUIRED_FIELDS)
        rows = list(reader)

    genuine = [r for r in rows if r["synthetic"] == "N"]
    synthetic = [r for r in rows if r["synthetic"] == "Y"]
    assert len(genuine) >= 3, "Must have at least 3 genuine official DTU documents"
    assert len(synthetic) <= 2, "May have at most 2 synthetic documents"

    by_id = {r["doc_id"]: r for r in rows}

    # Verify every genuine DTU document exists on disk as a real PDF with dtu.ac.in provenance
    for r in genuine:
        assert "dtu.ac.in" in r["provenance"].lower()
        fp = PROJECT_ROOT / manifest[r["doc_id"]]["file_path"]
        assert fp.exists() and fp.suffix.lower() == ".pdf"
        assert fp.stat().st_size > 10_000

    # Verify historical circular is explicitly bounded and NOT assumed current
    assert by_id["DTU-CIRC-ATT-2022-09"]["effective_from"] == "2022-09-16"
    assert by_id["DTU-CIRC-ATT-2022-09"]["effective_to"] == "2022-09-23"

    # Verify synthetic documents are clearly watermarked and never disguised as official DTU policies
    for r in synthetic:
        fp = PROJECT_ROOT / manifest[r["doc_id"]]["file_path"]
        assert fp.exists()
        content = fp.read_text(encoding="utf-8")
        assert "NOT AN OFFICIAL DTU" in content.upper()
        assert "SYNTHETIC" in r["title"].upper()


def test_seeded_sqlite_database_passes_all_annex_c_and_section_4_2_checks() -> None:
    assert DB_PATH.exists(), f"Seeded SQLite database missing at {DB_PATH}"

    _, doc_ids = validate_source_register(SOURCE_REGISTER)
    headers, tables = _load_tables_from_sqlite(DB_PATH)
    report = validate_dataset(
        headers,
        tables,
        attendance_threshold=75.0,
        pass_mark=35,
        placement_cgpa=7.0,
        allow_judge_ids=False,
        check_min_scale=True,
        source_doc_ids=doc_ids,
    )
    assert report.ok, f"SQLite validation failed: {report.violations}"
    assert report.summary["students_count"] >= 30
    assert len(report.summary["programmes"]) >= 2
    assert len(report.summary["batches"]) >= 2
    assert report.summary["courses_count"] >= 6

    # All 32 synthetic student full names must be unique
    names = [r["full_name"] for r in tables["students"]]
    assert len(names) == len(set(names)), "Duplicate synthetic student names detected"


def test_synthetic_csv_directory_passes_validator_cleanly() -> None:
    _, doc_ids = validate_source_register(SOURCE_REGISTER)
    headers, tables = _load_tables_from_csv_dir(SYNTH_DIR)
    report = validate_dataset(
        headers,
        tables,
        attendance_threshold=75.0,
        pass_mark=35,
        placement_cgpa=7.0,
        allow_judge_ids=False,
        check_min_scale=True,
        source_doc_ids=doc_ids,
    )
    assert report.ok, f"Synthetic CSV validation failed: {report.violations}"


def test_rule_registry_traceability_and_audit_trail() -> None:
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    try:
        rules = conn.execute(
            """
            SELECT r.*, s.authority_level, s.synthetic, s.provenance
            FROM rule_registry r
            JOIN sources s ON r.source_doc_id = s.doc_id
            """
        ).fetchall()
        assert len(rules) >= 15

        # Every rule must be linked to an authority level 1-4 source with explicit section/page citation
        for row in rules:
            assert 1 <= int(row["authority_level"]) <= 4
            assert row["source_section"].strip() != ""
            assert row["provenance"].strip() != ""

        # Verify core genuine DTU rules trace to DTU-BTECH-ORD-2025
        by_id = {r["rule_id"]: dict(r) for r in rules}
        assert by_id["DTU-ATT-MIN-01"]["value"] == "75"
        assert by_id["DTU-ATT-MIN-01"]["source_doc_id"] == "DTU-BTECH-ORD-2025"
        assert "R.1(B).22" in by_id["DTU-ATT-MIN-01"]["source_section"]

        assert by_id["DTU-PASS-TOTAL-01"]["value"] == "35"
        assert "R.1(B).17" in by_id["DTU-PASS-TOTAL-01"]["source_section"]

        assert by_id["DTU-SEMAWAY-CGPA-01"]["value"] == "7.0"
        assert "Annexure-I" in by_id["DTU-SEMAWAY-CGPA-01"]["source_section"]

        # Verify every seeded rule has a valid audit entry in rule_audit_logs
        audits = conn.execute(
            "SELECT DISTINCT rule_id FROM rule_audit_logs WHERE action = 'SEED' AND validation_status = 'VALID'"
        ).fetchall()
        audited_rule_ids = {r["rule_id"] for r in audits}
        for rid in by_id:
            assert rid in audited_rule_ids, f"Missing SEED audit log for rule {rid}"
    finally:
        conn.close()


def test_synthetic_data_kit_reproducibility_and_annex_e_card() -> None:
    prompts_path = SYNTH_DIR / "prompts.md"
    meta_path = SYNTH_DIR / "generation_metadata.json"
    val_out_path = SYNTH_DIR / "validation_output.txt"

    assert prompts_path.exists() and prompts_path.stat().st_size > 500
    assert meta_path.exists()
    assert val_out_path.exists()
    assert DATA_CARD.exists()

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["model"] == "llama3.1:8b"
    assert isinstance(meta["seed"], int)
    assert meta["total_llm_calls"] >= 1
    assert meta["row_counts"]["students"] >= 30

    val_out = json.loads(val_out_path.read_text(encoding="utf-8"))
    assert val_out["status"] == "PASS"
    assert val_out["violation_count"] == 0

    card_text = DATA_CARD.read_text(encoding="utf-8")
    for required_field in (
        "Purpose",
        "Generator",
        "Prompts",
        "Schema enforcement",
        "Row counts and distributions",
        "Edge cases included",
        "Validation results",
        "What the LLM got wrong",
        "Known limitations",
    ):
        assert required_field in card_text, f"Annex E data card missing field: {required_field}"


def test_judge_loader_against_copy_of_seeded_phase1_db(tmp_path: Path) -> None:
    db_copy = tmp_path / "phase1_copy.db"
    shutil.copy2(DB_PATH, db_copy)

    judge_dir = tmp_path / "judge_csvs"
    judge_dir.mkdir()

    def _dump(name: str, cols: tuple[str, ...], rows: list[dict[str, object]]) -> None:
        with (judge_dir / name).open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(cols))
            w.writeheader()
            w.writerows(rows)

    _dump(
        "students.csv",
        ANNEX_C_REQUIRED_COLUMNS["students"],
        [
            {
                "student_id": "S9001",
                "full_name": "Judge Student Alpha",
                "programme": "B.Tech CSE",
                "batch_year": 2024,
                "current_semester": 4,
                "cgpa": 7.0,
                "active_backlogs": 0,
            }
        ],
    )
    _dump(
        "courses.csv",
        ANNEX_C_REQUIRED_COLUMNS["courses"],
        [
            {
                "course_code": "JDG101",
                "course_name": "Judge Evaluation Course",
                "programme": "B.Tech CSE",
                "semester": 4,
                "credits": 4,
            }
        ],
    )
    _dump(
        "attendance.csv",
        ANNEX_C_REQUIRED_COLUMNS["attendance"],
        [
            {
                "student_id": "S9001",
                "course_code": "JDG101",
                "classes_held": 40,
                "classes_attended": 30,
            }
        ],
    )

    loaded = load_directory(judge_dir, db_copy)
    assert loaded["students"] == 1
    assert loaded["courses"] == 1
    assert loaded["attendance"] == 1

    conn = sqlite3.connect(str(db_copy))
    try:
        total_students = conn.execute("SELECT COUNT(*) FROM students").fetchone()[0]
        total_rules = conn.execute("SELECT COUNT(*) FROM rule_registry").fetchone()[0]
        assert total_students == 33  # 32 team students + 1 judge student
        assert total_rules == 19     # pre-seeded DTU + eval rules intact
    finally:
        conn.close()
