"""Phase 3 tests: Deterministic academic tools, Annex A precedence integration, what-if simulations, and edge cases."""

from __future__ import annotations

import shutil
import sqlite3
from pathlib import Path

from app.ingestion.service import IngestionService
from app.retrieval.vector_store import ChromaVectorStore, DeterministicHashEmbeddingProvider
from app.security.context import RequestContext
from app.tools.academic_tools import (
    calculate_attendance_needed,
    check_exam_eligibility,
    check_program_eligibility,
    check_supplementary_or_makeup_eligibility,
    get_applicable_rule,
    get_attendance,
    get_exam_results,
    get_student_profile,
    list_student_courses,
    simulate_what_if,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROD_DB = PROJECT_ROOT / "data" / "sqlite" / "student_services.db"


def test_profile_courses_attendance_and_results_deterministic() -> None:
    ctx = RequestContext(student_id="S1001", as_of_date="2026-12-21")

    prof = get_student_profile(ctx, db_path=PROD_DB)
    assert prof.status == "ok"
    assert prof.output["student_id"] == "S1001"
    assert prof.output["programme"] == "B.Tech CSE"
    assert prof.output["batch_year"] == 2023
    assert "full_name" not in prof.output  # R7 PII minimization

    courses = list_student_courses(ctx, db_path=PROD_DB)
    assert courses.status == "ok"
    assert courses.output["count"] >= 6

    att = get_attendance(ctx, course_query="Data Structures", db_path=PROD_DB)
    assert att.status == "ok"
    assert att.output["course_code"] == "CS104"
    assert att.output["classes_held"] == 40
    assert att.output["classes_attended"] == 30
    assert att.output["attendance_pct"] == 75.0  # computed dynamically

    res = get_exam_results(RequestContext(student_id="S1003", as_of_date="2026-12-21"), course_query="CS104", db_path=PROD_DB)
    assert res.status == "ok"
    row = res.output["results"][0]
    assert row["total_marks"] == 34
    assert row["result"] == "FAIL"


def test_exam_eligibility_all_edge_cases_and_temporal_precedence() -> None:
    # S1001: exact 75.0% -> ELIGIBLE under genuine DTU R.1(B).22(ii)
    r_exact = check_exam_eligibility(
        RequestContext(student_id="S1001", as_of_date="2026-12-21"),
        course_query="CS104",
        db_path=PROD_DB,
    )
    assert r_exact.status == "ok"
    assert r_exact.output["result"] == "ELIGIBLE"
    assert r_exact.output["rule_id"] == "DTU-ATT-MIN-01"
    assert any(c["doc_id"] == "DTU-BTECH-ORD-2025" and c["page"] == 25 for c in r_exact.citations)

    # S1002: 29/40 = 72.5% (1 class below 75%) -> CONDONATION_REQUIRED_DEAN (65%-74.99% band)
    r_below = check_exam_eligibility(
        RequestContext(student_id="S1002", as_of_date="2026-12-21"),
        course_query="CS104",
        db_path=PROD_DB,
    )
    assert r_below.status == "ok"
    assert r_below.output["result"] == "CONDONATION_REQUIRED_DEAN"
    assert r_below.output["rule_id"] == "DTU-ATT-COND-DEAN-01"

    # S1004: 22/40 = 55.0%, DETAINED -> NOT_ELIGIBLE
    r_detained = check_exam_eligibility(
        RequestContext(student_id="S1004", as_of_date="2026-12-21"),
        course_query="CS104",
        db_path=PROD_DB,
    )
    assert r_detained.status == "ok"
    assert r_detained.output["result"] == "NOT_ELIGIBLE"

    # S1010 (batch 2024, 31/40 = 77.5%):
    # - On 2026-12-21: ELIGIBLE under genuine DTU 75%, with 2027 synthetic fixture in upcoming_changes
    r_2024_today = check_exam_eligibility(
        RequestContext(student_id="S1010", as_of_date="2026-12-21"),
        course_query="CS104",
        db_path=PROD_DB,
    )
    assert r_2024_today.output["result"] == "ELIGIBLE"
    assert r_2024_today.output["required_min_pct"] == 75.0
    assert any(u["doc_id"] == "SYN-EVAL-CIRC-2027-01" for u in r_2024_today.upcoming_changes)

    # - On 2027-02-01: 80% synthetic L2 supersession takes effect for 2024+ -> CONDONATION_REQUIRED_DEAN
    r_2024_future = check_exam_eligibility(
        RequestContext(student_id="S1010", as_of_date="2027-02-01"),
        course_query="CS104",
        db_path=PROD_DB,
    )
    assert r_2024_future.output["required_min_pct"] == 80.0
    assert r_2024_future.output["result"] == "CONDONATION_REQUIRED_DEAN"

    # - Meanwhile S1001 (batch 2023, 75.0%) on 2027-02-01 stays ELIGIBLE (75% applies to batch 2023)
    r_2023_future = check_exam_eligibility(
        RequestContext(student_id="S1001", as_of_date="2027-02-01"),
        course_query="CS104",
        db_path=PROD_DB,
    )
    assert r_2023_future.output["required_min_pct"] == 75.0
    assert r_2023_future.output["result"] == "ELIGIBLE"


def test_makeup_summer_program_eligibility_and_no_invented_placement_rule() -> None:
    # S1009 (ABSENT): eligible for Make-Up Exam within 10 working days (R.1(B).23)
    r_absent_mk = check_supplementary_or_makeup_eligibility(
        RequestContext(student_id="S1009", as_of_date="2026-12-21"),
        course_query="CS104",
        mode="makeup",
        db_path=PROD_DB,
    )
    assert r_absent_mk.output["result"] == "ELIGIBLE_WITH_APPROVAL"
    assert r_absent_mk.output["application_window_working_days"] == 10

    # S1004 (DETAINED): NOT eligible for Make-Up Exam, but ELIGIBLE for Summer Semester (Annexure-III)
    r_det_mk = check_supplementary_or_makeup_eligibility(
        RequestContext(student_id="S1004", as_of_date="2026-12-21"),
        course_query="CS104",
        mode="makeup",
        db_path=PROD_DB,
    )
    assert r_det_mk.output["result"] == "NOT_ELIGIBLE"

    r_det_sum = check_supplementary_or_makeup_eligibility(
        RequestContext(student_id="S1004", as_of_date="2026-12-21"),
        course_query="CS104",
        mode="summer_or_supplementary",
        db_path=PROD_DB,
    )
    assert r_det_sum.output["result"] == "ELIGIBLE_SUMMER_SEMESTER"
    assert r_det_sum.output["summer_semester_max_credits"] == 16

    # S1005: exact CGPA 7.00, 0 backlogs, sem 6 (5 completed) -> ELIGIBLE for Semester Away
    r_sem_away = check_program_eligibility(
        RequestContext(student_id="S1005", as_of_date="2026-12-21"),
        target="semester_away",
        db_path=PROD_DB,
    )
    assert r_sem_away.status == "ok"
    assert r_sem_away.output["result"] == "ELIGIBLE"
    assert any(c["doc_id"] == "DTU-BTECH-ORD-2025" and c["page"] == 27 for c in r_sem_away.citations)

    # S1010: exact CGPA 8.00 -> FIRST_DIVISION_WITH_DISTINCTION, but sem 4 (3 completed) -> NOT_ELIGIBLE for Semester Away
    r_div = check_program_eligibility(
        RequestContext(student_id="S1010", as_of_date="2026-12-21"),
        target="division",
        db_path=PROD_DB,
    )
    assert r_div.output["result"] == "FIRST_DIVISION_WITH_DISTINCTION"

    r_sa_sem4 = check_program_eligibility(
        RequestContext(student_id="S1010", as_of_date="2026-12-21"),
        target="semester_away",
        db_path=PROD_DB,
    )
    assert r_sa_sem4.output["result"] == "NOT_ELIGIBLE"
    assert r_sa_sem4.output["checks"]["completed_semesters_ok"] is False

    # Placement rule is NOT in current DTU corpus -> MUST return not_found (never invent a threshold!)
    r_place = check_program_eligibility(
        RequestContext(student_id="S1005", as_of_date="2026-12-21"),
        target="placement",
        db_path=PROD_DB,
    )
    assert r_place.status == "not_found"
    assert r_place.output["missing_parameter"] == "placement_min_cgpa"


def test_attendance_needed_and_what_if_simulations_are_read_only() -> None:
    # S1002: 29/40 = 72.5%, needs exactly 4 consecutive classes to reach 33/44 = 75.0%
    ctx_1002 = RequestContext(student_id="S1002", as_of_date="2026-12-21")
    need = calculate_attendance_needed(ctx_1002, course_query="CS104", db_path=PROD_DB)
    assert need.status == "ok"
    assert need.output["consecutive_classes_needed"] == 4
    assert need.output["projected_attendance_pct"] == 75.0

    # What-if attending 4 extra classes flips S1002 to ELIGIBLE
    sim_att = simulate_what_if(
        ctx_1002,
        scenario_type="attend_classes_check_exam",
        course_query="CS104",
        add_attended_classes=4,
        db_path=PROD_DB,
    )
    assert sim_att.status == "ok"
    assert sim_att.output["simulated_result"]["result"] == "ELIGIBLE"
    assert len(sim_att.output["assumptions"]) >= 1

    # S1008: cgpa=7.45, active_backlogs=1 (failed CS104), sem=6
    # Baseline Semester Away = NOT_ELIGIBLE; what-if passing CS104 -> ELIGIBLE, DB unchanged!
    ctx_1008 = RequestContext(student_id="S1008", as_of_date="2026-12-21")
    base_sa = check_program_eligibility(ctx_1008, target="semester_away", db_path=PROD_DB)
    assert base_sa.output["result"] == "NOT_ELIGIBLE"

    sim_sa = simulate_what_if(
        ctx_1008,
        scenario_type="pass_backlog_check_eligibility",
        pass_courses=["CS104"],
        target="semester_away",
        db_path=PROD_DB,
    )
    assert sim_sa.status == "ok"
    assert sim_sa.output["simulated"]["active_backlogs"] == 0
    assert sim_sa.output["simulated_eligibility"]["result"] == "ELIGIBLE"
    assert any("CS104" in a for a in sim_sa.output["assumptions"])

    # Confirm simulation did NOT mutate SQLite
    after = get_student_profile(ctx_1008, db_path=PROD_DB)
    assert after.output["active_backlogs"] == 1


def test_ambiguous_and_missing_course_handling() -> None:
    ctx = RequestContext(student_id="S1001", as_of_date="2026-12-21")

    # "Data" matches both CS104 (Data Structures) and CS210 (Database Management Systems)
    ambig = get_attendance(ctx, course_query="Data", db_path=PROD_DB)
    assert ambig.status == "clarification_needed"
    codes = {c["course_code"] for c in ambig.output["candidates"]}
    assert {"CS104", "CS210"}.issubset(codes)

    missing = check_exam_eligibility(ctx, course_query="Quantum Rocketry 999", db_path=PROD_DB)
    assert missing.status == "not_found"


def test_live_ingested_placement_rule_and_unresolved_conflict_propagate_to_tools(tmp_path: Path) -> None:
    db_copy = tmp_path / "live_tools.db"
    shutil.copy2(PROD_DB, db_copy)
    store = ChromaVectorStore(
        persist_dir=tmp_path / "chroma",
        embedder=DeterministicHashEmbeddingProvider(dim=256),
    )
    svc = IngestionService(db_path=db_copy, vector_store=store)

    # 1. Live-ingest an unseen Placement Policy circular -> check_program_eligibility("placement") activates immediately
    tnp_doc = tmp_path / "tnp_policy.md"
    tnp_doc.write_text(
        "# Placement Eligibility Clause 2.1\n"
        "For campus placement eligibility, students must have a minimum CGPA of 7.0 "
        "and placement allows maximum 0 active backlogs.\n",
        encoding="utf-8",
    )
    svc.ingest_document(
        tnp_doc,
        {
            "doc_id": "JDG-TNP-2026",
            "title": "Judge Placement Policy Circular",
            "issuer": "Training and Placement Cell",
            "authority_level": 2,
            "doc_type": "circular",
            "version": "1.0",
            "effective_from": "2026-08-01",
            "effective_to": "",
            "supersedes": "",
            "scope_programmes": "ALL",
            "scope_batches": "ALL",
            "provenance": "judge:live-test",
            "retrieved_on": "2026-12-21",
            "synthetic": "Y",
        },
    )
    p_1005 = check_program_eligibility(
        RequestContext(student_id="S1005", as_of_date="2026-12-21"),
        target="placement",
        db_path=db_copy,
    )
    assert p_1005.status == "ok"
    assert p_1005.output["result"] == "ELIGIBLE"

    p_1008 = check_program_eligibility(
        RequestContext(student_id="S1008", as_of_date="2026-12-21"),
        target="placement",
        db_path=db_copy,
    )
    assert p_1008.status == "ok"
    assert p_1008.output["result"] == "NOT_ELIGIBLE"

    # 2. Inject TWO equal-authority Level 1 regulations on same effective_from with conflicting attendance
    #    -> check_exam_eligibility MUST return conflict_flagged rather than silently picking one!
    c_tie = tmp_path / "tie_reg.md"
    c_tie.write_text(
        "# Clause R.1(B).22 Conflicting Amendment\n"
        "The minimum attendance required to appear in End-Term Examinations shall be 85%.\n",
        encoding="utf-8",
    )
    svc.ingest_document(
        c_tie,
        {
            "doc_id": "JDG-CONFLICT-L1-2025",
            "title": "Conflicting Level 1 Ordinance",
            "issuer": "Academic Council",
            "authority_level": 1,
            "doc_type": "regulation",
            "version": "2025-ALT",
            "effective_from": "2025-07-30",
            "effective_to": "",
            "supersedes": "",
            "scope_programmes": "B.Tech",
            "scope_batches": "2018+",
            "provenance": "judge:conflict-test",
            "retrieved_on": "2026-12-21",
            "synthetic": "Y",
        },
    )
    r_conf = check_exam_eligibility(
        RequestContext(student_id="S1001", as_of_date="2026-12-21"),
        course_query="CS104",
        db_path=db_copy,
    )
    assert r_conf.status == "conflict_flagged"
    assert r_conf.output["result"] == "CONFLICT_FLAGGED"
    cited_docs = {c["doc_id"] for c in r_conf.citations}
    assert {"DTU-BTECH-ORD-2025", "JDG-CONFLICT-L1-2025"}.issubset(cited_docs)
    assert any(cf["step"] == 5 and not cf["resolved"] for cf in r_conf.conflicts_detected)

    # Also verify get_applicable_rule surfaces the same unresolved conflict
    rule_conf = get_applicable_rule(
        RequestContext(student_id="S1001", as_of_date="2026-12-21"),
        parameter="min_attendance_pct",
        db_path=db_copy,
    )
    assert rule_conf.status == "conflict_flagged"
