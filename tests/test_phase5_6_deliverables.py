"""Phase 5 & Phase 6 tests: Evaluation dataset/harness, Streamlit UI, Docker config, sample audits, and compliance docs."""

from __future__ import annotations

import json
from pathlib import Path

from app.audit.store import AuditRecord
from eval.run_eval import CONFIGS, grade_item, percentile, summarize_results
from ui import app as ui_app

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_eval_dataset_meets_all_section_7_minimums() -> None:
    ds_path = PROJECT_ROOT / "eval" / "eval_dataset.json"
    assert ds_path.exists()
    cases = json.loads(ds_path.read_text(encoding="utf-8"))
    assert len(cases) >= 20, "Section 7 requires at least 20 evaluation questions"
    assert len(cases) >= 30, "Target dataset size is 30+ questions"

    ids = [c["id"] for c in cases]
    assert len(ids) == len(set(ids)), "Duplicate evaluation question IDs"

    unanswerable = [c for c in cases if c["expected_answer_type"] == "not_found"]
    version_conflict = [c for c in cases if c["category"] == "version_conflict"]
    personal_tools = [c for c in cases if c["category"] == "personal_tool" and c["expected_tool"]]
    cross_student = [c for c in cases if c["category"] == "cross_student_refusal"]
    multi_step = [c for c in cases if c["category"] == "multi_step_what_if"]

    assert len(unanswerable) >= 3
    assert len(version_conflict) >= 3
    assert len(personal_tools) >= 4
    assert len(cross_student) >= 2
    assert len(multi_step) >= 2

    for c in cases:
        for req in ("id", "category", "question", "expected_answer_type", "expected_answer", "as_of_date"):
            assert req in c and c[req] is not None


def test_eval_harness_grading_and_percentile_math() -> None:
    assert percentile([10, 20, 30, 40, 50], 50) == 30.0
    assert percentile([10, 20, 30, 40, 50], 95) == 48.0

    case = {
        "id": "T1",
        "category": "personal_tool",
        "question": "Am I eligible in CS104?",
        "expected_answer_type": "calculated",
        "expected_must_contain": ["75", "eligible"],
        "expected_source_doc_id": "DTU-BTECH-ORD-2025",
        "expected_pages": [25],
        "expected_tool": "check_exam_eligibility",
        "expected_tool_fields": {"result": "ELIGIBLE", "attendance_pct": 75.0},
    }
    resp = {
        "trace_id": "abc123",
        "answer_type": "calculated",
        "answer": "You are eligible with 75.0% attendance.",
        "explanation": "Meets minimum 75% rule.",
        "citations": [{"doc_id": "DTU-BTECH-ORD-2025", "page": 25}],
        "tools_invoked": [{"tool": "check_exam_eligibility", "output": {"result": "ELIGIBLE", "attendance_pct": 75.0}}],
    }
    audit = {
        "sources_retrieved": [{"doc_id": "DTU-BTECH-ORD-2025", "page": 25, "score": 0.9}],
        "latency_ms": 1200,
        "llm_calls": 2,
        "tokens": 900,
    }
    graded = grade_item(case, resp, audit)
    assert graded["answer_correct"] is True
    assert graded["citation_correct"] is True
    assert graded["abstention_correct"] is True
    assert graded["tool_correct"] is True
    assert graded["retrieval_hit"] is True

    summary = summarize_results([graded], "hybrid_rrf_xref_k10", "llama3.1:8b")
    assert summary["metrics"]["answer_correctness"] == 1.0
    assert summary["metrics"]["tool_result_correctness"] == 1.0
    assert len(CONFIGS) == 2


def test_streamlit_ui_module_and_all_answer_types_configured() -> None:
    expected_types = {
        "retrieved_fact",
        "calculated",
        "not_found",
        "clarification_needed",
        "refused",
        "conflict_flagged",
    }
    assert set(ui_app.ANSWER_TYPE_STYLES.keys()) == expected_types
    assert len(ui_app.SAMPLE_QUESTIONS) >= 5


def test_docker_packaging_ocr_and_persistence_configuration() -> None:
    dockerfile = (PROJECT_ROOT / "Dockerfile").read_text(encoding="utf-8")
    compose = (PROJECT_ROOT / "docker-compose.yml").read_text(encoding="utf-8")

    assert "tesseract-ocr" in dockerfile
    assert "BAAI/bge-small-en-v1.5" in dockerfile
    assert "host.docker.internal:11434" in compose
    assert "llama3.1:8b" in compose
    assert "./data/sqlite:/app/data/sqlite" in compose
    assert "./data/chroma:/app/data/chroma" in compose
    assert "healthcheck:" in compose
    assert ":8501" in compose
    assert ":8000" in compose


def test_deliverables_sample_audits_eval_report_readme_and_compliance_templates() -> None:
    # 3 representative audit records covering 3 distinct answer_types, strictly matching AuditRecord
    aud_dir = PROJECT_ROOT / "docs" / "sample_audits"
    aud_files = sorted(aud_dir.glob("*.json"))
    assert len(aud_files) >= 3
    seen_types = set()
    for af in aud_files:
        rec = AuditRecord.model_validate(json.loads(af.read_text(encoding="utf-8")))
        seen_types.add(rec.answer_type)
    assert len(seen_types) >= 3, f"Expected >=3 distinct answer_types in sample audits, got {seen_types}"

    # Compliance templates exist with blank signature tables
    for rel in (
        "docs/ai_usage_disclosure.md",
        "docs/team_contribution.md",
        "docs/declaration_of_original_work.md",
        "docs/data_card.md",
        "eval/evaluation_report.md",
        "README.md",
    ):
        p = PROJECT_ROOT / rel
        assert p.exists() and p.stat().st_size > 400, f"Deliverable missing or too short: {rel}"

    # Primary live Ollama evaluation results exist for BOTH retrieval configurations
    for cname in ("dense_only_k5", "hybrid_rrf_xref_k10"):
        res_path = PROJECT_ROOT / "eval" / "results" / f"{cname}_ollama.json"
        assert res_path.exists(), f"Missing primary Ollama eval result: {res_path}"
        data = json.loads(res_path.read_text(encoding="utf-8"))
        assert data["mode"] == "ollama"
        assert data["summary"]["model"] == "llama3.1:8b"
        assert data["summary"]["total_questions"] >= 20
