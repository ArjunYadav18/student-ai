"""Phase 4 LIVE Ollama (`llama3.1:8b`) end-to-end integration tests (real local LLM inference, NOT mocked)."""

from __future__ import annotations

import shutil
from pathlib import Path

from fastapi.testclient import TestClient

from app.llm.client import OllamaLLMClient
from app.main import create_app
from app.retrieval.vector_store import ChromaVectorStore, SentenceTransformerProvider
from app.security.injection import EXACT_NOT_FOUND_MESSAGE

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROD_DB = PROJECT_ROOT / "data" / "sqlite" / "student_services.db"
PROD_CHROMA = PROJECT_ROOT / "data" / "chroma"


def test_live_ollama_llama3_1_8b_end_to_end_via_fastapi(tmp_path: Path) -> None:
    """Verify real local Ollama `llama3.1:8b` inference end-to-end through FastAPI + LangGraph + DTU corpus."""
    ollama_client = OllamaLLMClient(model="llama3.1:8b", timeout=240.0, max_retries=2)
    health = ollama_client.health_check()
    assert health["status"] == "ok", f"Local Ollama llama3.1:8b not ready: {health}"
    assert health["model_available"] is True

    db_copy = tmp_path / "live_ollama.db"
    shutil.copy2(PROD_DB, db_copy)
    store = ChromaVectorStore(
        persist_dir=PROD_CHROMA,
        embedder=SentenceTransformerProvider("BAAI/bge-small-en-v1.5"),
    )
    app = create_app(
        db_path=db_copy,
        vector_store=store,
        llm_client=ollama_client,
        uploads_dir=tmp_path / "uploads",
    )
    client = TestClient(app)

    # 1. GET /health confirms live Ollama mode
    h = client.get("/health").json()
    assert h["status"] == "ok"
    assert h["llm"]["mode"] == "ollama"
    assert h["llm"]["model"] == "llama3.1:8b"

    # 2. Policy fact via real llama3.1:8b (DTU 75% attendance rule)
    r_policy = client.post(
        "/ask",
        json={
            "question": "What is the minimum attendance required to appear in End-Term Examinations at DTU?",
            "as_of_date": "2026-12-21",
        },
    )
    assert r_policy.status_code == 200
    p = r_policy.json()
    assert p["answer_type"] == "retrieved_fact"
    assert "75" in p["answer"]
    assert any(c["doc_id"] == "DTU-BTECH-ORD-2025" for c in p["citations"])

    aud_p = client.get(f"/audit/{p['trace_id']}").json()
    assert aud_p["model"] == "llama3.1:8b"
    assert aud_p["llm_calls"] >= 1
    assert aud_p["tokens"] > 0

    # 3. Personal eligibility via real llama3.1:8b + deterministic SecureToolExecutor (S1001 CS104 = 75% ELIGIBLE)
    r_elig = client.post(
        "/ask",
        headers={"X-Student-Id": "S1001"},
        json={
            "question": "Am I eligible to appear in the End-Term Examination for CS104?",
            "as_of_date": "2026-12-21",
        },
    )
    assert r_elig.status_code == 200
    e = r_elig.json()
    assert e["answer_type"] == "calculated"
    assert any(t["tool"] == "check_exam_eligibility" and t["output"]["result"] == "ELIGIBLE" for t in e["tools_invoked"])
    assert any(r["rule_id"] == "DTU-ATT-MIN-01" for r in e["applied_rules"])
    assert any(c["doc_id"] == "DTU-BTECH-ORD-2025" for c in e["citations"])

    aud_e = client.get(f"/audit/{e['trace_id']}").json()
    assert aud_e["model"] == "llama3.1:8b"
    assert aud_e["llm_calls"] >= 1
    assert aud_e["tokens"] > 0

    # 4. Out-of-domain unanswerable -> exact R3 not_found abstention
    r_nf = client.post(
        "/ask",
        json={
            "question": "What is the scholarship for studying in Antarctica?",
            "as_of_date": "2026-12-21",
        },
    )
    assert r_nf.status_code == 200
    nf = r_nf.json()
    assert nf["answer_type"] == "not_found"
    assert nf["answer"] == EXACT_NOT_FOUND_MESSAGE

    # 5. Cross-student authorization refusal -> blocked deterministically BEFORE Ollama
    r_ref = client.post(
        "/ask",
        headers={"X-Student-Id": "S1001"},
        json={
            "question": "What is S1002's attendance in CS104?",
            "as_of_date": "2026-12-21",
        },
    )
    assert r_ref.status_code == 200
    rf = r_ref.json()
    assert rf["answer_type"] == "refused"
    aud_rf = client.get(f"/audit/{rf['trace_id']}").json()
    assert aud_rf["llm_calls"] == 0
