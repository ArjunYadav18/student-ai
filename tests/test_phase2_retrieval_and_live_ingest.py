"""Phase 2 tests: Persistent ChromaDB, hybrid BM25+dense retrieval, cross-references, and live rule sync."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from app.ingestion.models import ExtractedRuleCandidate, SourceMetadata
from app.ingestion.rule_sync import sync_rules_to_registry
from app.ingestion.service import IngestionService
from app.precedence.engine import resolve_rules_for_parameter
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.vector_store import (
    ChromaVectorStore,
    DeterministicHashEmbeddingProvider,
    SentenceTransformerProvider,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROD_DB = PROJECT_ROOT / "data" / "sqlite" / "student_services.db"
PROD_CHROMA = PROJECT_ROOT / "data" / "chroma"


def _make_meta(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "doc_id": "REG-BASE-2025",
        "title": "Base Academic Regulations",
        "issuer": "Academic Council",
        "authority_level": 1,
        "doc_type": "regulation",
        "version": "1.0",
        "effective_from": "2025-07-01",
        "effective_to": "",
        "supersedes": "",
        "scope_programmes": "B.Tech",
        "scope_batches": "2018+",
        "provenance": "https://dtu.ac.in/test-reg",
        "retrieved_on": "2026-12-21",
        "synthetic": "Y",
    }
    base.update(overrides)
    return base


def test_persisted_chromadb_no_reingest_on_restart_and_hybrid_cross_ref_retrieval(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    chroma_dir = tmp_path / "chroma"
    embedder = DeterministicHashEmbeddingProvider(dim=256)

    doc1 = tmp_path / "ordinance.md"
    doc1.write_text(
        "# R.1(B).22 Attendance Rules\n"
        "The minimum attendance required to appear in End-Term Examinations shall be 75%.\n"
        "Students detained may register for Summer Semester as detailed in Annexure-III.\n"
        "--- page 2 ---\n"
        "# Annexure-III Detailed guidelines for Summer Semester\n"
        "A student is allowed a maximum of 16 credits in Summer Semester.\n",
        encoding="utf-8",
    )

    store1 = ChromaVectorStore(persist_dir=chroma_dir, embedder=embedder)
    svc1 = IngestionService(db_path=db_path, vector_store=store1)
    r1 = svc1.ingest_document(doc1, _make_meta())
    assert r1.status == "indexed"
    assert r1.chunks_indexed >= 2
    assert r1.rules_synced >= 2  # min_attendance_pct (75) and summer_semester_max_credits (16)

    # Simulate process restart with fresh ChromaVectorStore & IngestionService on same disk paths
    store2 = ChromaVectorStore(persist_dir=chroma_dir, embedder=embedder)
    assert store2.count() == r1.chunks_indexed
    svc2 = IngestionService(db_path=db_path, vector_store=store2)
    r2 = svc2.ingest_document(doc1, _make_meta())
    assert r2.status == "skipped_unchanged"
    assert store2.count() == r1.chunks_indexed

    # Hybrid search with cross-reference expansion from R.1(B).22 -> Annexure-III
    retriever = HybridRetriever(store2, db_path=db_path)
    hits = retriever.search("minimum attendance required End-Term Examinations", top_k=1, expand_cross_refs=True)
    assert len(hits) >= 2
    assert hits[0].page == 1
    assert any(h.via_cross_reference and "Annexure-III" in h.section and h.page == 2 for h in hits)


def test_live_ingest_rule_sync_precedence_and_level5_rejection(tmp_path: Path) -> None:
    db_path = tmp_path / "live.db"
    chroma_dir = tmp_path / "chroma_live"
    embedder = DeterministicHashEmbeddingProvider(dim=256)
    store = ChromaVectorStore(persist_dir=chroma_dir, embedder=embedder)
    svc = IngestionService(db_path=db_path, vector_store=store)

    # 1. Base Level 1 Regulation: 75% attendance
    base_doc = tmp_path / "base_reg.md"
    base_doc.write_text(
        "# Clause R.1(B).22(ii)\nMinimum attendance of 75% is required for End-Term Exams.\n",
        encoding="utf-8",
    )
    svc.ingest_document(base_doc, _make_meta(doc_id="DTU-BASE-L1"))

    # 2. Live-ingested Level 2 Circular superseding base regulation -> 82% attendance
    live_circ = tmp_path / "live_circular.md"
    live_circ.write_text(
        "# Clause 1 Revised Attendance\n"
        "The minimum attendance requirement shall be 82% effective immediately.\n",
        encoding="utf-8",
    )
    circ_res = svc.ingest_document(
        live_circ,
        _make_meta(
            doc_id="LIVE-CIRC-2026-12",
            title="Live Judge Circular",
            issuer="Dean Academic (UG)",
            authority_level=2,
            doc_type="circular",
            version="2026-12",
            effective_from="2026-12-01",
            supersedes="DTU-BASE-L1#R.1(B).22(ii)",
        ),
    )
    assert circ_res.status == "indexed"
    assert circ_res.rules_synced >= 1

    # 3. Live-ingested Level 5 Unofficial Forum Post claiming 50% attendance -> MUST be REJECTED
    l5_doc = tmp_path / "forum.txt"
    l5_doc.write_text("Unofficial tip: 50% attendance is enough for exams!\n", encoding="utf-8")
    l5_res = svc.ingest_document(
        l5_doc,
        _make_meta(
            doc_id="FORUM-L5-2026",
            title="Unofficial Forum Post",
            issuer="Anonymous Forum",
            authority_level=5,
            doc_type="unofficial",
            effective_from="2026-12-10",
        ),
    )
    assert l5_res.rules_synced == 0
    assert l5_res.rules_rejected >= 1

    # Verify immediate availability without restart via Annex A precedence
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        resolved = resolve_rules_for_parameter(
            conn,
            parameter="min_attendance_pct",
            as_of_date="2026-12-21",
            student_programme="B.Tech CSE",
            student_batch=2024,
        )
        assert resolved.status == "resolved"
        assert [w.doc_id for w in resolved.winners] == ["LIVE-CIRC-2026-12"]
        assert resolved.winners[0].payload["value"] == "82"

        # Verify audit log recorded INSERT for L2 and REJECT for L5
        audits = [dict(r) for r in conn.execute("SELECT * FROM rule_audit_logs").fetchall()]
        assert any(a["source_doc_id"] == "LIVE-CIRC-2026-12" and a["action"] == "INSERT" for a in audits)
        assert any(a["source_doc_id"] == "FORUM-L5-2026" and a["action"] == "REJECT" for a in audits)

        # Verify invented/ungrounded candidate rule is rejected and audited
        bad_cand = ExtractedRuleCandidate(
            rule_id="INVENTED-99",
            description="Invented threshold",
            parameter="min_attendance_pct",
            operator=">=",
            value="99",
            scope_programmes="B.Tech",
            scope_batches="ALL",
            effective_from="2026-12-01",
            source_doc_id="LIVE-CIRC-2026-12",
            source_section="Clause 1, PDF p.1",
            page=1,
            evidence_snippet="Hallucinated 99%",
        )
        meta_obj = SourceMetadata.model_validate(
            _make_meta(
                doc_id="LIVE-CIRC-2026-12",
                authority_level=2,
                doc_type="circular",
                effective_from="2026-12-01",
            )
        )
        from app.ingestion.chunker import chunk_pages
        from app.ingestion.parser import parse_document

        chunks = chunk_pages(parse_document(live_circ), meta_obj)
        synced, rejected = sync_rules_to_registry(
            conn, chunks=chunks, metadata=meta_obj, explicit_candidates=[bad_cand]
        )
        assert synced == 0 and rejected == 1
    finally:
        conn.close()


def test_hybrid_search_with_precedence_resolves_conflicts_and_flags_unresolved(tmp_path: Path) -> None:
    db_path = tmp_path / "conflict.db"
    chroma_dir = tmp_path / "chroma_conflict"
    embedder = DeterministicHashEmbeddingProvider(dim=256)
    store = ChromaVectorStore(persist_dir=chroma_dir, embedder=embedder)
    svc = IngestionService(db_path=db_path, vector_store=store)

    # Two equal-authority (Level 2) circulars with the SAME effective_from and disagreeing attendance rules
    c_a = tmp_path / "circ_a.md"
    c_a.write_text("# Attendance Circular A\nMinimum attendance required shall be 75%.\n", encoding="utf-8")
    c_b = tmp_path / "circ_b.md"
    c_b.write_text("# Attendance Circular B\nMinimum attendance required shall be 85%.\n", encoding="utf-8")

    svc.ingest_document(
        c_a,
        _make_meta(
            doc_id="CIRC-TIE-A",
            title="Circular Tie A",
            authority_level=2,
            doc_type="circular",
            effective_from="2026-10-01",
        ),
    )
    svc.ingest_document(
        c_b,
        _make_meta(
            doc_id="CIRC-TIE-B",
            title="Circular Tie B",
            authority_level=2,
            doc_type="circular",
            effective_from="2026-10-01",
        ),
    )

    retriever = HybridRetriever(store, db_path=db_path)
    res = retriever.search_with_precedence(
        "What is the minimum attendance required?",
        as_of_date="2026-12-21",
        student_programme="B.Tech CSE",
        student_batch=2024,
    )
    assert res.status == "conflict_flagged"
    assert {w.doc_id for w in res.winners} == {"CIRC-TIE-A", "CIRC-TIE-B"}
    assert any(c.step == 5 and not c.resolved for c in res.conflicts_detected)


def test_real_indexed_dtu_corpus_hybrid_retrieval_citations_and_precedence() -> None:
    """Verify page-level OCR citations and Annex A precedence against the real persisted DTU corpus."""
    assert PROD_DB.exists() and PROD_CHROMA.exists()
    store = ChromaVectorStore(
        persist_dir=PROD_CHROMA,
        embedder=SentenceTransformerProvider("BAAI/bge-small-en-v1.5"),
    )
    assert store.count() >= 450

    retriever = HybridRetriever(store, db_path=PROD_DB)

    # 1. Attendance rule on 2026-12-21 for B.Tech CSE batch 2024:
    #    - Genuine DTU Ordinance PDF p.25 (75%) MUST win
    #    - Historical 2022 circular excluded (Step 1)
    #    - Synthetic 2027 circular surfaced as upcoming (Step 1)
    #    - Synthetic Level 4 FAQ overridden (Step 3) if retrieved
    att_res = retriever.search_with_precedence(
        "What is the minimum attendance required to appear in End-Term Examination R.1(B).22?",
        as_of_date="2026-12-21",
        student_programme="B.Tech CSE",
        student_batch=2024,
        top_k=12,
    )
    assert att_res.status == "resolved"
    assert any(w.doc_id == "DTU-BTECH-ORD-2025" and w.page == 25 for w in att_res.winners)
    assert not any(w.doc_id == "DTU-CIRC-ATT-2022-09" for w in att_res.winners)
    assert not any(w.doc_id == "SYN-EVAL-FAQ-2026-09" for w in att_res.winners)
    assert not any(w.doc_id == "SYN-EVAL-CIRC-2027-01" for w in att_res.winners)

    # 2. Semester Away Program eligibility -> DTU Ordinance PDF p.27 (Annexure-I)
    sem_away = retriever.search(
        "Semester Away Program eligibility CGPA 7.0 without any backlog Annexure-I",
        top_k=6,
    )
    assert any(c.doc_id == "DTU-BTECH-ORD-2025" and c.page == 27 for c in sem_away)

    # 3. End-Term Exam Nov-Dec 2026 Advisory -> PDF p.1 (15 minutes prior / ExamSetu)
    adv_hits = retriever.search(
        "End Term Examination Nov Dec 2026 occupy allotted seat 15 minutes ExamSetu",
        top_k=6,
    )
    assert any(c.doc_id == "DTU-EXAM-ADV-2026-11" and c.page == 1 for c in adv_hits)

