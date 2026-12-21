"""FastAPI application implementing the fixed Section 6 API contract.

Mandatory endpoints:
  - POST /ask              (X-Student-Id header, question, optional as_of_date)
  - POST /ingest           (multipart file + Annex B metadata JSON; live without restart)
  - GET  /health           (readiness of API, ChromaDB, SQLite, Ollama/Mock LLM, Tesseract OCR)
  - GET  /audit/{trace_id} (full persisted Annex D / R10 audit record)
  - GET  /sources          (all ingested Annex B Source Register documents)
"""

from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from pydantic import ValidationError

from app.agent.graph import StudentServicesWorkflow
from app.api.schemas import (
    AskRequest,
    AskResponse,
    HealthResponse,
    IngestResponse,
    SourceRecordResponse,
    SourcesListResponse,
)
from app.audit.store import AuditRecord, AuditRepository
from app.config import Settings, get_settings
from app.db.database import get_connection, init_db
from app.ingestion.models import SourceMetadata
from app.ingestion.ocr import get_tesseract_version, is_tesseract_available
from app.ingestion.parser import SUPPORTED_SUFFIXES
from app.ingestion.service import IngestionService
from app.llm.client import LLMClient, build_llm_client
from app.retrieval.vector_store import ChromaVectorStore
from app.security.context import RequestContext

SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._\-]+")


def _safe_filename(name: str) -> str:
    cleaned = SAFE_FILENAME_RE.sub("_", Path(name).name).strip("._")
    return cleaned or "uploaded_document.bin"


def create_app(
    *,
    settings: Settings | None = None,
    db_path: Path | str | None = None,
    vector_store: ChromaVectorStore | None = None,
    llm_client: LLMClient | None = None,
    uploads_dir: Path | str | None = None,
    update_source_register_csv: Path | None = None,
) -> FastAPI:
    """Create and wire the FastAPI app with clean dependency injection for production and tests."""
    cfg = settings or get_settings()
    resolved_db = Path(db_path) if db_path is not None else cfg.sqlite_path
    init_db(resolved_db)

    resolved_store = vector_store or ChromaVectorStore(persist_dir=cfg.chroma_dir)
    resolved_llm = llm_client or build_llm_client(cfg)
    resolved_uploads = (
        Path(uploads_dir) if uploads_dir is not None else (cfg.documents_dir / "ingested")
    )
    resolved_uploads.mkdir(parents=True, exist_ok=True)

    audit_repo = AuditRepository(db_path=resolved_db)
    ingestion_service = IngestionService(
        db_path=resolved_db,
        vector_store=resolved_store,
        tesseract_cmd=cfg.tesseract_cmd,
    )
    workflow = StudentServicesWorkflow(
        db_path=resolved_db,
        vector_store=resolved_store,
        llm_client=resolved_llm,
        audit_repo=audit_repo,
    )

    app = FastAPI(
        title="AI-Powered University Student Services Assistant (DTU)",
        version="1.0.0",
        description="HCLTech Future Ready AI Engineer Hackathon — Section 6 API Contract",
    )

    # Expose wired components on app.state for inspection/testing
    app.state.db_path = resolved_db
    app.state.vector_store = resolved_store
    app.state.llm_client = resolved_llm
    app.state.ingestion_service = ingestion_service
    app.state.workflow = workflow
    app.state.audit_repo = audit_repo

    @app.post("/ask", response_model=AskResponse)
    def ask_question(
        body: AskRequest,
        x_student_id: str | None = Header(default=None, alias="X-Student-Id"),
    ) -> AskResponse:
        effective_date = body.as_of_date or date.today().isoformat()
        ctx = RequestContext(student_id=x_student_id, as_of_date=effective_date)
        result = workflow.ask(body.question, ctx)
        return AskResponse.model_validate(result)

    @app.post("/ingest", response_model=IngestResponse)
    async def ingest_document(
        file: UploadFile = File(...),
        metadata: str = Form(...),
    ) -> IngestResponse:
        # 1. Parse and strictly validate Annex B metadata JSON (never silently invent or repair)
        try:
            raw_meta = json.loads(metadata)
            if not isinstance(raw_meta, dict):
                raise ValueError("metadata must be a JSON object containing Annex B fields")
            validated_meta = SourceMetadata.model_validate(raw_meta)
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=f"Invalid Annex B metadata: {exc}") from exc

        # 2. Validate file suffix
        original_name = file.filename or "document.txt"
        suffix = Path(original_name).suffix.lower()
        if suffix not in SUPPORTED_SUFFIXES:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type '{suffix}'. Supported: {sorted(SUPPORTED_SUFFIXES)}",
            )

        # 3. Persist uploaded file cleanly and ingest immediately (live, no restart)
        content = await file.read()
        if not content:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        dest = resolved_uploads / f"{_safe_filename(validated_meta.doc_id)}_{_safe_filename(original_name)}"
        dest.write_bytes(content)

        try:
            res = ingestion_service.ingest_document(
                dest,
                validated_meta,
                force=True,
                sync_rules=True,
                update_source_register_csv=update_source_register_csv,
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Ingestion failed: {exc}") from exc

        return IngestResponse(
            doc_id=res.doc_id,
            chunks_indexed=res.chunks_indexed,
            status=res.status,
            pages_processed=res.pages_processed,
            ocr_pages=res.ocr_pages,
            rules_synced=res.rules_synced,
            rules_rejected=res.rules_rejected,
        )

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        # SQLite readiness
        sqlite_info: dict[str, Any]
        try:
            conn = get_connection(resolved_db)
            try:
                students_cnt = conn.execute("SELECT COUNT(*) FROM students").fetchone()[0]
                sources_cnt = conn.execute("SELECT COUNT(*) FROM sources").fetchone()[0]
                rules_cnt = conn.execute("SELECT COUNT(*) FROM rule_registry").fetchone()[0]
                sqlite_info = {
                    "status": "ok",
                    "path": str(resolved_db),
                    "students": int(students_cnt),
                    "sources": int(sources_cnt),
                    "rules": int(rules_cnt),
                }
            finally:
                conn.close()
        except Exception as exc:
            sqlite_info = {"status": "error", "error": str(exc)[:200]}

        # ChromaDB readiness
        try:
            vs_info = resolved_store.health_check()
        except Exception as exc:
            vs_info = {"status": "error", "error": str(exc)[:200]}

        # LLM readiness (Ollama / Mock)
        llm_info = resolved_llm.health_check()

        # Tesseract OCR readiness
        ocr_ok = is_tesseract_available(cfg.tesseract_cmd)
        ocr_info = {
            "status": "ok" if ocr_ok else "degraded",
            "tesseract_available": ocr_ok,
            "version": get_tesseract_version(cfg.tesseract_cmd),
        }

        sub_statuses = [sqlite_info["status"], vs_info["status"], llm_info["status"]]
        overall: Any = "ok"
        if "error" in sub_statuses:
            overall = "error"
        elif "degraded" in sub_statuses or not ocr_ok:
            overall = "degraded"

        return HealthResponse(
            status=overall,
            api={"status": "ok", "version": "1.0.0"},
            vector_store=vs_info,
            sqlite=sqlite_info,
            llm=llm_info,
            ocr=ocr_info,
        )

    @app.get("/audit/{trace_id}", response_model=AuditRecord)
    def get_audit(trace_id: str) -> AuditRecord:
        record = audit_repo.get(trace_id)
        if record is None:
            raise HTTPException(status_code=404, detail=f"Audit record '{trace_id}' not found")
        return record

    @app.get("/sources", response_model=SourcesListResponse)
    def list_sources() -> SourcesListResponse:
        conn = get_connection(resolved_db)
        try:
            rows = conn.execute(
                """
                SELECT doc_id, title, issuer, authority_level, doc_type, version,
                       effective_from, effective_to, supersedes, scope_programmes,
                       scope_batches, provenance, retrieved_on, synthetic, chunks_indexed
                FROM sources
                ORDER BY authority_level ASC, effective_from DESC, doc_id ASC
                """
            ).fetchall()
            sources = [SourceRecordResponse.model_validate(dict(r)) for r in rows]
            return SourcesListResponse(count=len(sources), sources=sources)
        finally:
            conn.close()

    return app


def get_app() -> FastAPI:
    """Lazy production factory for Uvicorn (`uvicorn app.main:get_app --factory`)."""
    return create_app()


app = create_app()
