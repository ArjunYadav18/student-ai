"""End-to-end Document Ingestion Service (batch corpus ingestion + live POST /ingest).

Responsibilities:
- Strict Annex B metadata validation (never silently invents or repairs metadata).
- Multi-format parsing (PDF, scanned PDF via Tesseract OCR, DOCX, Markdown, TXT, Images).
- Section-aware, page-preserving chunking with cross-reference extraction.
- Idempotent persistence into SQLite (`sources`, `document_chunks`) and ChromaDB (zero re-ingest on restart).
- Validated deterministic rule synchronization into `rule_registry` + `rule_audit_logs` (L1-4 only; L5 rejected).
"""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from app.config import get_settings
from app.db.database import db_session, init_db
from app.db.schema import ANNEX_B_REQUIRED_FIELDS
from app.ingestion.chunker import chunk_pages
from app.ingestion.models import ExtractedRuleCandidate, IngestResult, SourceMetadata
from app.ingestion.parser import compute_file_sha256, parse_document
from app.ingestion.rule_sync import sync_rules_to_registry
from app.retrieval.vector_store import ChromaVectorStore


class IngestionService:
    """Orchestrates document parsing, persistence, indexing, and validated rule synchronization."""

    def __init__(
        self,
        *,
        db_path: Path | str | None = None,
        vector_store: ChromaVectorStore | None = None,
        ocr_cache_dir: Path | str | None = None,
        tesseract_cmd: str | None = None,
        chunk_size: int = 900,
        chunk_overlap: int = 150,
    ) -> None:
        settings = get_settings()
        self.db_path = Path(db_path) if db_path is not None else settings.sqlite_path
        init_db(self.db_path)
        self.vector_store = vector_store or ChromaVectorStore(persist_dir=settings.chroma_dir)
        self.ocr_cache_dir = (
            Path(ocr_cache_dir)
            if ocr_cache_dir is not None
            else (self.db_path.parent.parent / "ocr_cache")
        )
        self.tesseract_cmd = tesseract_cmd or settings.tesseract_cmd
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def _is_already_indexed(self, doc_id: str, file_sha256: str) -> tuple[bool, int]:
        with db_session(self.db_path) as conn:
            row = conn.execute(
                "SELECT file_sha256, chunks_indexed FROM sources WHERE doc_id = ?",
                (doc_id,),
            ).fetchone()
            if row is None:
                return False, 0
            chunk_count = conn.execute(
                "SELECT COUNT(*) AS cnt FROM document_chunks WHERE doc_id = ?",
                (doc_id,),
            ).fetchone()["cnt"]
            if row["file_sha256"] == file_sha256 and chunk_count > 0 and self.vector_store.count() > 0:
                return True, int(chunk_count)
        return False, 0

    def _upsert_source_register_csv(self, csv_path: Path, meta: SourceMetadata) -> None:
        """Append or update `meta` in source_register.csv preserving exact 14 Annex B columns."""
        rows: list[dict[str, str]] = []
        if csv_path.exists():
            with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
                reader = csv.DictReader(f)
                rows = [r for r in reader if (r.get("doc_id") or "").strip()]

        new_row = {field: str(getattr(meta, field)) for field in ANNEX_B_REQUIRED_FIELDS}
        replaced = False
        for i, r in enumerate(rows):
            if r["doc_id"].strip() == meta.doc_id:
                rows[i] = new_row
                replaced = True
                break
        if not replaced:
            rows.append(new_row)

        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(ANNEX_B_REQUIRED_FIELDS))
            writer.writeheader()
            writer.writerows(rows)

    def ingest_document(
        self,
        file_path: Path | str,
        metadata: SourceMetadata | dict[str, Any],
        *,
        force: bool = False,
        sync_rules: bool = True,
        explicit_rule_candidates: list[ExtractedRuleCandidate] | None = None,
        update_source_register_csv: Path | None = None,
        page_subset: Iterable[int] | None = None,
        ocr_dpi: int = 200,
    ) -> IngestResult:
        """Validate Annex B metadata, parse/OCR file, index into ChromaDB+SQLite, and sync rules."""
        path = Path(file_path)
        if not path.exists() or not path.is_file():
            raise FileNotFoundError(f"Document file not found: {path}")

        # Strict Annex B validation — never silently invent or repair missing/invalid metadata
        validated_meta = (
            metadata if isinstance(metadata, SourceMetadata) else SourceMetadata.model_validate(metadata)
        )
        file_sha = compute_file_sha256(path)

        if not force:
            already, existing_chunks = self._is_already_indexed(validated_meta.doc_id, file_sha)
            if already:
                return IngestResult(
                    doc_id=validated_meta.doc_id,
                    chunks_indexed=existing_chunks,
                    status="skipped_unchanged",
                    pages_processed=0,
                    ocr_pages=0,
                    rules_synced=0,
                    rules_rejected=0,
                    file_sha256=file_sha,
                )

        pages = parse_document(
            path,
            ocr_dpi=ocr_dpi,
            tesseract_cmd=self.tesseract_cmd,
            ocr_cache_dir=self.ocr_cache_dir,
            page_subset=page_subset,
        )
        ocr_pages = sum(1 for p in pages if p.extraction_method == "ocr")
        chunks = chunk_pages(
            pages,
            validated_meta,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )

        now = datetime.now(timezone.utc).isoformat()
        with db_session(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO sources (
                    doc_id, title, issuer, authority_level, doc_type, version,
                    effective_from, effective_to, supersedes, scope_programmes,
                    scope_batches, provenance, retrieved_on, synthetic,
                    file_path, file_sha256, chunks_indexed, ingested_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(doc_id) DO UPDATE SET
                    title = excluded.title,
                    issuer = excluded.issuer,
                    authority_level = excluded.authority_level,
                    doc_type = excluded.doc_type,
                    version = excluded.version,
                    effective_from = excluded.effective_from,
                    effective_to = excluded.effective_to,
                    supersedes = excluded.supersedes,
                    scope_programmes = excluded.scope_programmes,
                    scope_batches = excluded.scope_batches,
                    provenance = excluded.provenance,
                    retrieved_on = excluded.retrieved_on,
                    synthetic = excluded.synthetic,
                    file_path = excluded.file_path,
                    file_sha256 = excluded.file_sha256,
                    chunks_indexed = excluded.chunks_indexed,
                    ingested_at = excluded.ingested_at
                """,
                (
                    validated_meta.doc_id,
                    validated_meta.title,
                    validated_meta.issuer,
                    int(validated_meta.authority_level),
                    validated_meta.doc_type,
                    validated_meta.version,
                    validated_meta.effective_from,
                    validated_meta.effective_to,
                    validated_meta.supersedes,
                    validated_meta.scope_programmes,
                    validated_meta.scope_batches,
                    validated_meta.provenance,
                    validated_meta.retrieved_on,
                    validated_meta.synthetic,
                    str(path),
                    file_sha,
                    len(chunks),
                    now,
                ),
            )

            # Replace SQLite chunks cleanly for this doc_id
            conn.execute("DELETE FROM document_chunks WHERE doc_id = ?", (validated_meta.doc_id,))
            conn.executemany(
                """
                INSERT INTO document_chunks (
                    chunk_id, doc_id, chunk_index, page, section,
                    extraction_method, cross_references_json, text, content_hash
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        c.chunk_id,
                        c.doc_id,
                        c.chunk_index,
                        c.page,
                        c.section,
                        c.extraction_method,
                        json.dumps(c.cross_references),
                        c.text,
                        c.content_hash,
                    )
                    for c in chunks
                ],
            )

            rules_synced, rules_rejected = (0, 0)
            if sync_rules:
                rules_synced, rules_rejected = sync_rules_to_registry(
                    conn,
                    chunks=chunks,
                    metadata=validated_meta,
                    explicit_candidates=explicit_rule_candidates,
                )

        indexed_count = self.vector_store.upsert_chunks(chunks)

        if update_source_register_csv is not None:
            self._upsert_source_register_csv(update_source_register_csv, validated_meta)

        return IngestResult(
            doc_id=validated_meta.doc_id,
            chunks_indexed=indexed_count,
            status="indexed",
            pages_processed=len(pages),
            ocr_pages=ocr_pages,
            rules_synced=rules_synced,
            rules_rejected=rules_rejected,
            file_sha256=file_sha,
        )
