"""Batch-ingest all documents listed in Annex B source_register.csv + document_manifest.json.

Idempotent by default: skips unchanged documents already persisted in ChromaDB + SQLite.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import get_settings
from app.ingestion.service import IngestionService
from app.retrieval.vector_store import ChromaVectorStore, SentenceTransformerProvider


def main() -> int:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Ingest university corpus into persistent ChromaDB + SQLite.")
    parser.add_argument("--source-register", type=Path, default=settings.source_register_path)
    parser.add_argument("--manifest", type=Path, default=PROJECT_ROOT / "data" / "document_manifest.json")
    parser.add_argument("--db", type=Path, default=settings.sqlite_path)
    parser.add_argument("--chroma-dir", type=Path, default=settings.chroma_dir)
    parser.add_argument("--embedding-model", type=str, default=settings.embedding_model)
    parser.add_argument("--force", action="store_true", help="Re-ingest even if unchanged")
    parser.add_argument(
        "--no-rule-sync",
        action="store_true",
        help="Skip auto-syncing rules (useful when verified rule_registry_seed.csv is already seeded)",
    )
    parser.add_argument("--ocr-dpi", type=int, default=180, help="DPI for scanned PDF Tesseract OCR")
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    store = ChromaVectorStore(
        persist_dir=args.chroma_dir,
        embedder=SentenceTransformerProvider(args.embedding_model),
    )
    service = IngestionService(db_path=args.db, vector_store=store)

    results = []
    with args.source_register.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            doc_id = (row.get("doc_id") or "").strip()
            if not doc_id:
                continue
            entry = manifest.get(doc_id)
            if not entry:
                raise KeyError(f"doc_id '{doc_id}' not found in {args.manifest}")
            doc_path = PROJECT_ROOT / entry["file_path"]
            print(f"[ingest] Processing {doc_id} ({doc_path.name})...", flush=True)
            res = service.ingest_document(
                doc_path,
                row,
                force=args.force,
                sync_rules=not args.no_rule_sync,
                ocr_dpi=args.ocr_dpi,
            )
            print(f"[ingest] {doc_id} -> {res.model_dump_json()}", flush=True)
            results.append(res.model_dump())

    print(json.dumps({"total_documents": len(results), "results": results}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
