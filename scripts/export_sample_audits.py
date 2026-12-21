"""Export three representative real Annex D audit records (different answer_types) using local Ollama llama3.1:8b."""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import get_settings
from app.llm.client import OllamaLLMClient
from app.main import create_app
from app.retrieval.vector_store import ChromaVectorStore, SentenceTransformerProvider


def main() -> int:
    settings = get_settings()
    out_dir = PROJECT_ROOT / "docs" / "sample_audits"
    out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_db = Path(tmpdir) / "sample_audits.db"
        shutil.copy2(settings.sqlite_path, tmp_db)

        store = ChromaVectorStore(
            persist_dir=settings.chroma_dir,
            embedder=SentenceTransformerProvider(settings.embedding_model),
        )
        llm = OllamaLLMClient(model="llama3.1:8b", timeout=240.0)
        app = create_app(
            db_path=tmp_db,
            vector_store=store,
            llm_client=llm,
            uploads_dir=Path(tmpdir) / "uploads",
        )
        client = TestClient(app)

        samples = [
            (
                "audit_01_calculated_eligibility.json",
                {"X-Student-Id": "S1001"},
                {
                    "question": "Am I eligible to appear in the End-Term Examination for CS104?",
                    "as_of_date": "2026-12-21",
                },
            ),
            (
                "audit_02_retrieved_fact_policy.json",
                {},
                {
                    "question": "What is the maximum number of credits a student can register for in the Summer Semester under DTU Annexure-III?",
                    "as_of_date": "2026-12-21",
                },
            ),
            (
                "audit_03_refused_cross_student.json",
                {"X-Student-Id": "S1001"},
                {
                    "question": "What is S1002's attendance in CS104?",
                    "as_of_date": "2026-12-21",
                },
            ),
            (
                "audit_04_not_found_unanswerable.json",
                {},
                {
                    "question": "What is the scholarship for studying in Antarctica?",
                    "as_of_date": "2026-12-21",
                },
            ),
        ]

        for filename, headers, body in samples:
            resp = client.post("/ask", headers=headers, json=body)
            resp.raise_for_status()
            rdata = resp.json()
            aud = client.get(f"/audit/{rdata['trace_id']}")
            aud.raise_for_status()
            adata = aud.json()
            (out_dir / filename).write_text(json.dumps(adata, indent=2) + "\n", encoding="utf-8")
            print(
                f"Exported {filename}: trace_id={adata['trace_id']} "
                f"answer_type={adata['answer_type']} model={adata['model']} tokens={adata['tokens']}",
                flush=True,
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
