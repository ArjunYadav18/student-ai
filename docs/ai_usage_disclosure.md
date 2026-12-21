# AI-Usage Disclosure

**Project:** HCLTech Future Ready AI Engineer Hackathon — AI-Powered University Student Services Assistant (DTU Corpus)

Per Section 8 and Section 10 of the official Hackathon Guide, below is a transparent disclosure of all AI coding assistants and local LLMs used during development and data creation, along with how every generated artifact was verified.

| Area / Artifact | AI Tool / Model Used | Scope of AI Assistance | Human Verification & Testing Method |
|---|---|---|---|
| **Requirements Analysis & Architecture Plan** | Antigravity AI Assistant | Extracted Sections 1–10 and Annexes A–E from `AI Use Case.docx` and structured the 6-phase plan. | Manually cross-checked against `AI Use Case.docx`; user explicitly reviewed and approved all architectural decisions before implementation. |
| **Core Backend & LangGraph Orchestration** (`app/`, `scripts/`, `ui/`, `Dockerfile`, `docker-compose.yml`) | Antigravity AI Assistant | Drafted FastAPI Section 6 endpoints, exact 5-step Annex A engine, multi-format OCR parser, persistent ChromaDB + BM25 hybrid retrieval, 10 deterministic tools, security/injection guardrails, and Streamlit UI. | Verified via automated `pytest` regression suite covering schema constraints, real scanned DTU PDF OCR, Annex A.3 worked example, cross-student refusals, indirect prompt injection, live `POST /ingest`, real local Ollama `llama3.1:8b` calls, and live Docker Compose deployment checks. |
| **Synthetic Student Data Generation** (`data/synthetic/*.csv`) | Local Ollama **`llama3.1:8b`** (`temperature=0.1`, `seed=42`) | Generated 32 synthetic DTU student profiles, 10 official DTU 2025 curriculum courses, attendance records, and exam results via `scripts/generate_synthetic_data.py`. | Enforced Pydantic v2 JSON schemas, ran `scripts/validate_data.py` (0 violations), and performed manual post-generation audit catching 4 real LLM issues (documented verbatim in `docs/data_card.md`). |
| **University Document Verification** (`data/documents/`, `data/source_register.csv`, `data/rule_registry_seed.csv`) | Human + Visual Page Inspection | Genuine official DTU PDFs were sourced directly by the team; every `rule_registry` threshold was visually verified against rendered pages of the genuine DTU PDFs. | Verified 0 real student PII in all PDFs, exact clause/printed-page/PDF-page traceability, and explicit `synthetic=Y` separation for evaluation conflict fixtures. |
| **Evaluation Harness & Report** (`eval/`) | Antigravity AI Assistant + Local Ollama `llama3.1:8b` | Built deterministic programmatic evaluation harness (`eval/run_eval.py`) and 30-question benchmark; executed primary 2-config comparison on live local Ollama `llama3.1:8b`. | All scores computed programmatically from persisted `AuditRecord` and response JSONs with raw outputs archived in `eval/results/`. |

---

## Team Sign-Off (Complete Before Final Submission)

| Team Member Name | Role | Signature | Date |
|---|---|---|---|
| *(Member 1 Name)* | | | |
| *(Member 2 Name)* | | | |
| *(Member 3 Name)* | | | |
| *(Member 4 Name)* | | | |
