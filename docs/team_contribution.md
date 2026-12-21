# Team Contribution Statement

**Project:** HCLTech Future Ready AI Engineer Hackathon — AI-Powered University Student Services Assistant (DTU Corpus)  
**Team Name:** *(Enter Team Name)*  
**University:** Delhi Technological University (DTU)

*(Editable template — fill in each member's actual name, GitHub handle, owned components, and sign before final submission.)*

| Team Member | GitHub Handle | Primary Owned Components | Secondary / Review Contributions | Signature |
|---|---|---|---|---|
| *(Member 1)* | `@` | Architecture, FastAPI Section 6 API Contract (`app/main.py`, `app/api/`), LangGraph Orchestration (`app/agent/`), Ollama Client (`app/llm/`) | Code review, Docker & live demo verification | |
| *(Member 2)* | `@` | DTU Corpus Curation, Tesseract OCR & Multi-Format Ingestion (`app/ingestion/`), Persistent ChromaDB & Hybrid BM25 Retrieval (`app/retrieval/`), Annex A Precedence Engine (`app/precedence/`) | Live `POST /ingest` rule synchronization & OCR tests | |
| *(Member 3)* | `@` | SQLite Annex C Schema (`app/db/`), Deterministic Academic Tool Suite (`app/tools/`), Security/Privacy Guardrails & Prompt-Injection Defense (`app/security/`), Audit Store (`app/audit/`) | Synthetic student data kit (`scripts/generate_synthetic_data.py`, `scripts/validate_data.py`, `scripts/load_students.py`, `docs/data_card.md`) | |
| *(Member 4)* | `@` | Section 7 Evaluation Dataset & Harness (`eval/`), 2-Configuration Ablation Report, Minimal Streamlit UI (`ui/app.py`), Docker Compose Packaging & Documentation (`README.md`) | End-to-end QA, regression testing, sample audit exports | |

---

## Individual Q&A Preparedness Note (Section 9.4)
Every team member confirms they understand and can explain the complete end-to-end architecture, the exact 5-step Annex A Source Precedence Policy, how deterministic tools read `rule_registry`, how `POST /ingest` updates rules without restart, and how evaluation metrics were measured.
