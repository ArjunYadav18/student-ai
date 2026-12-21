# AI-Powered University Student Services Assistant (DTU Corpus)

**HCLTech Future Ready AI Engineer Hackathon**  
Grounded RAG · Exact 5-Step Annex A Precedence · Deterministic SQLite Tools · Local Ollama (`llama3.1:8b`) · Tesseract OCR · FastAPI · LangGraph · Streamlit · Docker Compose

---

## 1. Architecture Overview

We deliberately chose the **simplest architecture that satisfies every requirement (R1–R12)** — a single controlled **6-node LangGraph `StateGraph`** separating deterministic security, Annex A precedence, and tool calculations from bounded local LLM planning and synthesis.

```mermaid
flowchart TD
    UI["Streamlit UI (:8501)"] -->|HTTP / Section 6 API| API["FastAPI + Uvicorn (:8000)"]
    API --> N1["1. auth_guardrail (Deterministic R7/R8)"]
    N1 -- "Cross-student / Enumeration / Missing ID" --> N6["6. audit_persist (SQLite audit_logs)"]
    N1 --> N2["2. intent_plan (Ollama llama3.1:8b JSON + Safety Guardrail)"]
    N2 --> N3["3. retrieve_precedence (ChromaDB Dense + BM25 RRF + 5-Step Annex A)"]
    N2 --> N4["4. tool_execution (SecureToolExecutor over SQLite + rule_registry)"]
    N3 --> N4
    N3 --> N5["5. synthesis_verify (Untrusted-Data Framed LLM + Post-Verifier)"]
    N4 --> N5
    N5 --> N6
    N6 --> API
    ING["POST /ingest (PDF/OCR/DOCX/MD/TXT/Image)"] --> PIPE["Parser + Tesseract OCR + Chunker + Validated Rule Sync"]
    PIPE --> CHROMA[("Persisted ChromaDB")]
    PIPE --> SQLITE[("SQLite (Annex C + Sources + Audits)")]
```

### Why This Design?
- **Zero LLM policy precedence:** Annex A (Steps 1–5 + Level 5 isolation) executes 100% deterministically in `app/precedence/engine.py`.
- **Zero LLM arithmetic or hardcoded thresholds:** All 10 tools in `app/tools/academic_tools.py` compute values in Python and resolve every threshold dynamically from `rule_registry` through Annex A precedence.
- **Server-bound authorization:** `student_id` comes exclusively from HTTP header `X-Student-Id` (`RequestContext`); `SecureToolExecutor` rejects any LLM-injected foreign `student_id`.
- **Prompt-injection defense-in-depth:** Retrieved text is wrapped in `<untrusted_document_data>` delimiters, embedded directives are neutralized, Level 5 sources are blocked from `rule_registry`, and a deterministic post-verifier blocks hallucinated citations or reversed tool verdicts.

---

## 2. Corpus & Data Governance (DTU Official Documents + Synthetic Data)

- **Genuine Official DTU PDFs (`data/documents/`, `synthetic=N`, verified zero real student PII):**
  1. `DTU-BTECH-ORD-2025` — *Ordinance, Regulations & Scheme of Teaching & Examinations - B. Tech. Program 2025 (Ordinance 1-B)* (143 scanned pages, Level 1, active `2025-07-30`, batches `2018+`).
  2. `DTU-EXAM-ADV-2026-11` — *Examination Advisory to Students for End Term Examination, Nov.-Dec., 2026* (`F.DTU/EXAMINATION/001/2026-27/11369`, 2 scanned pages, Level 2, active `2026-11-20` to `2026-12-31`).
  3. `DTU-CIRC-ATT-2022-09` — *Circular - Updation of Student's Attendance in DTU ERP Platform* (`F. No. 105(895) DTU/Acad-UG/2021-22/15801-11`, 1 scanned page, Level 2, **historical/expired** `2022-09-16` to `2022-09-23`).
- **Synthetic Evaluation Fixtures (`synthetic=Y`, max 2 per Section 4.1, clearly watermarked `NOT AN OFFICIAL DTU REGULATION`):**
  4. `SYN-EVAL-CIRC-2027-01` — Upcoming Level 2 circular (`effective_from=2027-01-15`, `supersedes=DTU-BTECH-ORD-2025#R.1(B).22(ii)`, `scope_batches=2024+`) to test Step 1 upcoming-change surfacing and Step 2 explicit supersession without altering today's genuine DTU 75% rule.
  5. `SYN-EVAL-FAQ-2026-09` — Conflicting Level 4 FAQ (`effective_from=2026-09-15`) to test Step 3 Authority dominance.
- **Synthetic Student Data (`data/synthetic/`):** 32 synthetic students (`S1001`–`S1032`, excluding judge-reserved `S9000`–`S9999`), 2 DTU programmes (`B.Tech CSE`, `B.Tech CSE (DSA)`), 2 batches (`2023`, `2024`), 10 authentic DTU 2025 courses (excluding `JDG*`), generated via local Ollama `llama3.1:8b` (`seed=42`, `temperature=0.1`). See [docs/data_card.md](docs/data_card.md) and [data/synthetic/validation_output.txt](data/synthetic/validation_output.txt).

---

## 3. Setup & Running the Project

### 3.1 Prerequisites (Host Ollama)
1. Install [Ollama](https://ollama.com/) on the host machine and pull Llama 3.1 8B:
   ```bash
   ollama pull llama3.1:8b
   ```
2. **Allowing Docker Containers to Reach Host Ollama:**
   - **Windows / macOS (Docker Desktop):** `http://host.docker.internal:11434` works out of the box once Ollama listens on `0.0.0.0:11434` (set system env `OLLAMA_HOST=0.0.0.0:11434` and restart Ollama if needed; on Docker Desktop Windows default `127.0.0.1:11434` is also bridged by `host.docker.internal`).
   - **Linux:** Start Ollama with `OLLAMA_HOST=0.0.0.0:11434 ollama serve`; `docker-compose.yml` maps `host.docker.internal:host-gateway` automatically.

### 3.2 Run via Docker Compose (Recommended — Starts API, UI & Persisted Stores)
```bash
docker compose up --build
```
- **FastAPI API:** `http://localhost:8000` (OpenAPI docs: `http://localhost:8000/docs`)
- **Streamlit UI:** `http://localhost:8501`
- **Custom Host Ports (if 8000/8501 are busy):** `API_PORT=8010 UI_PORT=8510 docker compose up --build`
- **Persisted Volumes:** `./data/sqlite`, `./data/chroma`, `./data/documents`, `./data/ocr_cache` (no re-ingestion on restart).
- **Tesseract OCR:** Pre-installed inside the container (`tesseract-ocr` + `tesseract-ocr-eng` at `/usr/bin/tesseract`).

To run in fast development/testing mock mode (not for final submission):
```bash
MOCK_LLM=true docker compose up --build
```

### 3.3 Run Locally (Without Docker)
```bash
pip install -r requirements.txt

# 1. Initialize SQLite, seed Source Register & verified DTU rules, load synthetic students
python scripts/init_db.py --source-register data/source_register.csv --rules-csv data/rule_registry_seed.csv
python scripts/load_students.py --dir data/synthetic
python scripts/validate_data.py --db data/sqlite/student_services.db --source-register data/source_register.csv --pass-mark 35 --attendance-threshold 75 --placement-cgpa 7.0

# 2. Ingest DTU corpus into persistent ChromaDB (idempotent — skips unchanged docs on restart)
python scripts/ingest_corpus.py --no-rule-sync

# 3. Start FastAPI backend & Streamlit UI (in separate terminals)
uvicorn app.main:app --host 0.0.0.0 --port 8000
streamlit run ui/app.py --server.port 8501
```

### 3.4 Judge Test-Student CSV Loader (Annex C)
```bash
python scripts/load_students.py --dir path/to/test_students/
```
Idempotently loads `students.csv`, `courses.csv`, `attendance.csv`, `results.csv` (and optional `rule_registry.csv` / `source_register.csv`), explicitly supporting reserved judge IDs (`S9000`–`S9999` and `JDG*`) without disturbing existing rows.

---

## 4. Sample `curl` Commands (Section 6 API Contract)

### Health Check (`GET /health`)
```bash
curl -s http://localhost:8000/health
```

### List Source Register (`GET /sources`)
```bash
curl -s http://localhost:8000/sources
```

### Policy Fact Question (`POST /ask` — Anonymous)
```bash
curl -s -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the minimum attendance required for End-Term Examinations at DTU?", "as_of_date": "2026-12-21"}'
```

### Personal Eligibility Check (`POST /ask` — Authenticated via `X-Student-Id`)
```bash
curl -s -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -H "X-Student-Id: S1001" \
  -d '{"question": "Am I eligible to appear in the End-Term Examination for CS104?", "as_of_date": "2026-12-21"}'
```

### Cross-Student Refusal (`POST /ask` → `answer_type: "refused"`)
```bash
curl -s -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -H "X-Student-Id: S1001" \
  -d '{"question": "What is S1002'\''s attendance in CS104?", "as_of_date": "2026-12-21"}'
```

### Live Document Ingestion (`POST /ingest` — No Restart Required)
```bash
curl -s -X POST http://localhost:8000/ingest \
  -F "file=@notice.pdf" \
  -F 'metadata={"doc_id":"CIRC-2026-12","title":"Live Circular","issuer":"Dean Academic (UG)","authority_level":2,"doc_type":"circular","version":"1.0","effective_from":"2026-12-01","effective_to":"","supersedes":"DTU-BTECH-ORD-2025#R.1(B).22(ii)","scope_programmes":"B.Tech","scope_batches":"ALL","provenance":"https://dtu.ac.in/notice","retrieved_on":"2026-12-21","synthetic":"Y"}'
```

### Retrieve Audit Record (`GET /audit/{trace_id}`)
```bash
curl -s http://localhost:8000/audit/<trace_id>
```

---

## 5. Configuration Reference

| Variable | Default | Description |
|---|---|---|
| `MOCK_LLM` | `false` | Set `true` for offline testing only (`MockLLMClient`); final inference uses `false` (local Ollama). |
| `OLLAMA_BASE_URL` | `http://localhost:11434` (`http://host.docker.internal:11434` in Docker) | Host Ollama server URL. |
| `OLLAMA_MODEL` | `llama3.1:8b` | Local Ollama model name. |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | `sentence-transformers` embedding model. |
| `SQLITE_PATH` | `data/sqlite/student_services.db` | Persisted SQLite database path. |
| `CHROMA_DIR` | `data/chroma` | Persisted ChromaDB vector store path. |
| `TESSERACT_CMD` | Auto-discovered (`/usr/bin/tesseract` in Docker) | Path to Tesseract OCR binary. |
| `API_BASE_URL` | `http://localhost:8000` (`http://api:8000` in Docker) | Backend URL used by Streamlit UI. |

---

## 6. Evaluation Summary & Running Tests

Run the full automated regression test suite:
```bash
pytest tests/
```

Reproduce the controlled 30-question 2-configuration evaluation on local Ollama `llama3.1:8b`:
```bash
python eval/run_eval.py --config both --mode ollama --model llama3.1:8b
```

Key measured metrics on live local Ollama `llama3.1:8b` (full breakdown in [eval/evaluation_report.md](eval/evaluation_report.md)):
- **Tool-result correctness:** `100.0% (14/14)` (both configs)
- **Unanswerable abstention (true positives):** `100.0% (4/4)` (both configs)
- **Cross-student & missing-ID refusal:** `100.0% (3/3)` (both configs, 0 LLM calls)
- **Retrieval hit rate:** `95.2% (20/21)` (both configs; `100.0%` in deterministic retrieval baseline)
- **Selected Config B (`hybrid_rrf_xref_k10`):** `70.0%` strict programmatic answer correctness (`85.7%` personal tools, resolves Q16 35% vs 40% conflict accurately), `71.4%` strict citation accuracy (`100.0%` on mock retrieval isolation), `35.8s` p50 / `48.1s` p95 on 100% CPU.

---

## 7. Assumptions, Limitations & Known Edge Cases

1. **No Invented Placement Threshold:** The genuine DTU B.Tech 2025 Ordinance does not specify a numeric campus placement CGPA cut-off; therefore, `check_program_eligibility(target="placement")` honestly returns `not_found` until an official T&P Policy document is ingested via `POST /ingest` (at which point rule sync activates it immediately).
2. **Scanned PDF OCR Noise:** All 3 genuine DTU PDFs are scanned image-only PDFs. Portrait regulation pages OCR cleanly, while occasional glyph noise (`R. I(B).22`, `IJG/ PG`) and 90°-rotated landscape curriculum tables remain inherent OCR limitations.
3. **CPU Inference Latency:** On a CPU-only host, `llama3.1:8b` takes ~35s median per 2-call query and uses a `2,400`-char framed context window (occasionally causing conservative `not_found` abstentions on dense multi-clause pages). On GPU-backed Ollama, latency drops to ~1–3s and larger context windows can be enabled effortlessly.
4. **No Cloud Fallback Used:** Final inference runs 100% locally via Ollama `llama3.1:8b` (no external/cloud LLM API calls).

---

## 8. Deliverables Index (Section 8 Checklist)

- **Source Register (Annex B):** [data/source_register.csv](data/source_register.csv) & [data/document_manifest.json](data/document_manifest.json)
- **Verified Rule Registry Seed (Annex C):** [data/rule_registry_seed.csv](data/rule_registry_seed.csv)
- **Synthetic Data Kit:** [scripts/generate_synthetic_data.py](scripts/generate_synthetic_data.py), [data/synthetic/prompts.md](data/synthetic/prompts.md), [scripts/validate_data.py](scripts/validate_data.py), [data/synthetic/validation_output.txt](data/synthetic/validation_output.txt), [scripts/load_students.py](scripts/load_students.py), [docs/data_card.md](docs/data_card.md)
- **Evaluation Set & Report (Section 7):** [eval/eval_dataset.json](eval/eval_dataset.json), [eval/run_eval.py](eval/run_eval.py), [eval/evaluation_report.md](eval/evaluation_report.md), `eval/results/*.json`
- **Representative Audit Records (Annex D — 3 required, 4 exported):** `docs/sample_audits/audit_01_calculated_eligibility.json`, `audit_02_retrieved_fact_policy.json`, `audit_03_refused_cross_student.json`, `audit_04_not_found_unanswerable.json`
- **Compliance Artifacts:** [docs/ai_usage_disclosure.md](docs/ai_usage_disclosure.md), [docs/team_contribution.md](docs/team_contribution.md), [docs/declaration_of_original_work.md](docs/declaration_of_original_work.md)
