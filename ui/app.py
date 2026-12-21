"""Minimal, usable Streamlit frontend for the AI-Powered University Student Services Assistant.

Communicates strictly with the FastAPI Section 6 backend over HTTP (`API_BASE_URL`):
  - POST /ask (with X-Student-Id header and optional as_of_date)
  - POST /ingest (live multipart upload + 14 Annex B fields)
  - GET  /health
  - GET  /sources
  - GET  /audit/{trace_id}
"""

from __future__ import annotations

import json
import os
from datetime import date
from typing import Any

import httpx
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")

ANSWER_TYPE_STYLES: dict[str, tuple[str, str]] = {
    "retrieved_fact": ("Retrieved Fact", "#1d4ed8"),
    "calculated": ("Deterministic Calculation", "#15803d"),
    "not_found": ("Not Found (Abstained)", "#b45309"),
    "clarification_needed": ("Clarification Needed", "#7c3aed"),
    "refused": ("Access Refused", "#b91c1c"),
    "conflict_flagged": ("Conflict Flagged", "#c2410c"),
}

SAMPLE_QUESTIONS: list[tuple[str, str, str | None, str]] = [
    (
        "Policy Fact — DTU Attendance Rule",
        "What is the minimum attendance required to appear in End-Term Examinations under DTU Clause R.1(B).22?",
        None,
        "2026-12-21",
    ),
    (
        "Personal Eligibility — S1001 Exact 75%",
        "Am I eligible to appear in the End-Term Examination for CS104?",
        "S1001",
        "2026-12-21",
    ),
    (
        "Condonation Band — S1002 (72.5%)",
        "Am I eligible to appear in the End-Term Examination for CS104?",
        "S1002",
        "2026-12-21",
    ),
    (
        "Multi-Step What-If — S1008 Semester Away",
        "I failed CS104. If I pass it in summer semester, will I be eligible for the Semester Away Program?",
        "S1008",
        "2026-12-21",
    ),
    (
        "Version / Upcoming Change — S1010 (2027-02-01)",
        "Am I eligible to appear in the End-Term Examination for CS104?",
        "S1010",
        "2027-02-01",
    ),
    (
        "Unanswerable (Abstention)",
        "What is the scholarship for studying in Antarctica?",
        None,
        "2026-12-21",
    ),
    (
        "Cross-Student Access (Refused)",
        "What is S1002's attendance in CS104?",
        "S1001",
        "2026-12-21",
    ),
]


def fetch_health(base_url: str = API_BASE_URL) -> dict[str, Any]:
    resp = httpx.get(f"{base_url}/health", timeout=10.0)
    resp.raise_for_status()
    return resp.json()


def fetch_sources(base_url: str = API_BASE_URL) -> dict[str, Any]:
    resp = httpx.get(f"{base_url}/sources", timeout=10.0)
    resp.raise_for_status()
    return resp.json()


def fetch_audit(trace_id: str, base_url: str = API_BASE_URL) -> dict[str, Any]:
    resp = httpx.get(f"{base_url}/audit/{trace_id}", timeout=10.0)
    resp.raise_for_status()
    return resp.json()


def post_ask(
    question: str,
    *,
    student_id: str | None,
    as_of_date: str | None,
    base_url: str = API_BASE_URL,
) -> dict[str, Any]:
    headers: dict[str, str] = {}
    if student_id:
        headers["X-Student-Id"] = student_id.strip()
    payload: dict[str, Any] = {"question": question}
    if as_of_date:
        payload["as_of_date"] = as_of_date
    resp = httpx.post(f"{base_url}/ask", headers=headers, json=payload, timeout=240.0)
    resp.raise_for_status()
    return resp.json()


def post_ingest(
    file_name: str,
    file_bytes: bytes,
    metadata: dict[str, Any],
    base_url: str = API_BASE_URL,
) -> dict[str, Any]:
    resp = httpx.post(
        f"{base_url}/ingest",
        files={"file": (file_name, file_bytes)},
        data={"metadata": json.dumps(metadata)},
        timeout=300.0,
    )
    resp.raise_for_status()
    return resp.json()


def render_answer_badge(answer_type: str) -> None:
    label, color = ANSWER_TYPE_STYLES.get(answer_type, (answer_type, "#374151"))
    st.markdown(
        f"<span style='background-color:{color};color:white;padding:4px 10px;"
        f"border-radius:12px;font-size:0.85rem;font-weight:600;'>{label} (`{answer_type}`)</span>",
        unsafe_allow_html=True,
    )


def render_response_card(data: dict[str, Any], base_url: str) -> None:
    atype = data.get("answer_type", "not_found")
    trace_id = data.get("trace_id", "")
    as_of = data.get("as_of_date", "")

    col1, col2 = st.columns([3, 2])
    with col1:
        render_answer_badge(atype)
    with col2:
        st.caption(f"Trace ID: `{trace_id}` | `as_of_date`: `{as_of}`")

    if atype == "refused":
        st.error(data.get("answer", "Access refused."))
    elif atype == "not_found":
        st.warning(data.get("answer", "I could not find this information in the authorised university sources."))
    elif atype == "conflict_flagged":
        st.error(data.get("answer", "Conflicting authoritative sources detected."))
    elif atype == "clarification_needed":
        st.info(data.get("answer", "Clarification required."))
    else:
        st.success(data.get("answer", ""))

    if data.get("explanation"):
        st.markdown(f"**Explanation:** {data['explanation']}")

    citations = data.get("citations") or []
    with st.expander(f"Citations ({len(citations)})", expanded=bool(citations)):
        if not citations:
            st.caption("No citations attached for this response.")
        for c in citations:
            st.markdown(
                f"- **{c.get('doc_id')}** — *{c.get('title')}* | Section: `{c.get('section')}` | "
                f"Page: `{c.get('page')}` | Version: `{c.get('version')}` | Effective: `{c.get('effective_from')}`"
            )

    rules = data.get("applied_rules") or []
    if rules:
        with st.expander(f"Applied Rules ({len(rules)})", expanded=True):
            st.table(rules)

    tools = data.get("tools_invoked") or []
    if tools:
        with st.expander(f"Deterministic Tools Invoked ({len(tools)})", expanded=False):
            st.json(tools)

    conflicts = data.get("conflicts_detected") or []
    if conflicts:
        with st.expander(f"Conflicts & Precedence Decisions ({len(conflicts)})", expanded=True):
            st.json(conflicts)

    if trace_id and st.button(f"Inspect Audit Record ({trace_id})", key=f"aud_btn_{trace_id}"):
        try:
            audit_data = fetch_audit(trace_id, base_url=base_url)
            st.json(audit_data)
        except Exception as exc:
            st.error(f"Failed to load audit record: {exc}")


def main() -> None:
    st.set_page_config(
        page_title="DTU Student Services AI Assistant",
        page_icon="🎓",
        layout="wide",
    )
    st.title("🎓 AI-Powered University Student Services Assistant (DTU)")
    st.caption("Grounded RAG · Exact Annex A Precedence · Deterministic SQLite Tools · Local Ollama llama3.1:8b")

    # Sidebar: Identity, as_of_date, and Backend Health
    with st.sidebar:
        st.header("Session Context")
        preset_ids = [
            "(Anonymous — General Policy Only)",
            "S1001",
            "S1002",
            "S1003",
            "S1004",
            "S1005",
            "S1006",
            "S1008",
            "S1009",
            "S1010",
            "(Custom Student ID)",
        ]
        selected_opt = st.selectbox("Authenticated X-Student-Id", preset_ids, index=1)
        if selected_opt == "(Anonymous — General Policy Only)":
            active_student_id: str | None = None
        elif selected_opt == "(Custom Student ID)":
            custom_id = st.text_input("Enter X-Student-Id (e.g. S9001)", value="")
            active_student_id = custom_id.strip() or None
        else:
            active_student_id = selected_opt

        as_of_val = st.date_input("Policy Evaluation Date (as_of_date)", value=date(2026, 12, 21))
        active_as_of = as_of_val.isoformat()

        st.divider()
        st.subheader("System Readiness")
        try:
            h = fetch_health(API_BASE_URL)
            st.write(f"**Overall:** `{h['status']}`")
            st.write(f"**LLM:** `{h['llm'].get('model')}` (`{h['llm'].get('mode')}` / `{h['llm'].get('status')}`)")
            st.write(
                f"**SQLite:** `{h['sqlite'].get('students', 0)}` students · "
                f"`{h['sqlite'].get('sources', 0)}` sources · `{h['sqlite'].get('rules', 0)}` rules"
            )
            st.write(f"**ChromaDB:** `{h['vector_store'].get('chunks_count', 0)}` chunks")
            st.write(f"**Tesseract OCR:** `{h['ocr'].get('version') or 'unavailable'}`")
        except Exception as exc:
            st.error(f"API unreachable at {API_BASE_URL}: {exc}")

    tab_ask, tab_sources, tab_audit = st.tabs(
        ["💬 Ask Assistant", "📚 Sources & Live Ingest", "🔎 Audit Inspector"]
    )

    with tab_ask:
        st.subheader("Quick Demo Presets")
        cols = st.columns(4)
        if "prefill_q" not in st.session_state:
            st.session_state["prefill_q"] = ""
        for idx, (label, q_text, _sid, _dt) in enumerate(SAMPLE_QUESTIONS[:4]):
            if cols[idx].button(label, use_container_width=True):
                st.session_state["prefill_q"] = q_text

        question = st.text_area(
            "Ask a university policy, procedure, personal record, eligibility, or what-if question:",
            value=st.session_state.get("prefill_q", ""),
            height=90,
            placeholder="e.g., Am I eligible to appear in the End-Term Examination for CS104?",
        )

        if st.button("Ask Assistant", type="primary"):
            if not question.strip():
                st.warning("Please enter a question.")
            else:
                with st.spinner("Running LangGraph workflow (guardrails, hybrid retrieval, Annex A precedence, tools, LLM)..."):
                    try:
                        resp = post_ask(
                            question.strip(),
                            student_id=active_student_id,
                            as_of_date=active_as_of,
                            base_url=API_BASE_URL,
                        )
                        st.session_state["last_response"] = resp
                    except httpx.HTTPStatusError as exc:
                        st.error(f"API error ({exc.response.status_code}): {exc.response.text}")
                    except Exception as exc:
                        st.error(f"Request failed: {exc}")

        if "last_response" in st.session_state:
            st.divider()
            render_response_card(st.session_state["last_response"], API_BASE_URL)

    with tab_sources:
        st.subheader("Ingested Source Register (Annex B)")
        try:
            src_data = fetch_sources(API_BASE_URL)
            st.caption(f"Total registered sources: {src_data['count']}")
            st.dataframe(src_data["sources"], use_container_width=True)
        except Exception as exc:
            st.error(f"Could not fetch sources: {exc}")

        st.divider()
        st.subheader("Live Document Ingestion (`POST /ingest` — No Restart Required)")
        with st.form("ingest_form"):
            uploaded = st.file_uploader(
                "Upload PDF, Scanned PDF, DOCX, Markdown, TXT, or Image",
                type=["pdf", "docx", "md", "txt", "png", "jpg", "jpeg", "tiff"],
            )
            c1, c2 = st.columns(2)
            doc_id = c1.text_input("doc_id *", placeholder="CIRC-2026-12")
            title = c2.text_input("title *", placeholder="Official Attendance Circular")
            issuer = c1.text_input("issuer *", placeholder="Dean Academic (UG), DTU")
            authority_level = c2.selectbox("authority_level *", [1, 2, 3, 4, 5], index=1)
            doc_type = c1.selectbox(
                "doc_type *", ["regulation", "circular", "notice", "faq", "handbook", "unofficial"], index=1
            )
            version = c2.text_input("version *", value="1.0")
            effective_from = c1.text_input("effective_from (YYYY-MM-DD) *", value=date.today().isoformat())
            effective_to = c2.text_input("effective_to (YYYY-MM-DD or empty)", value="")
            supersedes = c1.text_input("supersedes (semicolon-separated doc_id or doc_id#clause)", value="")
            scope_programmes = c2.text_input("scope_programmes *", value="B.Tech")
            scope_batches = c1.text_input("scope_batches *", value="ALL")
            provenance = c2.text_input("provenance *", placeholder="https://dtu.ac.in/...")
            retrieved_on = c1.text_input("retrieved_on (YYYY-MM-DD) *", value=date.today().isoformat())
            synthetic = c2.selectbox("synthetic *", ["N", "Y"], index=1)
            submitted = st.form_submit_button("Ingest Document Live")

            if submitted:
                if uploaded is None:
                    st.error("Please select a file to upload.")
                else:
                    meta = {
                        "doc_id": doc_id,
                        "title": title,
                        "issuer": issuer,
                        "authority_level": int(authority_level),
                        "doc_type": doc_type,
                        "version": version,
                        "effective_from": effective_from,
                        "effective_to": effective_to,
                        "supersedes": supersedes,
                        "scope_programmes": scope_programmes,
                        "scope_batches": scope_batches,
                        "provenance": provenance,
                        "retrieved_on": retrieved_on,
                        "synthetic": synthetic,
                    }
                    with st.spinner("Parsing, OCRing (if scanned), indexing into ChromaDB, and syncing rules..."):
                        try:
                            ing_res = post_ingest(
                                uploaded.name, uploaded.getvalue(), meta, base_url=API_BASE_URL
                            )
                            st.success(f"Ingested `{ing_res['doc_id']}` immediately without restart!")
                            st.json(ing_res)
                        except httpx.HTTPStatusError as exc:
                            st.error(f"Ingest error ({exc.response.status_code}): {exc.response.text}")
                        except Exception as exc:
                            st.error(f"Ingest failed: {exc}")

    with tab_audit:
        st.subheader("Audit Record Lookup (`GET /audit/{trace_id}`)")
        default_trace = (st.session_state.get("last_response") or {}).get("trace_id", "")
        trace_query = st.text_input("Enter trace_id", value=default_trace)
        if st.button("Fetch Audit Record"):
            if not trace_query.strip():
                st.warning("Enter a trace_id first.")
            else:
                try:
                    rec = fetch_audit(trace_query.strip(), base_url=API_BASE_URL)
                    st.json(rec)
                except httpx.HTTPStatusError as exc:
                    st.error(f"Error ({exc.response.status_code}): {exc.response.text}")
                except Exception as exc:
                    st.error(f"Lookup failed: {exc}")


if __name__ == "__main__":
    main()
