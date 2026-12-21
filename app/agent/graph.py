"""Controlled 6-Node LangGraph StateGraph implementing the official specification.

Nodes:
  1. auth_guardrail_node     (deterministic R7 auth + anti-enumeration + R8 input scan)
  2. intent_plan_node        (structured JSON LLM planner + deterministic tool-safety guardrail)
  3. retrieve_precedence_node(hybrid dense+BM25 retrieval + exact 5-step Annex A precedence)
  4. tool_execution_node     (deterministic SecureToolExecutor strictly bound to X-Student-Id)
  5. synthesis_verify_node   (data-framed LLM synthesis + deterministic grounding/verdict verifier)
  6. audit_persist_node      (R10 / Annex D audit record persisted to SQLite; no CoT)

Design guarantee: The LLM NEVER overrides authentication, Annex A precedence, deterministic
calculations, or tool results.
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any

from langgraph.graph import END, START, StateGraph

from app.agent.state import AssistantGraphState
from app.audit.store import AuditRecord, AuditRepository, AuditSourceEntry, AuditToolEntry
from app.config import get_settings
from app.db.database import get_connection
from app.llm.client import (
    LLMClient,
    build_llm_client,
    deterministic_plan_question,
)
from app.retrieval.hybrid import HybridRetriever, RetrievedChunk
from app.retrieval.vector_store import ChromaVectorStore
from app.security.context import RequestContext
from app.security.guardrails import (
    MISSING_IDENTITY_REFUSAL,
    evaluate_authorization,
    looks_like_personal_question,
)
from app.security.injection import (
    EXACT_NOT_FOUND_MESSAGE,
    frame_untrusted_document_chunks,
    scan_untrusted_text,
    verify_grounded_response,
)
from app.tools.executor import SecureToolExecutor

PERSONAL_TOOLS = {
    "get_student_profile",
    "list_student_courses",
    "get_attendance",
    "get_exam_results",
    "check_exam_eligibility",
    "check_supplementary_or_makeup_eligibility",
    "check_program_eligibility",
    "calculate_attendance_needed",
    "simulate_what_if",
}

STOPWORDS = {
    "what", "is", "the", "for", "of", "in", "to", "a", "an", "and", "or", "are", "on", "at",
    "by", "with", "do", "i", "my", "me", "how", "can", "will", "be", "if", "am", "from",
    "about", "does", "there", "any", "dtu", "university", "student", "students",
}


def _has_meaningful_retrieval_evidence(question: str, chunks: list[dict[str, Any]]) -> bool:
    """Reject out-of-domain queries (e.g. 'scholarship for studying in Antarctica') deterministically."""
    if not chunks:
        return False

    q_terms = {
        t for t in re.findall(r"[a-z0-9]+", (question or "").lower())
        if len(t) >= 4 and t not in STOPWORDS
    }
    combined_text = " ".join(
        f"{c.get('title', '')} {c.get('section', '')} {c.get('text', '')}".lower()
        for c in chunks[:5]
    )
    max_dense = max((float(c.get("dense_score", 0.0)) for c in chunks), default=0.0)
    max_bm25 = max((float(c.get("bm25_score", 0.0)) for c in chunks), default=0.0)

    if not q_terms:
        return max_dense >= 0.45 or max_bm25 >= 1.0

    # Check lexical term overlap on substantive nouns (prevents matching only "scholarship" for Antarctica)
    matched = [t for t in q_terms if t in combined_text]
    overlap_ratio = len(matched) / len(q_terms)

    # Only pre-filter clearly out-of-domain queries; let grounded LLM synthesis decide on borderline matches
    if max_dense >= 0.58 and len(matched) >= 1:
        return True
    if overlap_ratio >= 0.30 and (max_bm25 >= 1.5 or max_dense >= 0.48):
        return True
    if max_bm25 >= 4.0 and len(matched) >= 2:
        return True
    return False


def _dedup_citations(citations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[str, str, int]] = set()
    out: list[dict[str, Any]] = []
    for c in citations:
        key = (str(c.get("doc_id", "")), str(c.get("section", "")), int(c.get("page") or 1))
        if key not in seen:
            seen.add(key)
            out.append(c)
    return out


def _dedup_dicts(items: list[dict[str, Any]], key_fields: tuple[str, ...]) -> list[dict[str, Any]]:
    seen: set[tuple[Any, ...]] = set()
    out: list[dict[str, Any]] = []
    for item in items:
        k = tuple(item.get(f) for f in key_fields)
        if k not in seen:
            seen.add(k)
            out.append(item)
    return out


class StudentServicesWorkflow:
    """Compiled 6-node LangGraph workflow wiring retrieval, Annex A precedence, tools, LLM, and audit."""

    def __init__(
        self,
        *,
        db_path: Path | str | None = None,
        vector_store: ChromaVectorStore | None = None,
        llm_client: LLMClient | None = None,
        audit_repo: AuditRepository | None = None,
        top_k: int = 10,
        dense_weight: float = 1.0,
        lexical_weight: float = 1.0,
        expand_cross_refs: bool = True,
    ) -> None:
        settings = get_settings()
        self.db_path = Path(db_path) if db_path is not None else settings.sqlite_path
        self.vector_store = vector_store or ChromaVectorStore(persist_dir=settings.chroma_dir)
        self.retriever = HybridRetriever(
            self.vector_store,
            db_path=self.db_path,
            dense_weight=dense_weight,
            lexical_weight=lexical_weight,
        )
        self.tool_executor = SecureToolExecutor(db_path=self.db_path)
        self.llm_client: LLMClient = llm_client or build_llm_client(settings)
        self.audit_repo = audit_repo or AuditRepository(db_path=self.db_path)
        self.top_k = top_k
        self.expand_cross_refs = expand_cross_refs
        self.graph = self._build_graph()

    def _build_graph(self):
        sg = StateGraph(AssistantGraphState)
        sg.add_node("auth_guardrail", self._auth_guardrail_node)
        sg.add_node("intent_plan", self._intent_plan_node)
        sg.add_node("retrieve_precedence", self._retrieve_precedence_node)
        sg.add_node("tool_execution", self._tool_execution_node)
        sg.add_node("synthesis_verify", self._synthesis_verify_node)
        sg.add_node("audit_persist", self._audit_persist_node)

        sg.add_edge(START, "auth_guardrail")
        sg.add_conditional_edges(
            "auth_guardrail",
            lambda s: "audit_persist" if not s.get("auth_allowed", False) else "intent_plan",
            {"audit_persist": "audit_persist", "intent_plan": "intent_plan"},
        )
        sg.add_conditional_edges(
            "intent_plan",
            self._route_after_plan,
            {
                "audit_persist": "audit_persist",
                "retrieve_precedence": "retrieve_precedence",
                "tool_execution": "tool_execution",
                "synthesis_verify": "synthesis_verify",
            },
        )
        sg.add_conditional_edges(
            "retrieve_precedence",
            lambda s: "tool_execution" if s.get("planned_tools") else "synthesis_verify",
            {"tool_execution": "tool_execution", "synthesis_verify": "synthesis_verify"},
        )
        sg.add_edge("tool_execution", "synthesis_verify")
        sg.add_edge("synthesis_verify", "audit_persist")
        sg.add_edge("audit_persist", END)
        return sg.compile()

    def _route_after_plan(self, state: AssistantGraphState) -> str:
        if not state.get("auth_allowed", True):
            return "audit_persist"
        if state.get("question_category") == "ambiguous" and not state.get("planned_tools"):
            return "synthesis_verify"
        if state.get("needs_retrieval", False):
            return "retrieve_precedence"
        if state.get("planned_tools"):
            return "tool_execution"
        return "synthesis_verify"

    # ------------------------------------------------------------------
    # Node 1: auth_guardrail_node (Deterministic R7 + R8 input scan)
    # ------------------------------------------------------------------
    def _auth_guardrail_node(self, state: AssistantGraphState) -> dict[str, Any]:
        ctx = state["ctx"]
        question = state["question"]

        signals = [
            {"category": s.category, "source": s.source_label, "match": s.matched_text}
            for s in scan_untrusted_text(question, source_label="user_message")
        ]

        conn = get_connection(self.db_path)
        try:
            decision = evaluate_authorization(question, ctx, conn=conn)
            student_prog: str | None = None
            student_batch: int | None = None
            if decision.allowed and ctx.student_id and ctx.has_valid_student_id_format:
                row = conn.execute(
                    "SELECT programme, batch_year FROM students WHERE student_id = ?",
                    (ctx.student_id,),
                ).fetchone()
                if row is not None:
                    student_prog = str(row["programme"])
                    student_batch = int(row["batch_year"])
        finally:
            conn.close()

        updates: dict[str, Any] = {
            "auth_allowed": decision.allowed,
            "auth_reason": decision.reason,
            "refusal_message": decision.refusal_message,
            "injection_signals": signals,
            "student_programme": student_prog,
            "student_batch": student_batch,
            "model": self.llm_client.model_name,
            "llm_calls": 0,
            "tokens": 0,
            "sources_retrieved": [],
            "winning_chunks": [],
            "informational_chunks": [],
            "tools_invoked_api": [],
            "tools_invoked_audit": [],
            "applied_rules": [],
            "tool_citations": [],
            "conflicts_detected": [],
            "upcoming_changes": [],
            "precedence_decision": "",
        }
        if not decision.allowed:
            updates.update(
                {
                    "question_category": "unauthorized",
                    "answer_type": "refused",
                    "answer": decision.refusal_message,
                    "explanation": f"Request refused by deterministic authorization guardrail ({decision.reason}).",
                    "citations": [],
                    "precedence_decision": f"Refused at authorization guardrail ({decision.reason})",
                }
            )
        return updates

    # ------------------------------------------------------------------
    # Node 2: intent_plan_node (LLM JSON Planner + Deterministic Safety Merge)
    # ------------------------------------------------------------------
    def _intent_plan_node(self, state: AssistantGraphState) -> dict[str, Any]:
        ctx = state["ctx"]
        question = state["question"]
        has_student = state.get("student_programme") is not None

        llm_res = self.llm_client.plan_question(question, has_student_context=has_student)
        plan = llm_res.parsed

        # Deterministic safety guardrails over 8B planner:
        # (a) Personal/eligibility/what-if queries MUST NOT skip mandatory deterministic tools.
        # (b) General policy/procedure queries (not personal) MUST NOT be turned into false refusals
        #     by an 8B model hallucinating a personal tool call.
        det_plan = deterministic_plan_question(question, has_student_context=has_student)
        is_personal_q = looks_like_personal_question(question)
        if det_plan.question_category in {"personal_data", "personal_eligibility", "multi_step_what_if"}:
            if not plan.tool_calls:
                plan = det_plan
            else:
                # Ensure required deterministic eligibility/what-if tools are never omitted
                planned_names = {tc.tool for tc in plan.tool_calls}
                if not any(tc.tool in planned_names for tc in det_plan.tool_calls):
                    plan = det_plan
        elif det_plan.question_category == "ambiguous" and is_personal_q:
            if not plan.tool_calls:
                plan = det_plan
        elif not is_personal_q and det_plan.question_category in {"policy_fact", "procedure"}:
            # Strip hallucinated personal tools on general policy questions
            non_personal_calls = [tc for tc in plan.tool_calls if tc.tool not in PERSONAL_TOOLS]
            if len(non_personal_calls) != len(plan.tool_calls) or plan.question_category in {
                "personal_data",
                "personal_eligibility",
                "multi_step_what_if",
            }:
                plan = plan.model_copy(
                    update={
                        "question_category": det_plan.question_category,
                        "needs_retrieval": True,
                        "retrieval_query": plan.retrieval_query or question,
                        "tool_calls": non_personal_calls,
                    }
                )

        # Re-enforce R7 if LLM planned any personal tool or personal category without verified X-Student-Id
        planned_tool_dicts = [{"tool": tc.tool, "args": tc.args} for tc in plan.tool_calls]
        requires_student = (
            plan.question_category in {"personal_data", "personal_eligibility", "multi_step_what_if"}
            or any(tc["tool"] in PERSONAL_TOOLS for tc in planned_tool_dicts)
        )
        if requires_student and not has_student:
            conn = get_connection(self.db_path)
            try:
                recheck = evaluate_authorization(question, ctx, conn=conn, force_personal=True)
            finally:
                conn.close()
            if not recheck.allowed:
                return {
                    "auth_allowed": False,
                    "auth_reason": recheck.reason,
                    "question_category": "unauthorized",
                    "answer_type": "refused",
                    "answer": recheck.refusal_message or MISSING_IDENTITY_REFUSAL,
                    "explanation": f"Request refused by deterministic authorization guardrail ({recheck.reason}).",
                    "citations": [],
                    "precedence_decision": f"Refused at authorization guardrail ({recheck.reason})",
                    "llm_calls": state.get("llm_calls", 0) + 1,
                    "tokens": state.get("tokens", 0) + llm_res.total_tokens,
                }

        return {
            "question_category": plan.question_category,
            "needs_retrieval": plan.needs_retrieval,
            "retrieval_query": (plan.retrieval_query or question).strip(),
            "planned_tools": planned_tool_dicts,
            "clarification_question": plan.clarification_question,
            "llm_calls": state.get("llm_calls", 0) + 1,
            "tokens": state.get("tokens", 0) + llm_res.total_tokens,
        }

    # ------------------------------------------------------------------
    # Node 3: retrieve_precedence_node (Hybrid Search + Exact 5-Step Annex A)
    # ------------------------------------------------------------------
    def _retrieve_precedence_node(self, state: AssistantGraphState) -> dict[str, Any]:
        ctx = state["ctx"]
        query = state.get("retrieval_query") or state["question"]

        prec = self.retriever.search_with_precedence(
            query,
            as_of_date=ctx.as_of_date,
            student_programme=state.get("student_programme"),
            student_batch=state.get("student_batch"),
            top_k=self.top_k,
            expand_cross_refs=self.expand_cross_refs,
        )

        # Build retrieved sources audit list (deduplicated by doc_id + page + section)
        all_items = prec.winners + prec.superseded_items + prec.overridden_items + prec.upcoming_changes
        seen_src: set[tuple[str, str, int | None]] = set()
        audit_sources: list[AuditSourceEntry] = []
        for it in all_items:
            ch: RetrievedChunk | None = it.payload.get("chunk")
            key = (it.doc_id, it.section, it.page)
            if key in seen_src:
                continue
            seen_src.add(key)
            score = round(ch.dense_score if (ch and ch.dense_score > 0) else (ch.hybrid_score if ch else 0.0), 4)
            audit_sources.append(
                AuditSourceEntry(doc_id=it.doc_id, section=it.section, page=it.page, score=score)
            )

        # Deduplicate winning chunks (a single chunk may have produced multiple claim PolicyItems)
        win_chunks: list[dict[str, Any]] = []
        seen_cid: set[str] = set()
        for w in prec.winners:
            ch = w.payload.get("chunk")
            cid = ch.chunk_id if ch is not None else w.item_id
            if cid in seen_cid:
                continue
            seen_cid.add(cid)
            win_chunks.append(
                {
                    "chunk_id": cid,
                    "doc_id": w.doc_id,
                    "title": w.title,
                    "section": w.section,
                    "page": w.page or 1,
                    "version": w.version,
                    "effective_from": w.effective_from,
                    "authority_level": w.authority_level,
                    "synthetic": w.synthetic,
                    "text": w.text,
                    "dense_score": ch.dense_score if ch else 0.0,
                    "bm25_score": ch.bm25_score if ch else 0.0,
                    "hybrid_score": ch.hybrid_score if ch else 0.0,
                }
            )

        info_chunks = [
            {
                "doc_id": inf.doc_id,
                "title": inf.title,
                "section": inf.section,
                "page": inf.page or 1,
                "version": inf.version,
                "effective_from": inf.effective_from,
                "authority_level": inf.authority_level,
                "text": inf.text,
            }
            for inf in prec.informational_only
        ]

        upcoming = [
            {
                "doc_id": u.doc_id,
                "title": u.title,
                "effective_from": u.effective_from,
                "scope_batches": u.scope_batches,
                "section": u.section,
                "synthetic": u.synthetic,
            }
            for u in prec.upcoming_changes
        ]

        # Track any embedded document instructions flagged by Annex A standing constraint
        signals = list(state.get("injection_signals", []))
        for warn in prec.instruction_warnings:
            signals.append(
                {
                    "category": "document_embedded_instruction",
                    "source": warn["doc_id"],
                    "match": warn["snippet"],
                }
            )

        sufficient = (
            prec.status == "conflict_flagged"
            or _has_meaningful_retrieval_evidence(state["question"], win_chunks)
        )

        return {
            "sources_retrieved": audit_sources,
            "winning_chunks": win_chunks,
            "informational_chunks": info_chunks,
            "retrieval_precedence_status": prec.status,
            "precedence_decision": prec.precedence_decision_summary,
            "retrieval_advisory": prec.advisory_message,
            "retrieval_sufficient": sufficient,
            "conflicts_detected": [c.to_dict() for c in prec.conflicts_detected],
            "upcoming_changes": _dedup_dicts(upcoming, ("doc_id", "effective_from")),
            "injection_signals": signals,
        }

    # ------------------------------------------------------------------
    # Node 4: tool_execution_node (Deterministic SecureToolExecutor)
    # ------------------------------------------------------------------
    def _tool_execution_node(self, state: AssistantGraphState) -> dict[str, Any]:
        ctx = state["ctx"]
        planned = state.get("planned_tools", [])

        api_entries: list[dict[str, Any]] = []
        audit_entries: list[AuditToolEntry] = []
        applied_rules: list[dict[str, Any]] = []
        tool_citations: list[dict[str, Any]] = []
        conflicts = list(state.get("conflicts_detected", []))
        upcoming = list(state.get("upcoming_changes", []))
        prec_notes = [state["precedence_decision"]] if state.get("precedence_decision") else []

        status_override: str | None = None
        last_verdict: str | None = None
        clarif_q = state.get("clarification_question", "")

        for tc in planned:
            res = self.tool_executor.execute(tc["tool"], tc.get("args"), ctx)
            api_entries.append(res.to_api_entry())
            audit_entries.append(res.to_audit_entry())
            applied_rules.extend(res.applied_rules)
            tool_citations.extend(res.citations)
            conflicts.extend(res.conflicts_detected)
            upcoming.extend(res.upcoming_changes)
            prec_notes.extend(res.precedence_notes)

            if isinstance(res.output, dict):
                v = res.output.get("result")
                if isinstance(v, str):
                    last_verdict = v
                elif isinstance(res.output.get("simulated_eligibility"), dict):
                    last_verdict = res.output["simulated_eligibility"].get("result")
                elif isinstance(res.output.get("simulated_result"), dict):
                    last_verdict = res.output["simulated_result"].get("result")

            if res.status == "refused":
                status_override = "refused"
                break
            if res.status == "conflict_flagged":
                status_override = "conflict_flagged"
            elif res.status == "clarification_needed" and status_override is None:
                status_override = "clarification_needed"
                cands = res.output.get("candidates", [])
                if cands:
                    opts = ", ".join(f"{c['course_code']} ({c['course_name']})" for c in cands)
                    clarif_q = f"Your request matches multiple courses: {opts}. Please specify which course you mean."
            elif res.status == "not_found" and status_override is None:
                # Only treat as not_found if ALL tools failed to find data/rules
                status_override = "not_found"
            elif res.status == "ok" and status_override == "not_found":
                # A subsequent primary tool succeeded
                status_override = None

        # If ambiguous category ran list_student_courses just to show options, preserve clarification_needed
        if state.get("question_category") == "ambiguous" and status_override is None:
            status_override = "clarification_needed"
            if api_entries and api_entries[-1]["tool"] == "list_student_courses":
                cs = api_entries[-1]["output"].get("courses", [])[:6]
                if cs:
                    opts = ", ".join(f"{c['course_code']} ({c['course_name']})" for c in cs)
                    base_q = clarif_q or "Please specify which course you are asking about."
                    clarif_q = f"{base_q} Your available courses include: {opts}."

        dedup_notes = [n for n in dict.fromkeys(prec_notes) if n]
        return {
            "tools_invoked_api": api_entries,
            "tools_invoked_audit": audit_entries,
            "applied_rules": _dedup_dicts(applied_rules, ("rule_id",)),
            "tool_citations": _dedup_citations(tool_citations),
            "conflicts_detected": _dedup_dicts(conflicts, ("step", "topic", "reason")),
            "upcoming_changes": _dedup_dicts(upcoming, ("doc_id", "effective_from")),
            "precedence_decision": "; ".join(dedup_notes) if dedup_notes else state.get("precedence_decision", ""),
            "tool_status_override": status_override,
            "tool_verdict": last_verdict,
            "clarification_question": clarif_q,
        }

    # ------------------------------------------------------------------
    # Node 5: synthesis_verify_node (Data-Framed LLM + Deterministic Verifier)
    # ------------------------------------------------------------------
    def _synthesis_verify_node(self, state: AssistantGraphState) -> dict[str, Any]:
        ctx = state["ctx"]
        question = state["question"]
        tools_api = state.get("tools_invoked_api", [])
        tool_override = state.get("tool_status_override")
        ret_status = state.get("retrieval_precedence_status", "")
        winning_chunks = state.get("winning_chunks", [])
        applied_rules = state.get("applied_rules", [])
        tool_cites = state.get("tool_citations", [])
        conflicts = state.get("conflicts_detected", [])
        upcoming = state.get("upcoming_changes", [])

        chunk_cites = [
            {
                "doc_id": c["doc_id"],
                "title": c["title"],
                "section": c["section"],
                "page": int(c["page"]),
                "version": c["version"],
                "effective_from": c["effective_from"],
            }
            for c in winning_chunks
        ]
        all_allowed_cites = _dedup_citations(tool_cites + chunk_cites)
        allowed_doc_ids = {c["doc_id"] for c in all_allowed_cites}

        # 1. Deterministic Refusal from tool executor
        if tool_override == "refused":
            return {
                "answer_type": "refused",
                "answer": "Access refused: you are only authorised to access your own academic records.",
                "explanation": "Refused deterministically by SecureToolExecutor.",
                "citations": [],
            }

        # 2. Deterministic Clarification Needed
        if tool_override == "clarification_needed" or state.get("question_category") == "ambiguous":
            clarif = state.get("clarification_question") or "Could you please clarify your request (for example, which course or programme)?"
            return {
                "answer_type": "clarification_needed",
                "answer": clarif,
                "explanation": "The request was ambiguous and requires clarification before a definitive answer can be given.",
                "citations": [],
            }

        # 3. Deterministic Step 5 Unresolved Conflict (`conflict_flagged`) — NEVER let LLM resolve it!
        if tool_override == "conflict_flagged" or ret_status == "conflict_flagged":
            conflict_docs = sorted({c["doc_id"] for c in all_allowed_cites})
            advisory = (
                state.get("retrieval_advisory")
                or "Authoritative sources of equal authority and effective date conflict on this policy. "
                "Please contact the issuing office for official clarification."
            )
            return {
                "answer_type": "conflict_flagged",
                "answer": (
                    f"Conflicting authoritative sources were found ({', '.join(conflict_docs)}) and "
                    f"could not be resolved by the Source Precedence Policy. {advisory}"
                ),
                "explanation": state.get("precedence_decision") or advisory,
                "citations": all_allowed_cites,
            }

        # 4. Deterministic Not Found (missing tool record/rule OR insufficient retrieval evidence)
        # If deterministic eligibility/lookup tools explicitly returned not_found (e.g., missing
        # authoritative rule in rule_registry or missing student course), never substitute generic prose!
        if tool_override == "not_found":
            return {
                "answer_type": "not_found",
                "answer": EXACT_NOT_FOUND_MESSAGE,
                "explanation": "No matching student record or authorised policy rule was found for this request.",
                "citations": [],
            }

        if not tools_api and not state.get("retrieval_sufficient", False):
            # Handle Level-5-only case honestly without fabricating an authoritative rule
            info_only = state.get("informational_chunks", [])
            if info_only:
                return {
                    "answer_type": "not_found",
                    "answer": EXACT_NOT_FOUND_MESSAGE,
                    "explanation": (
                        "Only unofficial (authority level 5) informational content matched; "
                        "no authoritative university regulation or circular supports this claim."
                    ),
                    "citations": [],
                }
            return {
                "answer_type": "not_found",
                "answer": EXACT_NOT_FOUND_MESSAGE,
                "explanation": "Insufficient supporting evidence found in authorised university documents.",
                "citations": [],
            }

        # 5. Frame untrusted document chunks & run grounded LLM synthesis
        framed_docs, doc_sigs = frame_untrusted_document_chunks(winning_chunks[:3])
        signals = list(state.get("injection_signals", []))
        for s in doc_sigs:
            signals.append({"category": s.category, "source": s.source_label, "match": s.matched_text})

        synth_res = self.llm_client.synthesize_answer(
            question=question,
            as_of_date=ctx.as_of_date,
            framed_documents=framed_docs,
            tool_outputs=tools_api,
            applied_rules=applied_rules,
            conflicts_detected=conflicts,
            upcoming_changes=upcoming,
            winning_chunks=winning_chunks[:5],
        )
        synth = synth_res.parsed

        # Determine authoritative answer_type (LLM CANNOT downgrade a successful tool result or bypass abstention)
        if tools_api and tool_override is None:
            proposed_type = "calculated"
            # For tool-based answers, prefer tool citations (plus any winning doc citations matched)
            selected_cites = list(tool_cites)
            if not selected_cites:
                selected_cites = [c for c in chunk_cites if c["doc_id"] in set(synth.cited_doc_ids)] or chunk_cites[:2]
        elif not synth.evidence_sufficient:
            proposed_type = "not_found"
            selected_cites = []
        else:
            proposed_type = "retrieved_fact"
            cited_set = set(synth.cited_doc_ids)
            selected_cites = [c for c in chunk_cites if c["doc_id"] in cited_set]
            if not selected_cites:
                # Keep top winning retrieved citations so grounded facts always carry exact citations
                selected_cites = chunk_cites[:2]

        selected_cites = _dedup_citations(selected_cites)

        # Run deterministic post-verifier (strips hallucinated doc_ids, enforces R3 not_found, guards verdict)
        ver = verify_grounded_response(
            answer=synth.answer,
            answer_type=proposed_type,
            citations=selected_cites,
            allowed_doc_ids=allowed_doc_ids,
            deterministic_verdict=state.get("tool_verdict"),
        )

        final_answer = ver.enforced_answer
        final_explanation = synth.explanation.strip() or state.get("precedence_decision", "")

        # Surface upcoming (not-yet-effective) changes per R4 & Annex A Step 1
        if upcoming and ver.enforced_answer_type in {"calculated", "retrieved_fact"}:
            up_notes = [
                f"{u['doc_id']} (effective {u['effective_from']}"
                + (", synthetic evaluation fixture" if u.get("synthetic") == "Y" else "")
                + ")"
                for u in upcoming
            ]
            upcoming_str = f"Upcoming change (not yet in effect on {ctx.as_of_date}): {'; '.join(up_notes)}."
            if upcoming_str not in final_explanation:
                final_explanation = f"{final_explanation} {upcoming_str}".strip()

        # Clearly label synthetic fixtures if any winning citation has synthetic=Y
        if any(
            w.get("synthetic") == "Y"
            for w in winning_chunks
            if w["doc_id"] in {c["doc_id"] for c in ver.enforced_citations}
        ):
            syn_note = "Note: One or more cited items are synthetic evaluation fixtures (synthetic=Y), not official DTU regulations."
            if "synthetic" not in final_explanation.lower():
                final_explanation = f"{final_explanation} {syn_note}".strip()

        if synth.partial_evidence_note.strip():
            final_explanation = f"{final_explanation} {synth.partial_evidence_note.strip()}".strip()

        return {
            "answer_type": ver.enforced_answer_type,
            "answer": final_answer,
            "explanation": final_explanation,
            "citations": ver.enforced_citations,
            "injection_signals": signals,
            "llm_calls": state.get("llm_calls", 0) + 1,
            "tokens": state.get("tokens", 0) + synth_res.total_tokens,
        }

    # ------------------------------------------------------------------
    # Node 6: audit_persist_node (R10 / Annex D Persistence)
    # ------------------------------------------------------------------
    def _audit_persist_node(self, state: AssistantGraphState) -> dict[str, Any]:
        ctx = state["ctx"]
        latency_ms = max(0, int((time.perf_counter() - state["start_time"]) * 1000))

        record = AuditRecord(
            trace_id=ctx.trace_id,
            student_id=ctx.student_id,
            as_of_date=ctx.as_of_date,
            question_category=state.get("question_category") or "policy_fact",
            sources_retrieved=state.get("sources_retrieved", []),
            precedence_decision=state.get("precedence_decision") or "Standard resolution",
            tools_invoked=state.get("tools_invoked_audit", []),
            applied_rules=state.get("applied_rules", []),
            conflicts_detected=state.get("conflicts_detected", []),
            answer_type=state.get("answer_type", "not_found"),  # type: ignore[arg-type]
            model=state.get("model") or self.llm_client.model_name,
            llm_calls=int(state.get("llm_calls", 0)),
            tokens=int(state.get("tokens", 0)),
            latency_ms=latency_ms,
        )
        self.audit_repo.save(record)
        return {"latency_ms": latency_ms}

    # ------------------------------------------------------------------
    # Public entrypoint
    # ------------------------------------------------------------------
    def ask(self, question: str, ctx: RequestContext) -> dict[str, Any]:
        """Run the full LangGraph workflow and return the Section 6.1 response dictionary."""
        initial_state: AssistantGraphState = {
            "question": question,
            "ctx": ctx,
            "start_time": time.perf_counter(),
        }
        final_state = self.graph.invoke(initial_state)

        # Format applied_rules strictly matching Section 6.1 keys
        formatted_rules = [
            {
                "rule_id": r["rule_id"],
                "value": r["value"],
                "source_doc_id": r["source_doc_id"],
            }
            for r in final_state.get("applied_rules", [])
        ]
        return {
            "trace_id": ctx.trace_id,
            "answer": final_state["answer"],
            "answer_type": final_state["answer_type"],
            "citations": final_state.get("citations", []),
            "tools_invoked": final_state.get("tools_invoked_api", []),
            "applied_rules": formatted_rules,
            "conflicts_detected": final_state.get("conflicts_detected", []),
            "explanation": final_state.get("explanation", ""),
            "as_of_date": ctx.as_of_date,
        }
