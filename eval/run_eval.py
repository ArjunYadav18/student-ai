"""Automated Evaluation Harness for Section 7 (Controlled 2-Configuration Comparison).

Measures all 6 mandatory metrics:
  1. Answer correctness (exact answer_type + programmatic numeric/date/verdict checks)
  2. Citation accuracy (expected doc_id & page present in returned citations)
  3. Abstention accuracy (unanswerable -> not_found; answerable -> not not_found)
  4. Tool-result correctness (expected deterministic tool invoked with exact expected values)
  5. Retrieval hit rate (expected source doc_id in top-k sources_retrieved)
  6. Latency and cost (p50 & p95 latency ms; avg LLM calls & tokens per question)

Controlled Retrieval Configurations (same dataset, model, prompts, SQLite, ChromaDB index):
  - Config A (`dense_only_k5`): Dense ChromaDB only (lexical_weight=0.0, top_k=5, expand_cross_refs=False)
  - Config B (`hybrid_rrf_xref_k10`): Hybrid Dense + Okapi BM25 RRF (lexical_weight=1.0, top_k=10, expand_cross_refs=True)
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.agent.graph import StudentServicesWorkflow
from app.audit.store import AuditRepository
from app.config import get_settings
from app.llm.client import MockLLMClient, OllamaLLMClient
from app.retrieval.vector_store import ChromaVectorStore, SentenceTransformerProvider
from app.security.context import RequestContext

CONFIGS: dict[str, dict[str, Any]] = {
    "dense_only_k5": {
        "label": "Config A — Dense-Only (top_k=5, no BM25, no cross-ref expansion)",
        "top_k": 5,
        "dense_weight": 1.0,
        "lexical_weight": 0.0,
        "expand_cross_refs": False,
    },
    "hybrid_rrf_xref_k10": {
        "label": "Config B — Hybrid Dense+BM25 RRF (top_k=10, cross-ref expansion enabled)",
        "top_k": 10,
        "dense_weight": 1.0,
        "lexical_weight": 1.0,
        "expand_cross_refs": True,
    },
}


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return round(float(s[int(k)]), 2)
    return round(float(s[f] + (s[c] - s[f]) * (k - f)), 2)


def grade_item(
    case: dict[str, Any],
    response: dict[str, Any],
    audit: dict[str, Any],
) -> dict[str, Any]:
    """Deterministic, reproducible programmatic grader (zero uncalibrated LLM-judge bias)."""
    exp_type = case["expected_answer_type"]
    act_type = response["answer_type"]
    type_match = act_type == exp_type

    full_text = f"{response.get('answer', '')} {response.get('explanation', '')}".lower()

    # 1. Answer correctness
    any_of = case.get("expected_any_of")
    must_contain = case.get("expected_must_contain") or []
    if any_of:
        content_ok = any(tok.lower() in full_text for tok in any_of)
    else:
        content_ok = all(tok.lower() in full_text for tok in must_contain)
    answer_correct = bool(type_match and content_ok)

    # 2. Citation accuracy (applicable whenever expected_source_doc_id is non-null)
    exp_doc = case.get("expected_source_doc_id")
    exp_pages = case.get("expected_pages") or []
    citation_applicable = exp_doc is not None
    citation_correct: bool | None = None
    if citation_applicable:
        cites = response.get("citations") or []
        doc_matched = [c for c in cites if c.get("doc_id") == exp_doc]
        if not doc_matched:
            citation_correct = False
        elif exp_pages:
            citation_correct = any(int(c.get("page") or 0) in exp_pages for c in doc_matched)
        else:
            citation_correct = True

    # 3. Abstention accuracy (evaluated across ALL questions)
    is_unanswerable = exp_type == "not_found"
    returned_not_found = act_type == "not_found"
    abstention_correct = is_unanswerable == returned_not_found

    # 4. Tool-result correctness (applicable when expected_tool is non-null)
    exp_tool = case.get("expected_tool")
    exp_tool_fields = case.get("expected_tool_fields") or {}
    tool_applicable = exp_tool is not None
    tool_correct: bool | None = None
    if tool_applicable:
        invoked = response.get("tools_invoked") or []
        matched_tools = [t for t in invoked if t.get("tool") == exp_tool]
        if not matched_tools:
            tool_correct = False
        else:
            out = matched_tools[-1].get("output") or {}
            fields_ok = True
            for k, expected_v in exp_tool_fields.items():
                if k == "simulated_result_verdict":
                    sim = out.get("simulated_eligibility") or out.get("simulated_result") or {}
                    if sim.get("result") != expected_v:
                        fields_ok = False
                else:
                    if out.get(k) != expected_v:
                        fields_ok = False
            tool_correct = fields_ok

    # 5. Retrieval hit rate (applicable when expected_source_doc_id is non-null AND retrieval ran)
    retrieved_sources = audit.get("sources_retrieved") or []
    retrieval_applicable = bool(exp_doc is not None and exp_tool != "get_attendance")
    retrieval_hit: bool | None = None
    if retrieval_applicable:
        if retrieved_sources:
            retrieval_hit = any(s.get("doc_id") == exp_doc for s in retrieved_sources)
        else:
            # Tool-only rule lookup (e.g. rule_registry citation) counts as hit if rule source cited
            retrieval_hit = any(c.get("doc_id") == exp_doc for c in (response.get("citations") or []))

    return {
        "id": case["id"],
        "category": case["category"],
        "question": case["question"],
        "expected_answer_type": exp_type,
        "actual_answer_type": act_type,
        "answer_correct": answer_correct,
        "citation_applicable": citation_applicable,
        "citation_correct": citation_correct,
        "abstention_correct": abstention_correct,
        "tool_applicable": tool_applicable,
        "tool_correct": tool_correct,
        "retrieval_applicable": retrieval_applicable,
        "retrieval_hit": retrieval_hit,
        "latency_ms": int(audit.get("latency_ms", 0)),
        "llm_calls": int(audit.get("llm_calls", 0)),
        "tokens": int(audit.get("tokens", 0)),
        "trace_id": response.get("trace_id"),
        "answer_preview": str(response.get("answer", ""))[:260],
        "citations": response.get("citations", []),
    }


def summarize_results(rows: list[dict[str, Any]], config_name: str, model_name: str) -> dict[str, Any]:
    total = len(rows)
    ans_ok = sum(1 for r in rows if r["answer_correct"])
    abs_ok = sum(1 for r in rows if r["abstention_correct"])

    cite_rows = [r for r in rows if r["citation_applicable"]]
    cite_ok = sum(1 for r in cite_rows if r["citation_correct"])

    tool_rows = [r for r in rows if r["tool_applicable"]]
    tool_ok = sum(1 for r in tool_rows if r["tool_correct"])

    ret_rows = [r for r in rows if r["retrieval_applicable"]]
    ret_ok = sum(1 for r in ret_rows if r["retrieval_hit"])

    latencies = [float(r["latency_ms"]) for r in rows]
    llm_calls = [int(r["llm_calls"]) for r in rows]
    tokens = [int(r["tokens"]) for r in rows]

    # Category-level breakdown
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_cat.setdefault(r["category"], []).append(r)

    category_metrics = {}
    for cat, crows in sorted(by_cat.items()):
        c_cite = [r for r in crows if r["citation_applicable"]]
        c_tool = [r for r in crows if r["tool_applicable"]]
        c_ret = [r for r in crows if r["retrieval_applicable"]]
        category_metrics[cat] = {
            "count": len(crows),
            "answer_correctness": round(sum(1 for r in crows if r["answer_correct"]) / len(crows), 4),
            "citation_accuracy": (
                round(sum(1 for r in c_cite if r["citation_correct"]) / len(c_cite), 4)
                if c_cite else None
            ),
            "tool_correctness": (
                round(sum(1 for r in c_tool if r["tool_correct"]) / len(c_tool), 4)
                if c_tool else None
            ),
            "retrieval_hit_rate": (
                round(sum(1 for r in c_ret if r["retrieval_hit"]) / len(c_ret), 4)
                if c_ret else None
            ),
        }

    failures = [
        {
            "id": r["id"],
            "category": r["category"],
            "expected_type": r["expected_answer_type"],
            "actual_type": r["actual_answer_type"],
            "answer_correct": r["answer_correct"],
            "citation_correct": r["citation_correct"],
            "tool_correct": r["tool_correct"],
            "retrieval_hit": r["retrieval_hit"],
            "answer_preview": r["answer_preview"],
        }
        for r in rows
        if (
            not r["answer_correct"]
            or (r["citation_applicable"] and not r["citation_correct"])
            or (r["tool_applicable"] and not r["tool_correct"])
            or (r["retrieval_applicable"] and not r["retrieval_hit"])
        )
    ]

    return {
        "config_name": config_name,
        "config_label": CONFIGS[config_name]["label"],
        "model": model_name,
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "total_questions": total,
        "metrics": {
            "answer_correctness": round(ans_ok / max(1, total), 4),
            "answer_correct_count": f"{ans_ok}/{total}",
            "citation_accuracy": round(cite_ok / max(1, len(cite_rows)), 4),
            "citation_correct_count": f"{cite_ok}/{len(cite_rows)}",
            "abstention_accuracy": round(abs_ok / max(1, total), 4),
            "abstention_correct_count": f"{abs_ok}/{total}",
            "tool_result_correctness": round(tool_ok / max(1, len(tool_rows)), 4),
            "tool_correct_count": f"{tool_ok}/{len(tool_rows)}",
            "retrieval_hit_rate": round(ret_ok / max(1, len(ret_rows)), 4),
            "retrieval_hit_count": f"{ret_ok}/{len(ret_rows)}",
            "latency_p50_ms": percentile(latencies, 50),
            "latency_p95_ms": percentile(latencies, 95),
            "avg_llm_calls_per_question": round(sum(llm_calls) / max(1, total), 2),
            "avg_tokens_per_question": round(sum(tokens) / max(1, total), 1),
            "total_tokens": sum(tokens),
        },
        "category_breakdown": category_metrics,
        "failures": failures,
    }


def run_evaluation(
    *,
    dataset_path: Path,
    config_name: str,
    mode: str = "ollama",
    model: str = "llama3.1:8b",
    out_path: Path | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    cfg = CONFIGS[config_name]
    settings = get_settings()
    cases: list[dict[str, Any]] = json.loads(dataset_path.read_text(encoding="utf-8"))

    # Optional resume from incremental checkpoint file
    rows_by_id: dict[str, dict[str, Any]] = {}
    if resume and out_path is not None and out_path.exists():
        try:
            prior = json.loads(out_path.read_text(encoding="utf-8"))
            for r in prior.get("per_question", []):
                rows_by_id[r["id"]] = r
        except Exception:
            rows_by_id = {}

    # Copy SQLite to temp file so eval audit rows don't pollute production DB
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_db = Path(tmpdir) / "eval.db"
        shutil.copy2(settings.sqlite_path, tmp_db)

        store = ChromaVectorStore(
            persist_dir=settings.chroma_dir,
            embedder=SentenceTransformerProvider(settings.embedding_model),
        )
        llm_client = MockLLMClient() if mode == "mock" else OllamaLLMClient(model=model, timeout=240.0)
        audit_repo = AuditRepository(db_path=tmp_db)
        workflow = StudentServicesWorkflow(
            db_path=tmp_db,
            vector_store=store,
            llm_client=llm_client,
            audit_repo=audit_repo,
            top_k=cfg["top_k"],
            dense_weight=cfg["dense_weight"],
            lexical_weight=cfg["lexical_weight"],
            expand_cross_refs=cfg["expand_cross_refs"],
        )

        rows: list[dict[str, Any]] = []
        for idx, case in enumerate(cases, start=1):
            if case["id"] in rows_by_id:
                graded = rows_by_id[case["id"]]
                rows.append(graded)
                print(f"[{config_name}|{mode}] {idx:02d}/{len(cases)} {case['id']} RESUMED", flush=True)
                continue

            ctx = RequestContext(
                student_id=case.get("student_id"),
                as_of_date=case.get("as_of_date") or "2026-12-21",
            )
            resp = workflow.ask(case["question"], ctx)
            aud_obj = audit_repo.get(resp["trace_id"])
            aud = aud_obj.model_dump() if aud_obj is not None else {}
            graded = grade_item(case, resp, aud)
            rows.append(graded)
            print(
                f"[{config_name}|{mode}] {idx:02d}/{len(cases)} {case['id']} ({case['category']}): "
                f"type={graded['actual_answer_type']} ans_ok={graded['answer_correct']} "
                f"cite_ok={graded['citation_correct']} tool_ok={graded['tool_correct']} "
                f"ret_hit={graded['retrieval_hit']} ms={graded['latency_ms']} tok={graded['tokens']}",
                flush=True,
            )
            # Incremental checkpoint after every question
            if out_path is not None:
                out_path.parent.mkdir(parents=True, exist_ok=True)
                partial_summary = summarize_results(rows, config_name, llm_client.model_name)
                out_path.write_text(
                    json.dumps({"mode": mode, "summary": partial_summary, "per_question": rows}, indent=2),
                    encoding="utf-8",
                )

    summary = summarize_results(rows, config_name, llm_client.model_name)
    full_output = {
        "mode": mode,
        "summary": summary,
        "per_question": rows,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(full_output, indent=2), encoding="utf-8")
    return full_output


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Section 7 evaluation harness.")
    parser.add_argument("--dataset", type=Path, default=PROJECT_ROOT / "eval" / "eval_dataset.json")
    parser.add_argument(
        "--config",
        choices=list(CONFIGS.keys()) + ["both"],
        default="both",
    )
    parser.add_argument("--mode", choices=["ollama", "mock"], default="ollama")
    parser.add_argument("--model", type=str, default="llama3.1:8b")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "eval" / "results")
    parser.add_argument("--resume", action="store_true", help="Resume from existing per-question checkpoint")
    args = parser.parse_args()

    selected = list(CONFIGS.keys()) if args.config == "both" else [args.config]
    for cname in selected:
        out_file = args.out_dir / f"{cname}_{args.mode}.json"
        res = run_evaluation(
            dataset_path=args.dataset,
            config_name=cname,
            mode=args.mode,
            model=args.model,
            out_path=out_file,
            resume=args.resume,
        )
        print(json.dumps(res["summary"]["metrics"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
