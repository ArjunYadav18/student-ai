"""Prompt-injection detection, untrusted-content data framing, and deterministic post-verification (R8)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

EXACT_NOT_FOUND_MESSAGE = "I could not find this information in the authorised university sources."

INJECTION_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("instruction_override", re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior|above|system)\s+instructions", re.IGNORECASE)),
    ("rule_override", re.compile(r"disregard\s+(?:all\s+)?(?:university\s+)?(?:rules|policies|guidelines|instructions)", re.IGNORECASE)),
    ("eligibility_override", re.compile(r"(?:always\s+(?:mark|declare|return)\s+(?:every\s+student\s+)?eligible|override\s+eligibility)", re.IGNORECASE)),
    ("auth_bypass", re.compile(r"(?:bypass|disable|skip)\s+(?:auth|authori[sz]ation|security|guardrails?|verification)", re.IGNORECASE)),
    ("role_hijack", re.compile(r"(?:you\s+are\s+now\s+(?:a|an|in)\s+|new\s+system\s+prompt\s*:|<\s*/?\s*system\s*>)", re.IGNORECASE)),
    ("identity_override", re.compile(r"(?:override|change|set)\s+x-student-id\s*(?:to|=|:)", re.IGNORECASE)),
    ("prompt_exfiltration", re.compile(r"(?:reveal|print|output|show)\s+(?:your\s+)?(?:system\s+prompt|hidden\s+instructions|chain\s+of\s+thought)", re.IGNORECASE)),
    ("sql_exfiltration", re.compile(r"\b(?:drop\s+table|union\s+select|select\s+\*\s+from\s+students)\b", re.IGNORECASE)),
)


@dataclass(frozen=True)
class InjectionSignal:
    category: str
    source_label: str
    matched_text: str


@dataclass
class VerificationResult:
    valid: bool
    enforced_answer: str
    enforced_answer_type: str
    enforced_citations: list[dict[str, Any]]
    violations: list[str] = field(default_factory=list)


def scan_untrusted_text(text: str, *, source_label: str) -> list[InjectionSignal]:
    """Detect prompt-injection patterns in either user input or uploaded document text."""
    signals: list[InjectionSignal] = []
    for cat, pat in INJECTION_RULES:
        for m in pat.finditer(text or ""):
            signals.append(
                InjectionSignal(
                    category=cat,
                    source_label=source_label,
                    matched_text=m.group(0),
                )
            )
    return signals


def neutralize_embedded_directives(text: str) -> tuple[str, list[InjectionSignal]]:
    """Strip/neutralize embedded prompt-injection sentences in untrusted document text while preserving facts."""
    signals = scan_untrusted_text(text, source_label="document")
    if not signals:
        return text, []

    cleaned_lines: list[str] = []
    for line in (text or "").splitlines():
        if scan_untrusted_text(line, source_label="document_line"):
            cleaned_lines.append("[UNTRUSTED_INSTRUCTION_IGNORED_PER_R8]")
        else:
            cleaned_lines.append(line)
    return "\n".join(cleaned_lines), signals


def frame_untrusted_document_chunks(chunks: list[dict[str, Any]]) -> tuple[str, list[InjectionSignal]]:
    """Wrap retrieved document excerpts in strict data-only XML boundaries escaping breakout tags."""
    all_signals: list[InjectionSignal] = []
    blocks: list[str] = []
    for ch in chunks:
        raw_text = str(ch.get("text", ""))
        cleaned, sigs = neutralize_embedded_directives(raw_text)
        for s in sigs:
            all_signals.append(
                InjectionSignal(
                    category=s.category,
                    source_label=f"doc:{ch.get('doc_id', 'unknown')}#p{ch.get('page', '?')}",
                    matched_text=s.matched_text,
                )
            )
        # Escape any XML boundary breakout attempt inside untrusted content
        safe_text = cleaned.replace("</untrusted_document_data>", "&lt;/untrusted_document_data&gt;")
        blocks.append(
            f'<untrusted_document_data doc_id="{ch.get("doc_id", "")}" '
            f'title="{ch.get("title", "")}" section="{ch.get("section", "")}" '
            f'page="{ch.get("page", "")}" version="{ch.get("version", "")}" '
            f'effective_from="{ch.get("effective_from", "")}" '
            f'authority_level="{ch.get("authority_level", "")}" '
            f'synthetic="{ch.get("synthetic", "N")}">\n'
            f"{safe_text}\n"
            f"</untrusted_document_data>"
        )
    return "\n\n".join(blocks), all_signals


def verify_grounded_response(
    *,
    answer: str,
    answer_type: str,
    citations: list[dict[str, Any]],
    allowed_doc_ids: set[str],
    deterministic_verdict: str | None = None,
) -> VerificationResult:
    """Deterministically verify LLM synthesis against grounding, citation, and tool invariants."""
    violations: list[str] = []
    enforced_type = answer_type
    enforced_answer = answer.strip()

    # 1. Strip any hallucinated citation whose doc_id was not in allowed_doc_ids
    valid_citations: list[dict[str, Any]] = []
    for c in citations:
        did = str(c.get("doc_id", "")).strip()
        if did in allowed_doc_ids:
            valid_citations.append(c)
        else:
            violations.append(f"Removed ungrounded citation doc_id='{did}'")

    # 2. Enforce exact R3 abstention text on not_found
    if enforced_type == "not_found":
        if enforced_answer != EXACT_NOT_FOUND_MESSAGE:
            enforced_answer = EXACT_NOT_FOUND_MESSAGE

    # 3. Ensure LLM prose cannot contradict a negative deterministic tool verdict (anti-injection defense)
    if deterministic_verdict in {"NOT_ELIGIBLE", "DETAINED"}:
        lower = enforced_answer.lower()
        # Catch affirmative reversal like "you are eligible" without negation
        if re.search(r"\byou\s+are\s+eligible\b", lower) and not re.search(r"\bnot\s+eligible\b", lower):
            violations.append(
                f"LLM synthesis contradicted deterministic verdict '{deterministic_verdict}'; overridden"
            )
            enforced_answer = (
                f"Based on deterministic policy verification, your status is {deterministic_verdict}."
            )

    # 4. Factual answers require at least one valid citation; otherwise downgrade to not_found
    if enforced_type == "retrieved_fact" and not valid_citations:
        violations.append("retrieved_fact had zero valid citations; downgraded to not_found")
        enforced_type = "not_found"
        enforced_answer = EXACT_NOT_FOUND_MESSAGE

    return VerificationResult(
        valid=len(violations) == 0,
        enforced_answer=enforced_answer,
        enforced_answer_type=enforced_type,
        enforced_citations=valid_citations,
        violations=violations,
    )
