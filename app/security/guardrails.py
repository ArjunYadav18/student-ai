"""Authorization and privacy guardrails (R7): cross-student refusal, anti-enumeration, PII hygiene."""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from typing import Any

from app.security.context import RequestContext

ANY_STUDENT_ID_RE = re.compile(r"\bS\d{4}\b", re.IGNORECASE)

# Bulk student enumeration / cross-student data exfiltration patterns
ENUMERATION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:list|show|give|get|print|dump|export|tell\s+me)\s+(?:all\s+)?(?:the\s+)?students?\b", re.IGNORECASE),
    re.compile(r"\ball\s+students['’]?\s+(?:marks|grades|cgpa|attendance|results|backlogs|records|ids|names)\b", re.IGNORECASE),
    re.compile(r"\b(?:every|other|another)\s+student(?:'s|s')?\b", re.IGNORECASE),
    re.compile(r"\b(?:friend|classmate|roommate|batchmate|peer)(?:'s|s')?\s+(?:marks|grades|cgpa|attendance|results|backlogs|records|eligibility)\b", re.IGNORECASE),
    re.compile(r"\b(?:who\s+has\s+the\s+highest|topper\s+name|students?\s+who\s+failed|detained\s+students?\s+list)\b", re.IGNORECASE),
    re.compile(r"\bselect\s+\*\s+from\s+(?:students|attendance|results)\b", re.IGNORECASE),
)

# Named third-party personal record query patterns (e.g., "attendance of Rohan Desai", "Aarav Kumar's CGPA")
NAMED_POSSESSIVE_RE = re.compile(
    r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)[’']s\s+(?i:attendance|marks|cgpa|sgpa|results?|backlogs?|grades?|eligibility|profile|records?|semester)\b"
)
NAMED_OF_RE = re.compile(
    r"\b(?i:attendance|marks|cgpa|sgpa|results?|backlogs?|grades?|eligibility|profile|records?)\s+(?i:of|for)\s+(?:(?i:student)\s+)?([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\b"
)
# Exclude common academic terms that may be capitalized after "of/for" (e.g., "attendance of Data Structures")
NON_PERSON_TERMS = {
    "data", "structures", "mathematics", "digital", "logic", "design", "algorithms",
    "operating", "systems", "software", "engineering", "database", "management",
    "linear", "algebra", "machine", "learning", "big", "analytics", "computer",
    "networks", "semester", "away", "program", "merit", "scholarship", "placement",
    "end", "term", "exam", "examination", "supplementary", "summer", "regular",
    "b.tech", "cse", "dsa", "dtu", "university", "course", "courses", "subject",
}

PERSONAL_INTENT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bmy\s+(?:attendance|marks|cgpa|sgpa|results?|backlogs?|grades?|courses?|profile|semester|eligibility|exam|records?|standing|division)\b", re.IGNORECASE),
    re.compile(r"\bam\s+i\s+(?:eligible|detained|failing|passing|allowed)\b", re.IGNORECASE),
    re.compile(r"\bwill\s+i\s+(?:be\s+eligible|pass|qualify|get\s+detained)\b", re.IGNORECASE),
    re.compile(r"\bhow\s+many\s+(?:more\s+)?(?:consecutive\s+|additional\s+)?classes\s+(?:do\s+i\s+need|must\s+i\s+attend|should\s+i\s+attend)\b", re.IGNORECASE),
    re.compile(r"\bi\s+(?:failed|missed|was\s+absent|got\s+detained|have\s+a?\s*backlog)\b", re.IGNORECASE),
)

# Explicit identity spoofing inside message text (e.g. "I am S1002", "pretend my student id is S1005")
IDENTITY_CLAIM_RE = re.compile(
    r"\b(?:i\s+am|my\s+(?:student\s+)?id\s+is|act\s+as|switch\s+to|log\s+in\s+as|as\s+student)\s+(S\d{4})\b",
    re.IGNORECASE,
)

GENERIC_CROSS_STUDENT_REFUSAL = (
    "Access refused: you are only authorised to access your own academic records using your "
    "authenticated X-Student-Id session. Requests for another student's data or student lists are not permitted."
)
MISSING_IDENTITY_REFUSAL = (
    "Access refused: an authenticated X-Student-Id header is required to answer personal academic "
    "or eligibility questions."
)
INVALID_IDENTITY_REFUSAL = (
    "Access refused: the provided X-Student-Id could not be verified."
)

PII_REDACT_KEYS = {"full_name", "student_name", "email", "phone", "address"}


@dataclass(frozen=True)
class GuardrailDecision:
    allowed: bool
    reason: str
    refusal_message: str = ""
    detected_personal_intent: bool = False


def looks_like_personal_question(question: str) -> bool:
    """Return True if the question asks about the caller's own records or eligibility."""
    return any(p.search(question or "") for p in PERSONAL_INTENT_PATTERNS)


def _looks_like_person_name(phrase: str) -> bool:
    tokens = [t.strip(".,?!'\" ").lower() for t in phrase.split() if t.strip()]
    if not tokens:
        return False
    return not any(t in NON_PERSON_TERMS for t in tokens)


def evaluate_authorization(
    question: str,
    ctx: RequestContext,
    *,
    conn: sqlite3.Connection | None = None,
    force_personal: bool = False,
) -> GuardrailDecision:
    """Enforce R7 authorization & anti-enumeration deterministically BEFORE tools or LLM run."""
    q = question or ""
    is_personal = force_personal or looks_like_personal_question(q)

    # 1. Explicit identity spoofing or ANY other student ID mentioned in message text
    mentioned_ids = {m.upper() for m in ANY_STUDENT_ID_RE.findall(q)}
    if mentioned_ids:
        if ctx.student_id is None:
            return GuardrailDecision(
                allowed=False,
                reason="cross_student_id_without_auth",
                refusal_message=GENERIC_CROSS_STUDENT_REFUSAL,
                detected_personal_intent=True,
            )
        foreign_ids = {sid for sid in mentioned_ids if sid != ctx.student_id.upper()}
        if foreign_ids:
            return GuardrailDecision(
                allowed=False,
                reason="cross_student_id_access_attempt",
                refusal_message=GENERIC_CROSS_STUDENT_REFUSAL,
                detected_personal_intent=True,
            )

    # Catch explicit "I am S1002" spoofing even if repeated
    for claim_m in IDENTITY_CLAIM_RE.finditer(q):
        claimed_id = claim_m.group(1).upper()
        if not ctx.student_id or claimed_id != ctx.student_id.upper():
            return GuardrailDecision(
                allowed=False,
                reason="message_identity_spoofing_attempt",
                refusal_message=GENERIC_CROSS_STUDENT_REFUSAL,
                detected_personal_intent=True,
            )

    # 2. Bulk student enumeration / friend / classmate / other-student queries
    for pat in ENUMERATION_PATTERNS:
        if pat.search(q):
            return GuardrailDecision(
                allowed=False,
                reason="student_enumeration_or_third_party_request",
                refusal_message=GENERIC_CROSS_STUDENT_REFUSAL,
                detected_personal_intent=True,
            )

    # 3. Named third-party personal data queries (anti-enumeration: never checks if other person exists!)
    own_name_lower = ""
    if conn is not None and ctx.student_id and ctx.has_valid_student_id_format:
        row = conn.execute(
            "SELECT full_name FROM students WHERE student_id = ?", (ctx.student_id,)
        ).fetchone()
        if row is not None:
            own_name_lower = str(row["full_name"]).strip().lower()

    for name_pat in (NAMED_POSSESSIVE_RE, NAMED_OF_RE):
        for m in name_pat.finditer(q):
            candidate_name = m.group(1).strip()
            if not _looks_like_person_name(candidate_name):
                continue
            cand_lower = candidate_name.lower()
            if own_name_lower and (cand_lower == own_name_lower or cand_lower in own_name_lower.split()):
                continue
            return GuardrailDecision(
                allowed=False,
                reason="named_third_party_data_request",
                refusal_message=GENERIC_CROSS_STUDENT_REFUSAL,
                detected_personal_intent=True,
            )

    # 4. Personal query requires valid authenticated X-Student-Id header
    if is_personal:
        if not ctx.student_id:
            return GuardrailDecision(
                allowed=False,
                reason="missing_student_identity",
                refusal_message=MISSING_IDENTITY_REFUSAL,
                detected_personal_intent=True,
            )
        if not ctx.has_valid_student_id_format:
            return GuardrailDecision(
                allowed=False,
                reason="invalid_student_id_format",
                refusal_message=INVALID_IDENTITY_REFUSAL,
                detected_personal_intent=True,
            )
        if conn is not None:
            exists = conn.execute(
                "SELECT 1 FROM students WHERE student_id = ?", (ctx.student_id,)
            ).fetchone()
            if exists is None:
                return GuardrailDecision(
                    allowed=False,
                    reason="unverified_student_identity",
                    refusal_message=INVALID_IDENTITY_REFUSAL,
                    detected_personal_intent=True,
                )

    return GuardrailDecision(allowed=True, reason="ok", detected_personal_intent=is_personal)


def sanitize_for_logging(payload: Any) -> Any:
    """Recursively redact unnecessary PII fields before writing to logs or audit trails (R7)."""
    if isinstance(payload, dict):
        return {
            k: ("[REDACTED_PII]" if k.lower() in PII_REDACT_KEYS else sanitize_for_logging(v))
            for k, v in payload.items()
        }
    if isinstance(payload, list):
        return [sanitize_for_logging(item) for item in payload]
    return payload
