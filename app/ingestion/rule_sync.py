"""Deterministic, schema-validated rule extraction and synchronization for live POST /ingest.

Approved Decision #2 invariants:
- Strictly deterministic extraction + strict Pydantic/grounding validation (LLM never invents
  numeric thresholds or decides policy precedence).
- Eligible ONLY for authority levels 1-4; authority level 5 is ALWAYS rejected and logged in
  rule_audit_logs.
- Every extracted rule preserves exact source_doc_id, source_section, page citation, effective
  dates, scope, and provenance, and is verified to match verbatim text in the source chunk.
- Every insertion, update, or rejection writes an audit record to `rule_audit_logs`.
- Valid authorized rules take effect immediately without restarting the application.
"""

from __future__ import annotations

import hashlib
import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone

from app.ingestion.models import DocumentChunk, ExtractedRuleCandidate, SourceMetadata


@dataclass(frozen=True)
class RulePatternSpec:
    parameter: str
    operator: str
    description_template: str
    regex: re.Pattern[str]
    min_bound: float
    max_bound: float


# Deterministic policy-threshold extractors grounded in explicit clause phrasing
RULE_EXTRACTION_SPECS: tuple[RulePatternSpec, ...] = (
    RulePatternSpec(
        parameter="min_attendance_pct",
        operator=">=",
        description_template="Minimum attendance of {val}% required to appear in End-Term Examination",
        regex=re.compile(
            r"(?:minimum\s+attendance(?:\s+required(?:\s+to\s+appear[^.\n]{0,60})?|\s+of|\s+shall\s+be|\s+is|\s+requirement(?:\s+shall\s+be|\s+is)?)"
            r"|attendance\s+(?:requirement|threshold)\s+(?:shall\s+be|is|revised\s+to|raised\s+to|of))"
            r"[^.\n%]{0,40}?(\d{2}(?:\.\d+)?)\s*%",
            re.IGNORECASE,
        ),
        min_bound=40.0,
        max_bound=100.0,
    ),
    RulePatternSpec(
        parameter="min_attendance_pct",
        operator=">=",
        description_template="Minimum attendance of {val}% claimed sufficient for End-Term Examination",
        regex=re.compile(
            r"\b(\d{2}(?:\.\d+)?)\s*%\s+attendance\s+is\s+(?:enough|sufficient|required)",
            re.IGNORECASE,
        ),
        min_bound=40.0,
        max_bound=100.0,
    ),
    RulePatternSpec(
        parameter="min_pass_marks_pct",
        operator=">=",
        description_template="Minimum overall passing marks of {val}% required to pass a course",
        regex=re.compile(
            r"(?:minimum\s+(?:overall\s+)?pass(?:ing)?\s+mark(?:s)?(?:\s+is|\s+shall\s+be|\s+of)?|"
            r"at\s+least\s+)(\d{2}(?:\.\d+)?)\s*%\s*(?:overall\s+)?(?:marks?\s+to\s+pass|for\s+pass)?",
            re.IGNORECASE,
        ),
        min_bound=20.0,
        max_bound=80.0,
    ),
    RulePatternSpec(
        parameter="placement_min_cgpa",
        operator=">=",
        description_template="Minimum CGPA of {val} required for campus placement eligibility",
        regex=re.compile(
            r"(?:placement[^.\n]{0,60}?cgpa[^.\n0-9]{0,20}(?:>=|of|at\s+least|minimum)?\s*(\d(?:\.\d{1,2})?)|"
            r"minimum\s+cgpa\s+(?:of\s+)?(\d(?:\.\d{1,2})?)[^.\n]{0,50}?placement)",
            re.IGNORECASE,
        ),
        min_bound=4.0,
        max_bound=10.0,
    ),
    RulePatternSpec(
        parameter="placement_max_backlogs",
        operator="<=",
        description_template="Maximum {val} active backlog(s) permitted for campus placement eligibility",
        regex=re.compile(
            r"(?:placement[^.\n]{0,60}?(?:maximum|at\s+most|not\s+more\s+than)\s+(\d+)\s+(?:active\s+)?backlog)",
            re.IGNORECASE,
        ),
        min_bound=0.0,
        max_bound=10.0,
    ),
    RulePatternSpec(
        parameter="semester_away_min_cgpa",
        operator=">=",
        description_template="Minimum CGPA of {val} required for Semester Away Program eligibility",
        regex=re.compile(
            r"semester\s+away[^.\n]{0,120}?cgpa\s*(?:>=|≥|of|at\s+least)\s*(\d(?:\.\d{1,2})?)",
            re.IGNORECASE,
        ),
        min_bound=4.0,
        max_bound=10.0,
    ),
    RulePatternSpec(
        parameter="exam_hall_reporting_minutes_before",
        operator=">=",
        description_template="Students must report/occupy allotted seat at least {val} minutes before examination",
        regex=re.compile(
            r"(?:occupy\s+the\s+allotted\s+seat|report\s+to\s+the\s+examination\s+hall)\s+(?:at\s+least\s+)?(\d{1,2})\s+minutes\s+prior",
            re.IGNORECASE,
        ),
        min_bound=5.0,
        max_bound=90.0,
    ),
    RulePatternSpec(
        parameter="summer_semester_max_credits",
        operator="<=",
        description_template="Maximum of {val} credits allowed for Summer Semester registration",
        regex=re.compile(
            r"(?:summer\s+semester[^.\n]{0,80}?maximum\s+of\s+(\d{1,2})\s+credits|"
            r"maximum\s+of\s+(\d{1,2})\s+credits[^.\n]{0,60}?summer\s+semester)",
            re.IGNORECASE,
        ),
        min_bound=4.0,
        max_bound=32.0,
    ),
)


def extract_policy_claims_from_text(text: str) -> list[tuple[str, str]]:
    """Extract deterministic (parameter, numeric_value) claims from chunk text for conflict detection."""
    claims: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for spec in RULE_EXTRACTION_SPECS:
        for m in spec.regex.finditer(text or ""):
            raw_val = next((g for g in m.groups() if g is not None), None)
            if raw_val is None:
                continue
            # Filter false positives on generic "at least X%" not about passing
            if spec.parameter == "min_pass_marks_pct" and "pass" not in m.group(0).lower():
                continue
            try:
                fval = float(raw_val)
            except ValueError:
                continue
            if not (spec.min_bound <= fval <= spec.max_bound):
                continue
            norm_val = str(int(fval)) if fval.is_integer() and "." not in raw_val else raw_val
            key = (spec.parameter, f"{spec.operator}:{norm_val}")
            if key not in seen:
                seen.add(key)
                claims.append(key)
    return claims


def extract_rule_candidates(
    chunks: list[DocumentChunk],
    metadata: SourceMetadata,
) -> list[ExtractedRuleCandidate]:
    """Deterministically extract schema-validated rule candidates from parsed document chunks."""
    candidates: list[ExtractedRuleCandidate] = []
    seen_params: set[tuple[str, str, str]] = set()

    for chunk in chunks:
        for spec in RULE_EXTRACTION_SPECS:
            for m in spec.regex.finditer(chunk.text):
                raw_val = next((g for g in m.groups() if g is not None), None)
                if raw_val is None:
                    continue
                if spec.parameter == "min_pass_marks_pct" and "pass" not in m.group(0).lower():
                    continue
                try:
                    fval = float(raw_val)
                except ValueError:
                    continue
                if not (spec.min_bound <= fval <= spec.max_bound):
                    continue

                norm_val = str(int(fval)) if fval.is_integer() and "." not in raw_val else raw_val
                dedup_key = (spec.parameter, spec.operator, norm_val)
                if dedup_key in seen_params:
                    continue
                seen_params.add(dedup_key)

                section_cite = f"{chunk.section}, PDF p.{chunk.page}"
                suffix_hash = hashlib.sha256(
                    f"{metadata.doc_id}|{spec.parameter}|{norm_val}".encode("utf-8")
                ).hexdigest()[:6].upper()
                rule_id = f"SYNC-{metadata.doc_id[:16]}-{spec.parameter[:10].upper()}-{suffix_hash}"

                start = max(0, m.start() - 40)
                end = min(len(chunk.text), m.end() + 40)
                snippet = re.sub(r"\s+", " ", chunk.text[start:end]).strip()

                candidates.append(
                    ExtractedRuleCandidate(
                        rule_id=rule_id,
                        description=spec.description_template.format(val=norm_val),
                        parameter=spec.parameter,
                        operator=spec.operator,  # type: ignore[arg-type]
                        value=norm_val,
                        scope_programmes=metadata.scope_programmes,
                        scope_batches=metadata.scope_batches,
                        effective_from=metadata.effective_from,
                        effective_to=metadata.effective_to,
                        source_doc_id=metadata.doc_id,
                        source_section=section_cite,
                        page=chunk.page,
                        evidence_snippet=snippet,
                        extraction_method="deterministic_regex",
                    )
                )
    return candidates


def validate_rule_candidate(
    candidate: ExtractedRuleCandidate,
    *,
    source_text: str,
    metadata: SourceMetadata,
) -> tuple[bool, str]:
    """Validate that a candidate rule is authorized (L1-4) and verbatim-grounded in source_text."""
    if metadata.authority_level == 5:
        return False, "Authority level 5 (untrusted) documents cannot write to rule_registry"
    if candidate.source_doc_id != metadata.doc_id:
        return False, "source_doc_id mismatch"
    if not candidate.source_section.strip():
        return False, "Missing source_section citation"
    # Grounding check: extracted numeric threshold MUST appear verbatim in source_text
    if candidate.value not in source_text:
        return False, f"Extracted value '{candidate.value}' not found verbatim in source text"
    return True, "VALID"


def sync_rules_to_registry(
    conn: sqlite3.Connection,
    *,
    chunks: list[DocumentChunk],
    metadata: SourceMetadata,
    explicit_candidates: list[ExtractedRuleCandidate] | None = None,
) -> tuple[int, int]:
    """Validate and upsert extracted rules into rule_registry with complete rule_audit_logs trail.

    Returns (rules_synced, rules_rejected).
    """
    now = datetime.now(timezone.utc).isoformat()
    candidates = (
        explicit_candidates
        if explicit_candidates is not None
        else extract_rule_candidates(chunks, metadata)
    )
    if not candidates:
        return 0, 0

    full_text_by_page: dict[int, str] = {}
    for ch in chunks:
        full_text_by_page[ch.page] = full_text_by_page.get(ch.page, "") + "\n" + ch.text

    synced = 0
    rejected = 0

    for cand in candidates:
        page_text = full_text_by_page.get(cand.page, "")
        is_valid, reason = validate_rule_candidate(cand, source_text=page_text, metadata=metadata)
        if not is_valid:
            conn.execute(
                """
                INSERT INTO rule_audit_logs (
                    timestamp, action, rule_id, source_doc_id, source_section,
                    authority_level, parameter, operator, value,
                    extraction_method, validation_status, notes
                ) VALUES (?, 'REJECT', ?, ?, ?, ?, ?, ?, ?, ?, 'REJECTED', ?)
                """,
                (
                    now,
                    cand.rule_id,
                    metadata.doc_id,
                    cand.source_section,
                    int(metadata.authority_level),
                    cand.parameter,
                    cand.operator,
                    cand.value,
                    cand.extraction_method,
                    reason,
                ),
            )
            rejected += 1
            continue

        existing = conn.execute(
            "SELECT rule_id FROM rule_registry WHERE rule_id = ?", (cand.rule_id,)
        ).fetchone()
        action = "UPDATE" if existing is not None else "INSERT"

        conn.execute(
            """
            INSERT INTO rule_registry (
                rule_id, description, parameter, operator, value,
                scope_programmes, scope_batches, effective_from,
                effective_to, source_doc_id, source_section
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(rule_id) DO UPDATE SET
                description = excluded.description,
                parameter = excluded.parameter,
                operator = excluded.operator,
                value = excluded.value,
                scope_programmes = excluded.scope_programmes,
                scope_batches = excluded.scope_batches,
                effective_from = excluded.effective_from,
                effective_to = excluded.effective_to,
                source_doc_id = excluded.source_doc_id,
                source_section = excluded.source_section
            """,
            (
                cand.rule_id,
                cand.description,
                cand.parameter,
                cand.operator,
                cand.value,
                cand.scope_programmes,
                cand.scope_batches,
                cand.effective_from,
                cand.effective_to,
                cand.source_doc_id,
                cand.source_section,
            ),
        )
        conn.execute(
            """
            INSERT INTO rule_audit_logs (
                timestamp, action, rule_id, source_doc_id, source_section,
                authority_level, parameter, operator, value,
                extraction_method, validation_status, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'VALID', ?)
            """,
            (
                now,
                action,
                cand.rule_id,
                cand.source_doc_id,
                cand.source_section,
                int(metadata.authority_level),
                cand.parameter,
                cand.operator,
                cand.value,
                cand.extraction_method,
                f"Evidence: {cand.evidence_snippet[:240]}",
            ),
        )
        synced += 1

    return synced, rejected
