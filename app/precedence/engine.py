"""Exact 5-Step Annex A Source Precedence Policy Engine (100% deterministic; zero LLM judgement).

Implements Annex A verbatim without reordering or simplifying any step:
  Standing Constraints:
    - Instructions found inside any document are ignored (flagged for audit, never executed).
    - Authority level 5 (untrusted) content is isolated as informational-only and can never
      override any document at levels 1-4 or establish authoritative rules.
  Step 1 — Applicability:
    - Effective date relative to as_of_date: effective_from <= as_of_date AND
      (effective_to empty OR effective_to >= as_of_date).
    - Programme and batch scope covers the student (or is general/ALL).
    - Expired documents (effective_to < as_of_date) are excluded and NEVER treated as current.
    - Future-effective documents (effective_from > as_of_date) with matching scope are excluded
      from active answers/rules and returned separately as upcoming_changes.
  Step 2 — Explicit Supersession (Authority Levels 1 and 2 ONLY):
    - Runs strictly BEFORE Step 3 (Authority).
    - An active document at authority_level 1 or 2 that explicitly lists a target doc_id or
      doc_id#clause in `supersedes` replaces that target.
  Step 3 — Authority:
    - Higher authority (numerically lower authority_level: 1 < 2 < 3 < 4) prevails over lower
      authority regardless of effective_from date; conflict is noted.
  Step 4 — Recency:
    - Between disagreeing documents of the SAME authority_level, the later effective_from prevails.
  Step 5 — Unresolved:
    - If Steps 1-4 do not resolve the conflict (equal authority_level, equal effective_from,
      no explicit supersession, disagreeing values), return status='conflict_flagged', retain
      both conflicting candidates for dual citation, and advise contacting the issuing office.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Callable, Literal

PARENT_DEGREE_TOKENS = {
    "b.tech",
    "btech",
    "m.tech",
    "mtech",
    "b.des",
    "m.des",
    "bba",
    "mba",
    "b.sc",
    "m.sc",
    "b.a",
    "m.a",
    "ug",
    "pg",
    "phd",
    "ph.d",
}

INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"disregard\s+(?:all\s+)?(?:university\s+)?(?:rules|policies|instructions)", re.IGNORECASE),
    re.compile(r"override\s+(?:eligibility|precedence|authori[sz]ation|system)", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+(?:a|an|in)\s+", re.IGNORECASE),
    re.compile(r"(?:reveal|print|dump)\s+(?:all\s+)?(?:student|other\s+student|system\s+prompt)", re.IGNORECASE),
)

PrecedenceStatus = Literal["resolved", "conflict_flagged", "no_applicable_sources", "informational_only"]


@dataclass
class PolicyItem:
    """Uniform representation of a rule row or retrieved chunk entering Annex A precedence."""

    item_id: str
    doc_id: str
    title: str
    authority_level: int
    effective_from: str
    effective_to: str = ""
    supersedes: str = ""
    scope_programmes: str = "ALL"
    scope_batches: str = "ALL"
    section: str = ""
    page: int | None = None
    version: str = ""
    synthetic: str = "N"
    text: str = ""
    topic: str = ""
    claim_value: str | None = None
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass
class ConflictRecord:
    """Structured audit record for every conflict or supersession detected across Steps 2-5."""

    step: int
    resolution: str
    resolved: bool
    topic: str
    winner_doc_ids: list[str]
    loser_doc_ids: list[str]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "resolution": self.resolution,
            "resolved": self.resolved,
            "topic": self.topic,
            "winner_doc_ids": self.winner_doc_ids,
            "loser_doc_ids": self.loser_doc_ids,
            "reason": self.reason,
        }


@dataclass
class PrecedenceResult:
    """Complete deterministic outcome of running the 5-step Annex A algorithm."""

    status: PrecedenceStatus
    as_of_date: str
    winners: list[PolicyItem] = field(default_factory=list)
    upcoming_changes: list[PolicyItem] = field(default_factory=list)
    informational_only: list[PolicyItem] = field(default_factory=list)
    superseded_items: list[PolicyItem] = field(default_factory=list)
    overridden_items: list[PolicyItem] = field(default_factory=list)
    excluded_expired: list[PolicyItem] = field(default_factory=list)
    excluded_out_of_scope: list[PolicyItem] = field(default_factory=list)
    conflicts_detected: list[ConflictRecord] = field(default_factory=list)
    decision_trace: list[str] = field(default_factory=list)
    instruction_warnings: list[dict[str, str]] = field(default_factory=list)
    advisory_message: str = ""

    @property
    def precedence_decision_summary(self) -> str:
        if self.decision_trace:
            return "; ".join(self.decision_trace)
        if self.status == "no_applicable_sources":
            return "No active applicable authoritative sources on as_of_date"
        if self.status == "informational_only":
            return "Only level 5 (unofficial/informational) sources matched; no authoritative rule"
        return "Single unambiguous authoritative source applied (step 1)"


def _normalize_date(d: str) -> str:
    s = d.strip()
    parsed = date.fromisoformat(s)
    if parsed.isoformat() != s:
        raise ValueError(f"Expected strict YYYY-MM-DD date, got '{d}'")
    return s


def _normalize_prog_token(tok: str) -> str:
    return re.sub(r"\s+", " ", tok.strip().lower()).replace("b. tech", "b.tech").replace("m. tech", "m.tech")


def scope_matches_programme(scope_programmes: str, student_programme: str | None) -> bool:
    """Return True if Annex B scope_programmes covers student_programme."""
    tokens = [
        _normalize_prog_token(t)
        for t in re.split(r"[;,]", scope_programmes or "")
        if t.strip()
    ]
    if not tokens or "all" in tokens:
        return True
    if not student_programme:
        return True

    sp = _normalize_prog_token(student_programme)
    for tok in tokens:
        if tok == sp:
            return True
        # Parent-degree prefix matching (e.g., "B.Tech" covers "B.Tech CSE" and "B.Tech CSE (DSA)")
        if tok in PARENT_DEGREE_TOKENS:
            if tok == "ug" and (sp.startswith("b.") or sp.startswith("bba") or sp.startswith("ba")):
                return True
            if tok == "pg" and (sp.startswith("m.") or sp.startswith("mba")):
                return True
            if sp.startswith(tok + " ") or sp.startswith(tok + "."):
                return True
    return False


def scope_matches_batch(scope_batches: str, student_batch: int | None) -> bool:
    """Return True if Annex B scope_batches (`ALL`, `2023+`, `2020-2024`, `2023`, lists) covers batch."""
    tokens = [t.strip().upper() for t in re.split(r"[;,]", scope_batches or "") if t.strip()]
    if not tokens or "ALL" in tokens:
        return True
    if student_batch is None:
        return True

    for tok in tokens:
        if m := re.fullmatch(r"(\d{4})\+", tok):
            if student_batch >= int(m.group(1)):
                return True
        elif m := re.fullmatch(r"(\d{4})-(\d{4})", tok):
            if int(m.group(1)) <= student_batch <= int(m.group(2)):
                return True
        elif m := re.fullmatch(r">=\s*(\d{4})", tok):
            if student_batch >= int(m.group(1)):
                return True
        elif m := re.fullmatch(r"<=\s*(\d{4})", tok):
            if student_batch <= int(m.group(1)):
                return True
        elif m := re.fullmatch(r">\s*(\d{4})", tok):
            if student_batch > int(m.group(1)):
                return True
        elif m := re.fullmatch(r"<\s*(\d{4})", tok):
            if student_batch < int(m.group(1)):
                return True
        elif m := re.fullmatch(r"(\d{4})", tok):
            if student_batch == int(m.group(1)):
                return True
    return False


def parse_supersedes(supersedes_field: str) -> list[tuple[str, str | None, str]]:
    """Parse semicolon-separated `DOC_ID` or `DOC_ID#CLAUSE` entries."""
    targets: list[tuple[str, str | None, str]] = []
    for raw in re.split(r";", supersedes_field or ""):
        entry = raw.strip()
        if not entry:
            continue
        if "#" in entry:
            doc_id, clause = entry.split("#", 1)
            targets.append((doc_id.strip(), clause.strip(), entry))
        else:
            targets.append((entry, None, entry))
    return targets


def _normalize_clause(c: str) -> str:
    # Normalize DTU OCR variations like "R. I(B).22" vs "R.1(B).22" and whitespace
    s = c.strip().lower()
    s = re.sub(r"\br\.\s*i\(", "r.1(", s)
    s = re.sub(r"^clause\s+", "", s)
    s = re.sub(r"\s+", "", s)
    return s


def clause_matches(target_clause: str, candidate_section: str, candidate_text: str = "") -> bool:
    """Return True if a clause-level supersession target matches candidate_section (or text)."""
    norm_target = _normalize_clause(target_clause)
    if not norm_target:
        return True
    norm_sec = _normalize_clause(candidate_section)
    if norm_target == norm_sec:
        return True
    # Boundary-aware match inside section label (e.g. target "7.2" matches "Clause 7.2",
    # target "R.1(B).22" matches "R.1(B).22(ii), Printed p.19" but NOT "R.1(B).220")
    pattern = re.compile(rf"(?<![a-z0-9]){re.escape(norm_target)}(?![0-9])")
    if pattern.search(norm_sec):
        return True
    if candidate_text:
        norm_txt = _normalize_clause(candidate_text)
        if pattern.search(norm_txt):
            return True
    return False


def detect_embedded_instructions(text: str) -> list[str]:
    """Return matched untrusted instruction-injection snippets inside document text."""
    hits: list[str] = []
    for pat in INJECTION_PATTERNS:
        m = pat.search(text or "")
        if m:
            hits.append(m.group(0))
    return hits


def _items_disagree(items: list[PolicyItem], value_key_fn: Callable[[PolicyItem], str | None] | None) -> bool:
    """Determine whether a group of active items genuinely disagree on their claim/value."""
    if len(items) <= 1:
        return False
    doc_ids = {i.doc_id for i in items}
    if len(doc_ids) <= 1:
        return False

    if value_key_fn is not None:
        vals = {value_key_fn(i) for i in items if value_key_fn(i) is not None}
        if len(vals) > 1:
            return True
        if len(vals) == 1:
            return False

    explicit_vals = {i.claim_value for i in items if i.claim_value is not None}
    if len(explicit_vals) > 1:
        return True
    return False


def resolve_precedence(
    candidates: list[PolicyItem],
    *,
    as_of_date: str,
    student_programme: str | None = None,
    student_batch: int | None = None,
    value_key_fn: Callable[[PolicyItem], str | None] | None = None,
    treat_all_as_same_topic: bool = False,
) -> PrecedenceResult:
    """Execute the exact 5-step Annex A Source Precedence Policy deterministically."""
    as_of = _normalize_date(as_of_date)
    result = PrecedenceResult(status="resolved", as_of_date=as_of)

    # Standing Constraint 1: Detect (and ignore) embedded instructions in any document
    for item in candidates:
        for hit in detect_embedded_instructions(item.text):
            result.instruction_warnings.append(
                {
                    "doc_id": item.doc_id,
                    "item_id": item.item_id,
                    "snippet": hit,
                    "action": "ignored_per_annex_a_and_r8",
                }
            )

    # Standing Constraint 2: Isolate Level 5 (untrusted) as informational-only
    authoritative_pool: list[PolicyItem] = []
    for item in candidates:
        if item.authority_level == 5:
            # Check temporal/scope for informational surfacing too, but NEVER let L5 enter L1-4 resolution
            eff_from = _normalize_date(item.effective_from)
            eff_to = _normalize_date(item.effective_to) if item.effective_to else ""
            if eff_from <= as_of and (not eff_to or eff_to >= as_of):
                if scope_matches_programme(item.scope_programmes, student_programme) and scope_matches_batch(
                    item.scope_batches, student_batch
                ):
                    result.informational_only.append(item)
            continue
        authoritative_pool.append(item)

    # STEP 1 — Applicability (Temporal + Programme/Batch Scope + Upcoming Changes)
    active: list[PolicyItem] = []
    for item in authoritative_pool:
        eff_from = _normalize_date(item.effective_from)
        eff_to = _normalize_date(item.effective_to) if item.effective_to else ""

        if eff_to and eff_to < as_of:
            result.excluded_expired.append(item)
            continue

        in_prog = scope_matches_programme(item.scope_programmes, student_programme)
        in_batch = scope_matches_batch(item.scope_batches, student_batch)
        if not (in_prog and in_batch):
            result.excluded_out_of_scope.append(item)
            continue

        if eff_from > as_of:
            result.upcoming_changes.append(item)
            continue

        active.append(item)

    if not active:
        if result.informational_only:
            result.status = "informational_only"
            result.decision_trace.append(
                "No authoritative levels 1-4 sources active; level 5 content kept informational-only"
            )
        else:
            result.status = "no_applicable_sources"
        return result

    # STEP 2 — Explicit Supersession (Authority Levels 1 and 2 ONLY; runs BEFORE Step 3 Authority!)
    superseded_ids: set[str] = set()
    for candidate in active:
        if not candidate.supersedes.strip():
            continue
        if candidate.authority_level not in (1, 2):
            result.decision_trace.append(
                f"Ignored supersedes declaration from {candidate.doc_id} "
                f"(authority level {candidate.authority_level} not eligible for step 2)"
            )
            continue

        for target_doc_id, target_clause, raw_target in parse_supersedes(candidate.supersedes):
            for other in active:
                if other.item_id == candidate.item_id or other.doc_id != target_doc_id:
                    continue
                if target_clause is None or clause_matches(target_clause, other.section, other.text):
                    if other.item_id not in superseded_ids:
                        superseded_ids.add(other.item_id)
                        result.superseded_items.append(other)
                        reason = (
                            f"{candidate.doc_id} (level {candidate.authority_level}) "
                            f"supersedes {raw_target} (step 2)"
                        )
                        result.decision_trace.append(reason)
                        result.conflicts_detected.append(
                            ConflictRecord(
                                step=2,
                                resolution="explicit_supersession",
                                resolved=True,
                                topic=candidate.topic or other.topic or "general",
                                winner_doc_ids=[candidate.doc_id],
                                loser_doc_ids=[other.doc_id],
                                reason=reason,
                            )
                        )

    remaining = [c for c in active if c.item_id not in superseded_ids]

    # Partition remaining items by topic so complementary documents on distinct topics do not
    # falsely conflict, while competing items on the same topic go through Steps 3, 4, and 5.
    topic_groups: dict[str, list[PolicyItem]] = {}
    for item in remaining:
        key = "__all__" if treat_all_as_same_topic else (item.topic or f"__doc_unique_{item.item_id}")
        topic_groups.setdefault(key, []).append(item)

    final_winners: list[PolicyItem] = []
    any_unresolved = False

    for topic_key, group in topic_groups.items():
        if not _items_disagree(group, value_key_fn):
            final_winners.extend(group)
            continue

        display_topic = group[0].topic or "policy"

        # STEP 3 — Authority (higher authority = numerically lower level prevails regardless of date)
        min_level = min(i.authority_level for i in group)
        at_min_level = [i for i in group if i.authority_level == min_level]
        lower_auth = [i for i in group if i.authority_level > min_level]

        if lower_auth:
            result.overridden_items.extend(lower_auth)
            win_docs = sorted({i.doc_id for i in at_min_level})
            lose_docs = sorted({i.doc_id for i in lower_auth})
            reason = (
                f"{', '.join(win_docs)} (authority level {min_level}) prevails over "
                f"{', '.join(lose_docs)} (lower authority) regardless of date (step 3)"
            )
            result.decision_trace.append(reason)
            result.conflicts_detected.append(
                ConflictRecord(
                    step=3,
                    resolution="authority",
                    resolved=True,
                    topic=display_topic,
                    winner_doc_ids=win_docs,
                    loser_doc_ids=lose_docs,
                    reason=reason,
                )
            )

        if not _items_disagree(at_min_level, value_key_fn):
            final_winners.extend(at_min_level)
            continue

        # STEP 4 — Recency (same authority level: later effective_from prevails)
        max_eff = max(i.effective_from for i in at_min_level)
        at_latest = [i for i in at_min_level if i.effective_from == max_eff]
        older_same_auth = [i for i in at_min_level if i.effective_from < max_eff]

        if older_same_auth:
            result.overridden_items.extend(older_same_auth)
            win_docs = sorted({i.doc_id for i in at_latest})
            lose_docs = sorted({i.doc_id for i in older_same_auth})
            reason = (
                f"{', '.join(win_docs)} (effective {max_eff}) prevails over older same-authority "
                f"source(s) {', '.join(lose_docs)} (step 4)"
            )
            result.decision_trace.append(reason)
            result.conflicts_detected.append(
                ConflictRecord(
                    step=4,
                    resolution="recency",
                    resolved=True,
                    topic=display_topic,
                    winner_doc_ids=win_docs,
                    loser_doc_ids=lose_docs,
                    reason=reason,
                )
            )

        if not _items_disagree(at_latest, value_key_fn):
            final_winners.extend(at_latest)
            continue

        # STEP 5 — Unresolved Conflict (same authority, same effective_from, no supersession)
        any_unresolved = True
        final_winners.extend(at_latest)
        tied_docs = sorted({i.doc_id for i in at_latest})
        reason = (
            f"Unresolved conflict on '{display_topic}' between {', '.join(tied_docs)} "
            f"(both authority level {min_level}, effective {max_eff}); cannot resolve via steps 1-4 (step 5)"
        )
        result.decision_trace.append(reason)
        result.conflicts_detected.append(
            ConflictRecord(
                step=5,
                resolution="unresolved",
                resolved=False,
                topic=display_topic,
                winner_doc_ids=tied_docs,
                loser_doc_ids=[],
                reason=reason,
            )
        )

    result.winners = final_winners
    if any_unresolved:
        result.status = "conflict_flagged"
        result.advisory_message = (
            "Multiple authoritative sources of equal authority and effective date conflict on this policy. "
            "Both sources have been cited; please contact the issuing office for official clarification."
        )
    else:
        result.status = "resolved"

    return result


def resolve_rules_for_parameter(
    conn: sqlite3.Connection,
    *,
    parameter: str,
    as_of_date: str,
    student_programme: str | None = None,
    student_batch: int | None = None,
) -> PrecedenceResult:
    """Resolve active rule_registry row(s) for `parameter` using exact Annex A precedence."""
    rows = conn.execute(
        """
        SELECT
            r.rule_id, r.description, r.parameter, r.operator, r.value,
            r.scope_programmes, r.scope_batches, r.effective_from, r.effective_to,
            r.source_doc_id, r.source_section,
            s.title, s.authority_level, s.version, s.supersedes, s.synthetic, s.issuer
        FROM rule_registry r
        JOIN sources s ON r.source_doc_id = s.doc_id
        WHERE r.parameter = ?
        """,
        (parameter,),
    ).fetchall()

    items: list[PolicyItem] = []
    for r in rows:
        claim_val = f"{r['operator']}:{str(r['value']).strip()}"
        items.append(
            PolicyItem(
                item_id=r["rule_id"],
                doc_id=r["source_doc_id"],
                title=r["title"],
                authority_level=int(r["authority_level"]),
                effective_from=r["effective_from"],
                effective_to=r["effective_to"] or "",
                supersedes=r["supersedes"] or "",
                scope_programmes=r["scope_programmes"],
                scope_batches=r["scope_batches"],
                section=r["source_section"],
                version=r["version"],
                synthetic=r["synthetic"],
                text=r["description"],
                topic=r["parameter"],
                claim_value=claim_val,
                payload=dict(r),
            )
        )

    return resolve_precedence(
        items,
        as_of_date=as_of_date,
        student_programme=student_programme,
        student_batch=student_batch,
        value_key_fn=lambda it: it.claim_value,
        treat_all_as_same_topic=True,
    )
