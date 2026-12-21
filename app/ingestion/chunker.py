"""Section-aware, page-preserving chunker with cross-reference extraction.

Guarantees:
- Chunks NEVER cross page boundaries, preserving exact 1-indexed page citations.
- Every chunk carries the complete Annex B SourceMetadata, active section/clause label,
  extraction method (`text`/`table`/`ocr`), and extracted cross-references.
"""

from __future__ import annotations

import hashlib
import re

from app.ingestion.models import DocumentChunk, ParsedPage, SourceMetadata

# Recognizes DTU ordinances (R.1(B).22, R. I(B).17), markdown headings, Annexures, Clauses, Tables, FAQs
SECTION_HEADING_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^#{1,6}\s+(.+?)\s*$"),
    re.compile(r"^(R\.\s*[1I]\([A-Z]\)\.\d+[A-Za-z0-9().\s\-/:]{0,80})$"),
    re.compile(r"^(Annexure[\s\-]+[IVX0-9A-Z]+[^\n]{0,80})$", re.IGNORECASE),
    re.compile(r"^(Clause\s+\d+(?:\.\d+)*[^\n]{0,80})$", re.IGNORECASE),
    re.compile(r"^(Synthetic\s+Clause\s+\d+[^\n]{0,80})$", re.IGNORECASE),
    re.compile(r"^(FAQ\s+\d+[^\n]{0,80})$", re.IGNORECASE),
    re.compile(r"^(Table[\s\-]*\d+[A-Za-z0-9.]*\s*:[^\n]{0,90})$", re.IGNORECASE),
    re.compile(r"^(Subject\s*:[^\n]{0,120})$", re.IGNORECASE),
    re.compile(r"^(\d+\.\s+[A-Z][A-Za-z0-9\s,&()\-/]{3,80}:?)$"),
)

# Cross-reference extractors (clauses, annexures, tables, notice numbers)
CROSS_REF_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bR\.\s*[1I]\([A-Z]\)\.\d+(?:\([a-zivx]+\))*", re.IGNORECASE),
    re.compile(r"\bClause\s+[A-Z0-9().\-]+", re.IGNORECASE),
    re.compile(r"\bAnnexure[\s\-]+[IVX0-9A-Z]+", re.IGNORECASE),
    re.compile(r"\bTable[\s\-]+\d+[A-Za-z0-9.]*", re.IGNORECASE),
    re.compile(r"\bNotice\s+No\.?\s*[A-Za-z0-9./\-]+", re.IGNORECASE),
)


def detect_section_heading(line: str) -> str | None:
    """Return normalized section heading if `line` starts a recognizable clause/section."""
    stripped = line.strip()
    if not stripped or len(stripped) > 140 or stripped.startswith("|"):
        return None
    for pat in SECTION_HEADING_PATTERNS:
        m = pat.match(stripped)
        if m:
            heading = re.sub(r"\s+", " ", m.group(1)).strip(" :-#")
            if heading:
                return heading[:120]
    return None


def extract_cross_references(text: str) -> list[str]:
    """Extract deduplicated cross-references (clauses, annexures, tables, notices) from text."""
    refs: list[str] = []
    seen: set[str] = set()
    for pat in CROSS_REF_PATTERNS:
        for m in pat.finditer(text):
            ref = re.sub(r"\s+", " ", m.group(0)).strip(" .,:;")
            norm = ref.lower()
            if norm not in seen:
                seen.add(norm)
                refs.append(ref)
    return refs


def _split_long_block(block: str, max_chars: int, overlap: int) -> list[str]:
    if len(block) <= max_chars:
        return [block]
    parts: list[str] = []
    start = 0
    step = max(1, max_chars - overlap)
    while start < len(block):
        end = min(len(block), start + max_chars)
        if end < len(block):
            # Prefer breaking on newline or sentence/word boundary
            nl = block.rfind("\n", start + max_chars // 2, end)
            sp = block.rfind(" ", start + max_chars // 2, end)
            cut = nl if nl > start else (sp if sp > start else end)
        else:
            cut = end
        piece = block[start:cut].strip()
        if piece:
            parts.append(piece)
        if cut >= len(block):
            break
        start = max(cut - overlap, start + step // 2)
    return parts


def chunk_pages(
    pages: list[ParsedPage],
    metadata: SourceMetadata,
    *,
    chunk_size: int = 900,
    chunk_overlap: int = 150,
) -> list[DocumentChunk]:
    """Split parsed pages into section-aware, single-page chunks preserving full provenance."""
    chunks: list[DocumentChunk] = []
    active_section = "General"
    global_idx = 0

    for parsed_page in pages:
        page_text = parsed_page.text.strip()
        if not page_text:
            continue

        # Segment the page into (section_label, text_block) segments
        segments: list[tuple[str, str]] = []
        current_lines: list[str] = []
        current_sec = active_section

        for line in page_text.splitlines():
            heading = detect_section_heading(line)
            if heading:
                if current_lines:
                    block = "\n".join(current_lines).strip()
                    if block:
                        segments.append((current_sec, block))
                    current_lines = []
                current_sec = heading
                active_section = heading
                current_lines.append(line)
            else:
                current_lines.append(line)

        if current_lines:
            block = "\n".join(current_lines).strip()
            if block:
                segments.append((current_sec, block))

        # Pack small consecutive segments within the SAME section on the SAME page, split large ones
        for sec, block in segments:
            for piece in _split_long_block(block, max_chars=chunk_size, overlap=chunk_overlap):
                content_hash = hashlib.sha256(
                    f"{metadata.doc_id}|{parsed_page.page}|{sec}|{piece}".encode("utf-8")
                ).hexdigest()[:16]
                chunk_id = f"{metadata.doc_id}::p{parsed_page.page}::c{global_idx}"
                chunks.append(
                    DocumentChunk(
                        chunk_id=chunk_id,
                        doc_id=metadata.doc_id,
                        chunk_index=global_idx,
                        page=parsed_page.page,
                        section=sec,
                        text=piece,
                        extraction_method=parsed_page.extraction_method,
                        content_hash=content_hash,
                        metadata=metadata,
                        cross_references=extract_cross_references(piece),
                    )
                )
                global_idx += 1

    return chunks
