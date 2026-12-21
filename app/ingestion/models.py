"""Strict Pydantic v2 schemas for Annex B Source Metadata, parsed pages, chunks, and ingestion results.

IMPORTANT: Never silently invent or repair missing/invalid source metadata. Every Annex B field
is validated explicitly so malformed metadata fails loudly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

DocType = Literal["regulation", "circular", "notice", "faq", "handbook", "unofficial"]
SyntheticFlag = Literal["Y", "N"]
ExtractionMethod = Literal["text", "table", "ocr"]


def _validate_iso_date(value: str, field_name: str, allow_empty: bool = False) -> str:
    cleaned = value.strip()
    if not cleaned:
        if allow_empty:
            return ""
        raise ValueError(f"{field_name} is required and cannot be empty")
    try:
        parsed = date.fromisoformat(cleaned)
    except ValueError as exc:
        raise ValueError(f"{field_name} must be a valid YYYY-MM-DD date, got '{value}'") from exc
    if parsed.isoformat() != cleaned:
        raise ValueError(f"{field_name} must use strict YYYY-MM-DD format, got '{value}'")
    return cleaned


class SourceMetadata(BaseModel):
    """Exact 14-field Annex B Source Register metadata contract (no silent defaults or repairs)."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    issuer: str = Field(min_length=1)
    authority_level: int = Field(ge=1, le=5)
    doc_type: DocType
    version: str = Field(min_length=1)
    effective_from: str
    effective_to: str = ""
    supersedes: str = ""
    scope_programmes: str = Field(min_length=1)
    scope_batches: str = Field(min_length=1)
    provenance: str = Field(min_length=1)
    retrieved_on: str
    synthetic: SyntheticFlag

    @field_validator(
        "doc_id",
        "title",
        "issuer",
        "version",
        "scope_programmes",
        "scope_batches",
        "provenance",
    )
    @classmethod
    def _strip_non_empty(cls, v: str) -> str:
        s = v.strip()
        if not s:
            raise ValueError("Field cannot be blank or whitespace-only")
        return s

    @field_validator("supersedes", mode="before")
    @classmethod
    def _clean_supersedes(cls, v: Any) -> str:
        if v is None:
            return ""
        return str(v).strip()

    @field_validator("effective_to", mode="before")
    @classmethod
    def _clean_effective_to(cls, v: Any) -> str:
        if v is None:
            return ""
        return str(v).strip()

    @field_validator("synthetic", mode="before")
    @classmethod
    def _normalize_synthetic(cls, v: Any) -> str:
        if not isinstance(v, str):
            raise ValueError("synthetic must be 'Y' or 'N'")
        s = v.strip().upper()
        if s not in {"Y", "N"}:
            raise ValueError(f"synthetic must be 'Y' or 'N', got '{v}'")
        return s

    @model_validator(mode="after")
    def _validate_dates(self) -> "SourceMetadata":
        self.effective_from = _validate_iso_date(self.effective_from, "effective_from", allow_empty=False)
        self.effective_to = _validate_iso_date(self.effective_to, "effective_to", allow_empty=True)
        self.retrieved_on = _validate_iso_date(self.retrieved_on, "retrieved_on", allow_empty=False)
        if self.effective_to and self.effective_to < self.effective_from:
            raise ValueError(
                f"effective_to ({self.effective_to}) cannot precede effective_from ({self.effective_from})"
            )
        return self

    def to_chroma_metadata(self) -> dict[str, str | int]:
        """Return flat primitive metadata suitable for ChromaDB storage."""
        return {
            "doc_id": self.doc_id,
            "title": self.title,
            "issuer": self.issuer,
            "authority_level": int(self.authority_level),
            "doc_type": self.doc_type,
            "version": self.version,
            "effective_from": self.effective_from,
            "effective_to": self.effective_to,
            "supersedes": self.supersedes,
            "scope_programmes": self.scope_programmes,
            "scope_batches": self.scope_batches,
            "provenance": self.provenance,
            "retrieved_on": self.retrieved_on,
            "synthetic": self.synthetic,
        }


@dataclass
class ParsedPage:
    """Single parsed page from a document with extraction provenance."""

    page: int
    text: str
    extraction_method: ExtractionMethod
    tables_count: int = 0
    ocr_confidence: float | None = None


@dataclass
class DocumentChunk:
    """Chunk with complete Annex B metadata and exact page/section provenance."""

    chunk_id: str
    doc_id: str
    chunk_index: int
    page: int
    section: str
    text: str
    extraction_method: ExtractionMethod
    content_hash: str
    metadata: SourceMetadata
    cross_references: list[str] = field(default_factory=list)

    def to_chroma_metadata(self) -> dict[str, str | int]:
        meta = self.metadata.to_chroma_metadata()
        meta.update(
            {
                "chunk_index": self.chunk_index,
                "page": self.page,
                "section": self.section,
                "extraction_method": self.extraction_method,
                "content_hash": self.content_hash,
                "cross_references": ";".join(self.cross_references),
            }
        )
        return meta


class ExtractedRuleCandidate(BaseModel):
    """Schema-validated rule candidate extracted deterministically from a document chunk."""

    rule_id: str = Field(min_length=1)
    description: str = Field(min_length=1)
    parameter: str = Field(min_length=1)
    operator: Literal[">=", "<=", "==", "between"]
    value: str = Field(min_length=1)
    scope_programmes: str = Field(min_length=1)
    scope_batches: str = Field(min_length=1)
    effective_from: str
    effective_to: str = ""
    source_doc_id: str = Field(min_length=1)
    source_section: str = Field(min_length=1)
    page: int = Field(ge=1)
    evidence_snippet: str = Field(min_length=1)
    extraction_method: str = "deterministic_regex"


class IngestResult(BaseModel):
    """Response model compatible with Section 6 POST /ingest plus rule-sync audit summary."""

    doc_id: str
    chunks_indexed: int
    status: Literal["indexed", "skipped_unchanged"]
    pages_processed: int
    ocr_pages: int
    rules_synced: int
    rules_rejected: int
    file_sha256: str
