"""Hybrid Retrieval (ChromaDB Dense + SQLite Lexical BM25 via RRF), Cross-Reference Expansion,
and Annex A Precedence Integration.
"""

from __future__ import annotations

import json
import math
import re
import sqlite3
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.db.database import get_connection
from app.ingestion.rule_sync import extract_policy_claims_from_text
from app.precedence.engine import PolicyItem, PrecedenceResult, clause_matches, resolve_precedence
from app.retrieval.vector_store import ChromaVectorStore

TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")


def _tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall((text or "").lower())


@dataclass
class RetrievedChunk:
    """Single retrieved chunk with hybrid score breakdown and full source provenance."""

    chunk_id: str
    doc_id: str
    title: str
    issuer: str
    authority_level: int
    doc_type: str
    version: str
    effective_from: str
    effective_to: str
    supersedes: str
    scope_programmes: str
    scope_batches: str
    provenance: str
    retrieved_on: str
    synthetic: str
    page: int
    section: str
    extraction_method: str
    text: str
    cross_references: list[str] = field(default_factory=list)
    dense_score: float = 0.0
    bm25_score: float = 0.0
    hybrid_score: float = 0.0
    via_cross_reference: bool = False

    def to_citation(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "title": self.title,
            "section": self.section,
            "page": self.page,
            "version": self.version,
            "effective_from": self.effective_from,
        }


class HybridRetriever:
    """Combines ChromaDB dense search with Okapi BM25 lexical search over persisted SQLite chunks."""

    def __init__(
        self,
        vector_store: ChromaVectorStore,
        db_path: Path | str | None = None,
        *,
        rrf_k: int = 60,
        dense_weight: float = 1.0,
        lexical_weight: float = 1.0,
    ) -> None:
        self.vector_store = vector_store
        self.db_path = db_path
        self.rrf_k = rrf_k
        self.dense_weight = dense_weight
        self.lexical_weight = lexical_weight

    def _fetch_all_chunks_from_sqlite(self, conn: sqlite3.Connection) -> list[dict[str, Any]]:
        rows = conn.execute(
            """
            SELECT
                c.chunk_id, c.doc_id, c.chunk_index, c.page, c.section,
                c.extraction_method, c.cross_references_json, c.text,
                s.title, s.issuer, s.authority_level, s.doc_type, s.version,
                s.effective_from, s.effective_to, s.supersedes,
                s.scope_programmes, s.scope_batches, s.provenance,
                s.retrieved_on, s.synthetic
            FROM document_chunks c
            JOIN sources s ON c.doc_id = s.doc_id
            """
        ).fetchall()
        return [dict(r) for r in rows]

    def lexical_bm25_search(
        self,
        query: str,
        *,
        top_k: int = 12,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> list[dict[str, Any]]:
        """Run Okapi BM25 lexical ranking over persisted document_chunks in SQLite."""
        q_tokens = _tokenize(query)
        if not q_tokens:
            return []

        conn = get_connection(self.db_path)
        try:
            docs = self._fetch_all_chunks_from_sqlite(conn)
        finally:
            conn.close()

        if not docs:
            return []

        tokenized_docs: list[list[str]] = []
        df: Counter[str] = Counter()
        for d in docs:
            # Boost exact clause/section/title matches alongside body text
            searchable = f"{d['doc_id']} {d['title']} {d['section']} {d['text']}"
            toks = _tokenize(searchable)
            tokenized_docs.append(toks)
            for unique_tok in set(toks):
                df[unique_tok] += 1

        n_docs = len(docs)
        avgdl = sum(len(t) for t in tokenized_docs) / max(1, n_docs)

        scored: list[tuple[float, dict[str, Any]]] = []
        for doc_row, doc_tokens in zip(docs, tokenized_docs):
            tf = Counter(doc_tokens)
            dl = len(doc_tokens)
            score = 0.0
            for qt in q_tokens:
                freq = tf.get(qt, 0)
                if freq == 0:
                    continue
                doc_freq = df.get(qt, 0)
                idf = math.log(1.0 + (n_docs - doc_freq + 0.5) / (doc_freq + 0.5))
                denom = freq + k1 * (1.0 - b + b * (dl / max(1.0, avgdl)))
                score += idf * ((freq * (k1 + 1.0)) / max(1e-9, denom))
            if score > 0.0:
                enriched = dict(doc_row)
                enriched["bm25_score"] = round(score, 4)
                scored.append((score, enriched))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [item for _, item in scored[:top_k]]

    def _row_to_chunk(
        self,
        row: dict[str, Any],
        *,
        dense_score: float = 0.0,
        bm25_score: float = 0.0,
        hybrid_score: float = 0.0,
        via_cross_reference: bool = False,
    ) -> RetrievedChunk:
        raw_refs = row.get("cross_references_json")
        if isinstance(raw_refs, str):
            try:
                refs = json.loads(raw_refs)
            except json.JSONDecodeError:
                refs = []
        elif isinstance(row.get("cross_references"), str):
            refs = [x for x in row["cross_references"].split(";") if x]
        else:
            refs = list(row.get("cross_references") or [])

        return RetrievedChunk(
            chunk_id=str(row["chunk_id"]),
            doc_id=str(row["doc_id"]),
            title=str(row["title"]),
            issuer=str(row["issuer"]),
            authority_level=int(row["authority_level"]),
            doc_type=str(row["doc_type"]),
            version=str(row["version"]),
            effective_from=str(row["effective_from"]),
            effective_to=str(row.get("effective_to") or ""),
            supersedes=str(row.get("supersedes") or ""),
            scope_programmes=str(row["scope_programmes"]),
            scope_batches=str(row["scope_batches"]),
            provenance=str(row["provenance"]),
            retrieved_on=str(row["retrieved_on"]),
            synthetic=str(row["synthetic"]),
            page=int(row["page"]),
            section=str(row["section"]),
            extraction_method=str(row.get("extraction_method", "text")),
            text=str(row["text"]),
            cross_references=refs,
            dense_score=dense_score,
            bm25_score=bm25_score,
            hybrid_score=hybrid_score,
            via_cross_reference=via_cross_reference,
        )

    def search(
        self,
        query: str,
        *,
        top_k: int = 8,
        dense_k: int = 16,
        lexical_k: int = 16,
        expand_cross_refs: bool = True,
        max_cross_ref_chunks: int = 2,
    ) -> list[RetrievedChunk]:
        """Run hybrid Dense + BM25 search with Reciprocal Rank Fusion and cross-reference expansion."""
        dense_hits = self.vector_store.dense_search(query, top_k=dense_k)
        lexical_hits = self.lexical_bm25_search(query, top_k=lexical_k)

        # Lookup authoritative SQLite metadata by chunk_id so metadata is always complete & fresh
        conn = get_connection(self.db_path)
        try:
            sqlite_by_id = {r["chunk_id"]: r for r in self._fetch_all_chunks_from_sqlite(conn)}
        finally:
            conn.close()

        rrf_scores: dict[str, float] = {}
        dense_map: dict[str, float] = {}
        bm25_map: dict[str, float] = {}

        for rank, hit in enumerate(dense_hits, start=1):
            cid = hit["chunk_id"]
            dense_map[cid] = float(hit["dense_score"])
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + self.dense_weight / (self.rrf_k + rank)

        for rank, hit in enumerate(lexical_hits, start=1):
            cid = hit["chunk_id"]
            bm25_map[cid] = float(hit["bm25_score"])
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + self.lexical_weight / (self.rrf_k + rank)

        ranked_ids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)
        results: list[RetrievedChunk] = []
        for cid in ranked_ids[:top_k]:
            row = sqlite_by_id.get(cid)
            if row is None:
                continue
            results.append(
                self._row_to_chunk(
                    row,
                    dense_score=dense_map.get(cid, 0.0),
                    bm25_score=bm25_map.get(cid, 0.0),
                    hybrid_score=round(rrf_scores[cid], 6),
                )
            )

        if expand_cross_refs and results and max_cross_ref_chunks > 0:
            results = self._expand_cross_references(
                results, sqlite_by_id, max_extra=max_cross_ref_chunks
            )

        return results

    def _expand_cross_references(
        self,
        base_chunks: list[RetrievedChunk],
        sqlite_by_id: dict[str, dict[str, Any]],
        *,
        max_extra: int,
    ) -> list[RetrievedChunk]:
        """Follow explicit clause/annexure cross-references inside top retrieved chunks."""
        present_ids = {c.chunk_id for c in base_chunks}
        extras: list[RetrievedChunk] = []

        for chunk in base_chunks[:3]:
            for ref in chunk.cross_references:
                if len(extras) >= max_extra:
                    break
                # Look for matching target section within the same doc first, then any doc
                candidates = sorted(
                    sqlite_by_id.values(),
                    key=lambda r: (0 if r["doc_id"] == chunk.doc_id else 1, r["authority_level"], r["page"]),
                )
                for row in candidates:
                    if row["chunk_id"] in present_ids:
                        continue
                    if clause_matches(ref, row["section"]):
                        present_ids.add(row["chunk_id"])
                        extras.append(
                            self._row_to_chunk(
                                row,
                                hybrid_score=round(chunk.hybrid_score * 0.85, 6),
                                via_cross_reference=True,
                            )
                        )
                        break
        return base_chunks + extras

    def search_with_precedence(
        self,
        query: str,
        *,
        as_of_date: str,
        student_programme: str | None = None,
        student_batch: int | None = None,
        top_k: int = 12,
        expand_cross_refs: bool = True,
    ) -> PrecedenceResult:
        """Retrieve hybrid chunks and apply the exact 5-step Annex A Source Precedence Policy."""
        chunks = self.search(query, top_k=top_k, expand_cross_refs=expand_cross_refs)

        # Convert retrieved chunks to PolicyItems; attach deterministic extracted claim (topic, value)
        # when present so competing claims across documents trigger Steps 3, 4, and 5 accurately.
        items: list[PolicyItem] = []
        for ch in chunks:
            claims = extract_policy_claims_from_text(ch.text)
            if claims:
                for idx, (param, val) in enumerate(claims):
                    items.append(
                        PolicyItem(
                            item_id=f"{ch.chunk_id}#claim{idx}",
                            doc_id=ch.doc_id,
                            title=ch.title,
                            authority_level=ch.authority_level,
                            effective_from=ch.effective_from,
                            effective_to=ch.effective_to,
                            supersedes=ch.supersedes,
                            scope_programmes=ch.scope_programmes,
                            scope_batches=ch.scope_batches,
                            section=ch.section,
                            page=ch.page,
                            version=ch.version,
                            synthetic=ch.synthetic,
                            text=ch.text,
                            topic=param,
                            claim_value=val,
                            payload={"chunk": ch},
                        )
                    )
            else:
                items.append(
                    PolicyItem(
                        item_id=ch.chunk_id,
                        doc_id=ch.doc_id,
                        title=ch.title,
                        authority_level=ch.authority_level,
                        effective_from=ch.effective_from,
                        effective_to=ch.effective_to,
                        supersedes=ch.supersedes,
                        scope_programmes=ch.scope_programmes,
                        scope_batches=ch.scope_batches,
                        section=ch.section,
                        page=ch.page,
                        version=ch.version,
                        synthetic=ch.synthetic,
                        text=ch.text,
                        topic="",
                        claim_value=None,
                        payload={"chunk": ch},
                    )
                )

        return resolve_precedence(
            items,
            as_of_date=as_of_date,
            student_programme=student_programme,
            student_batch=student_batch,
            value_key_fn=lambda it: it.claim_value,
            treat_all_as_same_topic=False,
        )
