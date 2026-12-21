"""Persistent ChromaDB vector store with configurable sentence-transformers embeddings.

Guarantees:
- Persists embeddings to disk via chromadb.PersistentClient (never re-ingests on restart).
- Supports configurable embedding models (`BAAI/bge-small-en-v1.5` or `all-MiniLM-L6-v2`).
- Supports clean doc_id replacement on explicit re-ingestion without leaving orphaned chunks.
"""

from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path
from typing import Any, Protocol

import chromadb

from app.config import get_settings
from app.ingestion.models import DocumentChunk

DEFAULT_COLLECTION_NAME = "university_documents"
_TOKEN_RE = re.compile(r"[a-z0-9]+")


class EmbeddingProvider(Protocol):
    """Minimal protocol for dense text embedding providers."""

    model_name: str

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class SentenceTransformerProvider:
    """Production embedding provider backed by sentence-transformers (cached singleton per model)."""

    _model_cache: dict[str, Any] = {}

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or get_settings().embedding_model

    def _get_model(self) -> Any:
        if self.model_name not in self._model_cache:
            from sentence_transformers import SentenceTransformer

            self._model_cache[self.model_name] = SentenceTransformer(self.model_name)
        return self._model_cache[self.model_name]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._get_model()
        vecs = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return [v.tolist() for v in vecs]

    def embed_query(self, text: str) -> list[float]:
        model = self._get_model()
        # BGE models benefit from query instruction prefix; MiniLM does not require one
        query_text = (
            f"Represent this sentence for searching relevant passages: {text}"
            if "bge-" in self.model_name.lower()
            else text
        )
        vec = model.encode([query_text], normalize_embeddings=True, show_progress_bar=False)[0]
        return vec.tolist()


class DeterministicHashEmbeddingProvider:
    """Fast offline deterministic feature-hashing embedder strictly for isolated unit tests."""

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim
        self.model_name = f"deterministic-hash-{dim}"

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for tok in _TOKEN_RE.findall((text or "").lower()):
            h = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
            idx = h % self.dim
            sign = 1.0 if (h >> 8) % 2 == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(x * x for x in vec))
        if norm > 0:
            vec = [x / norm for x in vec]
        return vec

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text)


class ChromaVectorStore:
    """Persistent ChromaDB wrapper storing chunks with full Annex B & page/section metadata."""

    def __init__(
        self,
        persist_dir: Path | str | None = None,
        *,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        embedder: EmbeddingProvider | None = None,
    ) -> None:
        self.persist_dir = Path(persist_dir) if persist_dir is not None else get_settings().chroma_dir
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self.embedder: EmbeddingProvider = embedder or SentenceTransformerProvider()
        self.client = chromadb.PersistentClient(path=str(self.persist_dir))
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine", "embedding_model": self.embedder.model_name},
        )

    def count(self) -> int:
        return int(self.collection.count())

    def delete_document(self, doc_id: str) -> None:
        """Delete all existing chunks for a given doc_id prior to clean re-upsert."""
        existing = self.collection.get(where={"doc_id": doc_id}, include=[])
        ids = existing.get("ids") or []
        if ids:
            self.collection.delete(ids=ids)

    def upsert_chunks(self, chunks: list[DocumentChunk], *, batch_size: int = 64) -> int:
        """Embed and persist chunks into ChromaDB in batches."""
        if not chunks:
            return 0
        doc_ids = {c.doc_id for c in chunks}
        for did in doc_ids:
            self.delete_document(did)

        total = 0
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            ids = [c.chunk_id for c in batch]
            docs = [c.text for c in batch]
            metas = [c.to_chroma_metadata() for c in batch]
            embeddings = self.embedder.embed_documents(docs)
            self.collection.upsert(
                ids=ids,
                documents=docs,
                metadatas=metas,
                embeddings=embeddings,
            )
            total += len(batch)
        return total

    def dense_search(
        self,
        query: str,
        *,
        top_k: int = 8,
        where: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Run cosine similarity dense search returning normalized similarity scores in [0, 1]."""
        total = self.count()
        if total == 0:
            return []
        n_results = min(top_k, total)
        q_emb = self.embedder.embed_query(query)
        kwargs: dict[str, Any] = {
            "query_embeddings": [q_emb],
            "n_results": n_results,
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where
        res = self.collection.query(**kwargs)
        ids = (res.get("ids") or [[]])[0]
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]

        hits: list[dict[str, Any]] = []
        for cid, doc_text, meta, dist in zip(ids, docs, metas, dists):
            sim = max(0.0, min(1.0, 1.0 - float(dist)))
            hits.append(
                {
                    "chunk_id": cid,
                    "text": doc_text,
                    "metadata": dict(meta or {}),
                    "dense_score": round(sim, 4),
                }
            )
        return hits

    def health_check(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "persist_dir": str(self.persist_dir),
            "collection": self.collection_name,
            "embedding_model": self.embedder.model_name,
            "chunks_count": self.count(),
        }
