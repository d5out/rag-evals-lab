"""In-memory retriever supporting dense cosine similarity, BM25, and RRF hybrid."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Literal

import numpy as np
from rank_bm25 import BM25Okapi

from rag_evals.corpus.chunk import Chunk
from rag_evals.embed.base import Embedder
from rag_evals.index.base import Hit, Retriever

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def reciprocal_rank_fusion(
    ranked_lists: list[list[Hit]],
    k: int,
    rrf_k: int = 60,
) -> list[Hit]:
    """Fuse multiple ranked Hit lists using Reciprocal Rank Fusion."""
    scores: dict[str, float] = {}
    hit_by_id: dict[str, Hit] = {}

    for hits in ranked_lists:
        for rank_idx, hit in enumerate(hits, start=1):
            scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + 1.0 / (rrf_k + rank_idx)
            if hit.chunk_id not in hit_by_id:
                hit_by_id[hit.chunk_id] = hit

    ordered_ids = sorted(scores.keys(), key=lambda cid: scores[cid], reverse=True)[:k]
    fused: list[Hit] = []
    for new_rank, cid in enumerate(ordered_ids, start=1):
        base = hit_by_id[cid]
        fused.append(
            Hit(
                chunk_id=base.chunk_id,
                doc_id=base.doc_id,
                title=base.title,
                url=base.url,
                text=base.text,
                score=scores[cid],
                rank=new_rank,
            )
        )
    return fused


class MemoryRetriever(Retriever):
    """Zero-infrastructure in-memory retriever (numpy cosine + rank_bm25 + RRF)."""

    def __init__(
        self,
        embedder: Embedder | None = None,
        mode: Literal["dense", "bm25", "hybrid"] = "hybrid",
        rrf_k: int = 60,
    ) -> None:
        self.embedder = embedder
        self.mode = mode
        self.rrf_k = rrf_k
        self._chunks: list[Chunk] = []
        self._embeddings: np.ndarray | None = None
        self._bm25: BM25Okapi | None = None

    def index(self, chunks: list[Chunk]) -> None:
        self._chunks = list(chunks)
        if not self._chunks:
            self._embeddings = None
            self._bm25 = None
            return

        if self.mode in ("bm25", "hybrid"):
            tokenized = [_tokenize(c.text) for c in self._chunks]
            self._bm25 = BM25Okapi(tokenized)

        if self.mode in ("dense", "hybrid"):
            if self.embedder is None:
                raise ValueError("Embedder is required for dense or hybrid mode")
            self._embeddings = self.embedder.embed([c.text for c in self._chunks])

    def _search_dense(self, query: str, k: int) -> list[Hit]:
        if self._embeddings is None or len(self._chunks) == 0 or self.embedder is None:
            return []
        q_vec = self.embedder.embed_query(query)
        sims = self._embeddings @ q_vec
        top_idx = np.argsort(-sims)[:k]
        return [
            Hit(
                chunk_id=self._chunks[i].chunk_id,
                doc_id=self._chunks[i].doc_id,
                title=self._chunks[i].title,
                url=self._chunks[i].url,
                text=self._chunks[i].text,
                score=float(sims[i]),
                rank=rank,
            )
            for rank, i in enumerate(top_idx, start=1)
        ]

    def _search_bm25(self, query: str, k: int) -> list[Hit]:
        if self._bm25 is None or len(self._chunks) == 0:
            return []
        tokens = _tokenize(query)
        scores = self._bm25.get_scores(tokens)
        top_idx = np.argsort(-scores)[:k]
        return [
            Hit(
                chunk_id=self._chunks[i].chunk_id,
                doc_id=self._chunks[i].doc_id,
                title=self._chunks[i].title,
                url=self._chunks[i].url,
                text=self._chunks[i].text,
                score=float(scores[i]),
                rank=rank,
            )
            for rank, i in enumerate(top_idx, start=1)
        ]

    def search(self, query: str, k: int = 5) -> list[Hit]:
        if self.mode == "dense":
            return self._search_dense(query, k)
        if self.mode == "bm25":
            return self._search_bm25(query, k)
        # Hybrid RRF: fetch deeper candidate pools before fusing
        pool_k = max(k * 4, 20)
        dense_hits = self._search_dense(query, pool_k)
        bm25_hits = self._search_bm25(query, pool_k)
        return reciprocal_rank_fusion([dense_hits, bm25_hits], k=k, rrf_k=self.rrf_k)

    def save(self, directory: Path) -> None:
        """Persist chunks and embeddings to disk."""
        directory.mkdir(parents=True, exist_ok=True)
        chunks_path = directory / "chunks.jsonl"
        with chunks_path.open("w", encoding="utf-8") as f:
            for c in self._chunks:
                f.write(c.model_dump_json() + "\n")
        if self._embeddings is not None:
            np.save(directory / "embeddings.npy", self._embeddings)

    def load(self, directory: Path) -> None:
        """Load persisted chunks and embeddings from disk."""
        chunks_path = directory / "chunks.jsonl"
        if not chunks_path.exists():
            raise FileNotFoundError(f"Index chunks not found at {chunks_path}")
        chunks: list[Chunk] = []
        with chunks_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    chunks.append(Chunk.model_validate(json.loads(line)))
        self._chunks = chunks
        if self.mode in ("bm25", "hybrid") and self._chunks:
            self._bm25 = BM25Okapi([_tokenize(c.text) for c in self._chunks])
        emb_path = directory / "embeddings.npy"
        if emb_path.exists():
            self._embeddings = np.load(emb_path)
        elif self.mode in ("dense", "hybrid"):
            if self.embedder is None:
                raise ValueError("Embedder is required to build missing embeddings")
            self._embeddings = self.embedder.embed([c.text for c in self._chunks])
