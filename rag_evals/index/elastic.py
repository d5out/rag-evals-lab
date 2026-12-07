"""Elasticsearch 8.x retriever supporting BM25, dense_vector kNN, and RRF hybrid."""

from __future__ import annotations

from typing import Any, Literal

from rag_evals.corpus.chunk import Chunk
from rag_evals.embed.base import Embedder
from rag_evals.index.base import Hit, Retriever
from rag_evals.index.memory import reciprocal_rank_fusion


class ElasticRetriever(Retriever):
    """Elasticsearch 8.x retriever using BM25 + dense_vector kNN + client-side RRF."""

    def __init__(
        self,
        embedder: Embedder | None = None,
        es_url: str = "http://localhost:9200",
        index_name: str = "rag_evals_chunks",
        mode: Literal["dense", "bm25", "hybrid"] = "hybrid",
        rrf_k: int = 60,
        client: Any = None,
    ) -> None:
        self.embedder = embedder
        self.es_url = es_url
        self.index_name = index_name
        self.mode = mode
        self.rrf_k = rrf_k
        self._client = client

    def _get_client(self) -> Any:
        if self._client is None:
            try:
                from elasticsearch import Elasticsearch
            except ImportError as exc:
                raise ImportError(
                    "elasticsearch package is required for backend='elastic'. "
                    "Install with: pip install -e '.[elastic]'"
                ) from exc
            self._client = Elasticsearch(self.es_url)
        return self._client

    def index(self, chunks: list[Chunk]) -> None:
        client = self._get_client()
        dims = self.embedder.dimension if (self.embedder is not None and self.mode in ("dense", "hybrid")) else 384

        if client.indices.exists(index=self.index_name):
            client.indices.delete(index=self.index_name)

        mappings: dict[str, Any] = {
            "properties": {
                "chunk_id": {"type": "keyword"},
                "doc_id": {"type": "keyword"},
                "title": {"type": "text"},
                "url": {"type": "keyword"},
                "text": {"type": "text"},
                "embedding": {
                    "type": "dense_vector",
                    "dims": dims,
                    "index": True,
                    "similarity": "cosine",
                },
            }
        }
        client.indices.create(index=self.index_name, mappings=mappings)

        if not chunks:
            return

        embeddings = None
        if self.mode in ("dense", "hybrid"):
            if self.embedder is None:
                raise ValueError("Embedder is required for dense or hybrid Elasticsearch mode")
            embeddings = self.embedder.embed([c.text for c in chunks])

        from elasticsearch.helpers import bulk

        actions = []
        for idx, chunk in enumerate(chunks):
            doc: dict[str, Any] = {
                "chunk_id": chunk.chunk_id,
                "doc_id": chunk.doc_id,
                "title": chunk.title,
                "url": chunk.url,
                "text": chunk.text,
            }
            if embeddings is not None:
                doc["embedding"] = embeddings[idx].tolist()
            actions.append({"_index": self.index_name, "_id": chunk.chunk_id, "_source": doc})

        bulk(client, actions, refresh=True)

    def _hits_from_response(self, resp: dict[str, Any]) -> list[Hit]:
        raw_hits = resp.get("hits", {}).get("hits", [])
        out: list[Hit] = []
        for rank, item in enumerate(raw_hits, start=1):
            src = item["_source"]
            out.append(
                Hit(
                    chunk_id=src["chunk_id"],
                    doc_id=src["doc_id"],
                    title=src["title"],
                    url=src["url"],
                    text=src["text"],
                    score=float(item.get("_score") or 0.0),
                    rank=rank,
                )
            )
        return out

    def _search_bm25(self, query: str, k: int) -> list[Hit]:
        client = self._get_client()
        resp = client.search(
            index=self.index_name,
            size=k,
            query={"match": {"text": query}},
        )
        return self._hits_from_response(resp)

    def _search_dense(self, query: str, k: int) -> list[Hit]:
        if self.embedder is None:
            raise ValueError("Embedder is required for dense search")
        client = self._get_client()
        q_vec = self.embedder.embed_query(query).tolist()
        resp = client.search(
            index=self.index_name,
            size=k,
            knn={
                "field": "embedding",
                "query_vector": q_vec,
                "k": k,
                "num_candidates": max(k * 4, 50),
            },
        )
        return self._hits_from_response(resp)

    def search(self, query: str, k: int = 5) -> list[Hit]:
        if self.mode == "bm25":
            return self._search_bm25(query, k)
        if self.mode == "dense":
            return self._search_dense(query, k)
        pool_k = max(k * 4, 20)
        dense_hits = self._search_dense(query, pool_k)
        bm25_hits = self._search_bm25(query, pool_k)
        return reciprocal_rank_fusion([dense_hits, bm25_hits], k=k, rrf_k=self.rrf_k)
