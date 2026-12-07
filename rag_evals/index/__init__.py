"""Retrieval backends: in-memory (numpy + BM25 + RRF) and Elasticsearch 8.x."""

from rag_evals.index.base import Hit, Retriever
from rag_evals.index.elastic import ElasticRetriever
from rag_evals.index.memory import MemoryRetriever, reciprocal_rank_fusion

__all__ = ["ElasticRetriever", "Hit", "MemoryRetriever", "Retriever", "reciprocal_rank_fusion"]
