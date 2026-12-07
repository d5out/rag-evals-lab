"""Unit tests for LLM caching, citation parsing, and RAG pipeline."""

from __future__ import annotations

from pathlib import Path

from rag_evals.corpus.chunk import chunk_documents
from rag_evals.corpus.fetch import Document
from rag_evals.embed.local import HashEmbedder
from rag_evals.index.base import Hit
from rag_evals.index.memory import MemoryRetriever
from rag_evals.llm.cache import LLMCache
from rag_evals.llm.mock import MockProvider
from rag_evals.rag.pipeline import RAGPipeline, is_refusal, parse_citations


def test_parse_citations_and_refusal() -> None:
    hits = [
        Hit(
            chunk_id="doc_001_c000",
            doc_id="doc_001",
            title="Doc 1",
            url="https://example.com/1",
            text="Text 1",
            score=1.0,
            rank=1,
        ),
        Hit(
            chunk_id="doc_002_c000",
            doc_id="doc_002",
            title="Doc 2",
            url="https://example.com/2",
            text="Text 2",
            score=0.8,
            rank=2,
        ),
    ]
    indices, doc_ids = parse_citations("Threshold is £90,000 [1] and PAYE applies [1, 2].", hits)
    assert indices == [1, 2]
    assert doc_ids == ["doc_001", "doc_002"]
    assert is_refusal("INSUFFICIENT_CONTEXT: Not enough info.")
    assert not is_refusal("The threshold is £90,000 [1].")


def test_rag_pipeline_and_sqlite_cache(tmp_path: Path) -> None:
    docs = [
        Document(
            doc_id="doc_001",
            title="VAT Threshold",
            url="https://www.gov.uk/vat-registration",
            fetched_at="2026-12-07T00:00:00Z",
            text="Businesses must register for VAT when turnover exceeds £90,000.",
        )
    ]
    chunks = chunk_documents(docs, chunk_size=200, chunk_overlap=20)
    retriever = MemoryRetriever(embedder=HashEmbedder(dim=64), mode="hybrid")
    retriever.index(chunks)

    cache = LLMCache(tmp_path / "cache.sqlite")
    provider = MockProvider(model="mock-model", cache=cache)
    pipeline = RAGPipeline(retriever=retriever, generator=provider, top_k=1)

    res1 = pipeline.run("When must a business register for VAT?")
    assert not res1.completion.cached
    assert res1.cited_doc_ids == ["doc_001"]
    assert not res1.refused

    res2 = pipeline.run("When must a business register for VAT?")
    assert res2.completion.cached
    assert res2.answer == res1.answer
