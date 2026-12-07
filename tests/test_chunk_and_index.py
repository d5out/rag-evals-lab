"""Unit tests for document chunking and in-memory retrieval."""

from __future__ import annotations

from pathlib import Path

from rag_evals.corpus.chunk import chunk_document, chunk_documents
from rag_evals.corpus.fetch import Document
from rag_evals.embed.local import HashEmbedder
from rag_evals.index.memory import MemoryRetriever


def _sample_docs() -> list[Document]:
    return [
        Document(
            doc_id="doc_001",
            title="VAT Registration",
            url="https://www.gov.uk/vat-registration",
            fetched_at="2026-12-07T00:00:00Z",
            text=(
                "# VAT Registration\n\n"
                "You must register for VAT if your VAT taxable turnover exceeds £90,000 in 12 months.\n\n"
                "## Voluntary registration\n\n"
                "You can also register voluntarily if your turnover is below the threshold."
            ),
        ),
        Document(
            doc_id="doc_002",
            title="PAYE for Employers",
            url="https://www.gov.uk/paye-for-employers",
            fetched_at="2026-12-07T00:00:00Z",
            text=(
                "# PAYE for Employers\n\n"
                "Register as an employer before your first payday. "
                "You cannot register more than 2 months before you start paying staff."
            ),
        ),
    ]


def test_fixed_and_heading_chunking() -> None:
    doc = _sample_docs()[0]
    fixed = chunk_document(doc, strategy="fixed", chunk_size=20, chunk_overlap=5)
    assert len(fixed) >= 2
    assert all(c.doc_id == "doc_001" for c in fixed)

    heading = chunk_document(doc, strategy="heading", chunk_size=200, chunk_overlap=20)
    assert len(heading) >= 1
    assert "VAT Registration" in heading[0].text


def test_memory_retriever_modes_and_persistence(tmp_path: Path) -> None:
    docs = _sample_docs()
    chunks = chunk_documents(docs, strategy="fixed", chunk_size=200, chunk_overlap=20)
    embedder = HashEmbedder(dim=128)

    for mode in ("dense", "bm25", "hybrid"):
        retriever = MemoryRetriever(embedder=embedder, mode=mode)
        retriever.index(chunks)
        hits = retriever.search("VAT taxable turnover £90,000", k=2)
        assert len(hits) == 2
        assert hits[0].doc_id == "doc_001"

    hybrid = MemoryRetriever(embedder=embedder, mode="hybrid")
    hybrid.index(chunks)
    hybrid.save(tmp_path)

    reloaded = MemoryRetriever(embedder=embedder, mode="hybrid")
    reloaded.load(tmp_path)
    hits2 = reloaded.search("register as an employer PAYE", k=1)
    assert len(hits2) == 1
    assert hits2[0].doc_id == "doc_002"
