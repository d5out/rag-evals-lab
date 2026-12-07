"""Base Retriever interface and Hit data model."""

from __future__ import annotations

from abc import ABC, abstractmethod

from pydantic import BaseModel

from rag_evals.corpus.chunk import Chunk


class Hit(BaseModel):
    """A retrieved chunk with rank and score."""

    chunk_id: str
    doc_id: str
    title: str
    url: str
    text: str
    score: float
    rank: int


class Retriever(ABC):
    """Abstract interface for retrieval backends."""

    @abstractmethod
    def index(self, chunks: list[Chunk]) -> None:
        """Index a list of chunks."""

    @abstractmethod
    def search(self, query: str, k: int = 5) -> list[Hit]:
        """Return the top-k matching chunks for a query."""
