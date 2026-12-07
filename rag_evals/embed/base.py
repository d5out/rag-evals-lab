"""Base interface for text embedders."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class Embedder(ABC):
    """Abstract interface for dense text embedding models."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Return the embedding vector dimension."""

    @abstractmethod
    def embed(self, texts: list[str]) -> np.ndarray:
        """Embed a batch of texts into an L2-normalized (N, D) float32 array."""

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query string into a 1D float32 vector."""
        return self.embed([query])[0]
