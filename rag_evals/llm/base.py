"""Base LLM provider interface and Completion model."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel

from rag_evals.llm.cache import LLMCache


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0


class Completion(BaseModel):
    """Normalized LLM completion output."""

    text: str
    usage: Usage
    latency_ms: float
    provider: str
    model: str
    cached: bool = False


class LLMProvider(ABC):
    """Abstract base class for LLM providers with transparent SQLite caching."""

    provider_name: str

    def __init__(self, model: str, cache: LLMCache | None = None) -> None:
        self.model = model
        self.cache = cache

    @abstractmethod
    def _call_api(self, messages: list[dict[str, str]], **params: Any) -> Completion:
        """Execute the underlying provider call."""

    def generate(self, messages: list[dict[str, str]], **params: Any) -> Completion:
        """Generate a completion, reading from and writing to the SQLite cache if enabled."""
        if self.cache is not None:
            key = LLMCache.make_key(self.provider_name, self.model, messages, params)
            hit = self.cache.get(key)
            if hit is not None:
                return Completion(
                    text=hit["text"],
                    usage=Usage.model_validate(hit["usage"]),
                    latency_ms=0.0,
                    provider=self.provider_name,
                    model=self.model,
                    cached=True,
                )

        completion = self._call_api(messages, **params)

        if self.cache is not None:
            key = LLMCache.make_key(self.provider_name, self.model, messages, params)
            self.cache.set(
                key,
                self.provider_name,
                self.model,
                {
                    "text": completion.text,
                    "usage": completion.usage.model_dump(),
                },
            )
        return completion
