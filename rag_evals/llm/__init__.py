"""LLM provider factory and exports."""

from __future__ import annotations

from rag_evals.config import EnvSettings
from rag_evals.llm.anthropic import AnthropicProvider
from rag_evals.llm.base import Completion, LLMProvider, Usage
from rag_evals.llm.cache import LLMCache
from rag_evals.llm.mock import MockProvider
from rag_evals.llm.ollama import OllamaProvider
from rag_evals.llm.openai import OpenAIProvider


def build_provider(
    provider: str,
    model: str,
    env: EnvSettings,
    cache: LLMCache | None = None,
) -> LLMProvider:
    """Instantiate an LLMProvider by name."""
    if provider == "mock":
        return MockProvider(model=model, cache=cache)
    if provider == "anthropic":
        return AnthropicProvider(model=model, api_key=env.anthropic_api_key, cache=cache)
    if provider == "openai":
        return OpenAIProvider(model=model, api_key=env.openai_api_key, cache=cache)
    if provider == "ollama":
        return OllamaProvider(model=model, host=env.ollama_host, cache=cache)
    raise ValueError(f"Unsupported LLM provider: {provider}")


__all__ = [
    "AnthropicProvider",
    "Completion",
    "LLMCache",
    "LLMProvider",
    "MockProvider",
    "OllamaProvider",
    "OpenAIProvider",
    "Usage",
    "build_provider",
]
