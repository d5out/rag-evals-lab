"""OpenAI LLM provider."""

from __future__ import annotations

import time
from typing import Any

from rag_evals.llm.base import Completion, LLMProvider, Usage
from rag_evals.llm.cache import LLMCache


class OpenAIProvider(LLMProvider):
    """OpenAI Chat Completions API provider."""

    provider_name = "openai"

    def __init__(self, model: str, api_key: str, cache: LLMCache | None = None) -> None:
        super().__init__(model=model, cache=cache)
        if not api_key:
            raise ValueError("OPENAI_API_KEY is not set.")
        try:
            import openai
        except ImportError as exc:
            raise ImportError(
                "openai package is required. Install with: pip install -e '.[providers]'"
            ) from exc
        self._client = openai.OpenAI(api_key=api_key)

    def _call_api(self, messages: list[dict[str, str]], **params: Any) -> Completion:
        max_tokens = int(params.get("max_tokens", 512))
        temperature = float(params.get("temperature", 0.0))

        t0 = time.perf_counter()
        resp = self._client.chat.completions.create(
            model=self.model,
            messages=messages,  # type: ignore[arg-type]
            max_tokens=max_tokens,
            temperature=temperature,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        text = resp.choices[0].message.content or ""
        raw_usage = resp.usage
        usage = Usage(
            input_tokens=int(getattr(raw_usage, "prompt_tokens", 0) if raw_usage else 0),
            output_tokens=int(getattr(raw_usage, "completion_tokens", 0) if raw_usage else 0),
        )
        return Completion(
            text=text.strip(),
            usage=usage,
            latency_ms=latency_ms,
            provider=self.provider_name,
            model=self.model,
            cached=False,
        )
