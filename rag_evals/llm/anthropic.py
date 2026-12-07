"""Anthropic LLM provider."""

from __future__ import annotations

import time
from typing import Any

from rag_evals.llm.base import Completion, LLMProvider, Usage
from rag_evals.llm.cache import LLMCache


class AnthropicProvider(LLMProvider):
    """Anthropic Messages API provider."""

    provider_name = "anthropic"

    def __init__(self, model: str, api_key: str, cache: LLMCache | None = None) -> None:
        super().__init__(model=model, cache=cache)
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY is not set.")
        try:
            import anthropic
        except ImportError as exc:
            raise ImportError(
                "anthropic package is required. Install with: pip install -e '.[providers]'"
            ) from exc
        self._client = anthropic.Anthropic(api_key=api_key)

    def _call_api(self, messages: list[dict[str, str]], **params: Any) -> Completion:
        system_parts = [m["content"] for m in messages if m.get("role") == "system"]
        chat_msgs = [
            {"role": m["role"], "content": m["content"]}
            for m in messages
            if m.get("role") != "system"
        ]
        max_tokens = int(params.get("max_tokens", 512))
        temperature = float(params.get("temperature", 0.0))

        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": chat_msgs,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if system_parts:
            kwargs["system"] = "\n\n".join(system_parts)

        t0 = time.perf_counter()
        resp = self._client.messages.create(**kwargs)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        text = "".join(
            block.text for block in resp.content if getattr(block, "type", "") == "text"
        )
        usage = Usage(
            input_tokens=int(getattr(resp.usage, "input_tokens", 0)),
            output_tokens=int(getattr(resp.usage, "output_tokens", 0)),
        )
        return Completion(
            text=text.strip(),
            usage=usage,
            latency_ms=latency_ms,
            provider=self.provider_name,
            model=self.model,
            cached=False,
        )
