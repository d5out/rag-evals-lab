"""Ollama local open-weight LLM provider."""

from __future__ import annotations

import time
from typing import Any

import httpx

from rag_evals.llm.base import Completion, LLMProvider, Usage
from rag_evals.llm.cache import LLMCache


class OllamaProvider(LLMProvider):
    """Ollama HTTP chat API provider."""

    provider_name = "ollama"

    def __init__(
        self,
        model: str,
        host: str = "http://localhost:11434",
        cache: LLMCache | None = None,
        timeout: float = 120.0,
    ) -> None:
        super().__init__(model=model, cache=cache)
        self.host = host.rstrip("/")
        self.timeout = timeout

    def _call_api(self, messages: list[dict[str, str]], **params: Any) -> Completion:
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": float(params.get("temperature", 0.0)),
                "num_predict": int(params.get("max_tokens", 512)),
            },
        }
        t0 = time.perf_counter()
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(f"{self.host}/api/chat", json=payload)
            resp.raise_for_status()
            data = resp.json()
        latency_ms = (time.perf_counter() - t0) * 1000.0

        text = (data.get("message") or {}).get("content", "")
        usage = Usage(
            input_tokens=int(data.get("prompt_eval_count", 0)),
            output_tokens=int(data.get("eval_count", 0)),
        )
        return Completion(
            text=text.strip(),
            usage=usage,
            latency_ms=latency_ms,
            provider=self.provider_name,
            model=self.model,
            cached=False,
        )
