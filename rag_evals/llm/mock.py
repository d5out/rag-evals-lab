"""Deterministic mock LLM provider for offline tests and CI."""

from __future__ import annotations

import json
import re
from typing import Any

from rag_evals.llm.base import Completion, LLMProvider, Usage


class MockProvider(LLMProvider):
    """Rule-based mock provider for unit tests and zero-cost smoke runs."""

    provider_name = "mock"

    def _call_api(self, messages: list[dict[str, str]], **params: Any) -> Completion:
        user_msg = "\n".join(m.get("content", "") for m in messages if m.get("role") == "user")
        system_msg = "\n".join(m.get("content", "") for m in messages if m.get("role") == "system")
        combined = f"{system_msg}\n{user_msg}".lower()

        # Judge prompts: return strict JSON matching judge schema
        if "atomic factual claims" in combined or ('"claims"' in combined and '"supported"' in combined):
            text = json.dumps(
                {
                    "claims": [
                        {"claim": "Statement supported by provided source.", "supported": True}
                    ],
                    "reason": "Mock faithfulness check passed.",
                }
            )
        elif "partially_correct" in combined and "incorrect" in combined:
            text = json.dumps(
                {
                    "label": "correct",
                    "reason": "Mock correctness check matched reference.",
                }
            )
        elif "unanswerable" in combined or "unicorn" in combined or "mars" in combined:
            text = "INSUFFICIENT_CONTEXT: The provided sources do not contain enough information to answer this question."
        else:
            # Extract first sentence from source [1] if present
            match = re.search(r"\[1\][^\n]*\n([^\n]+)", user_msg)
            snippet = match.group(1).strip() if match else "Based on the provided guidance."
            text = f"{snippet} [1]"

        input_tokens = max(1, len(user_msg.split()) + len(system_msg.split()))
        output_tokens = max(1, len(text.split()))
        return Completion(
            text=text,
            usage=Usage(input_tokens=input_tokens, output_tokens=output_tokens),
            latency_ms=1.0,
            provider=self.provider_name,
            model=self.model,
            cached=False,
        )
