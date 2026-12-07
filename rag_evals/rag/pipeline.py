"""RAG pipeline: retrieve chunks, format numbered sources, generate answer, parse citations."""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from rag_evals.index.base import Hit, Retriever
from rag_evals.llm.base import Completion, LLMProvider

REFUSAL_PREFIX = "INSUFFICIENT_CONTEXT:"
_CITATION_GROUP_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")

_PROMPTS_DIR = Path(__file__).parent / "prompts"


class RAGResult(BaseModel):
    """Output of a single RAG query."""

    question: str
    answer: str
    hits: list[Hit]
    cited_indices: list[int]
    cited_doc_ids: list[str]
    refused: bool
    retrieval_latency_ms: float
    generation_latency_ms: float
    completion: Completion


def load_prompt_template(template_name: str) -> str:
    """Load a versioned prompt template from rag_evals/rag/prompts/."""
    path = _PROMPTS_DIR / template_name
    if not path.exists():
        raise FileNotFoundError(f"Prompt template not found: {path}")
    return path.read_text(encoding="utf-8")


def format_sources(hits: list[Hit]) -> str:
    """Format retrieved hits as numbered source blocks."""
    blocks: list[str] = []
    for idx, hit in enumerate(hits, start=1):
        blocks.append(f"[{idx}] {hit.title} (doc_id={hit.doc_id})\n{hit.text}")
    return "\n\n".join(blocks)


def parse_citations(answer: str, hits: list[Hit]) -> tuple[list[int], list[str]]:
    """Extract 1-based citation indices from answer text and map them to unique doc_ids."""
    indices: list[int] = []
    seen_idx: set[int] = set()
    for match in _CITATION_GROUP_RE.finditer(answer):
        for raw_num in match.group(1).split(","):
            num = int(raw_num.strip())
            if 1 <= num <= len(hits) and num not in seen_idx:
                seen_idx.add(num)
                indices.append(num)

    doc_ids: list[str] = []
    seen_docs: set[str] = set()
    for num in indices:
        doc_id = hits[num - 1].doc_id
        if doc_id not in seen_docs:
            seen_docs.add(doc_id)
            doc_ids.append(doc_id)
    return indices, doc_ids


def is_refusal(answer: str) -> bool:
    """Return True if the answer uses the fixed refusal phrase."""
    stripped = answer.strip()
    return stripped.startswith(REFUSAL_PREFIX) or REFUSAL_PREFIX.lower() in stripped.lower()


class RAGPipeline:
    """End-to-end retrieve-then-generate pipeline."""

    def __init__(
        self,
        retriever: Retriever,
        generator: LLMProvider,
        prompt_template: str = "answer_v1.md",
        top_k: int = 5,
        generation_params: dict[str, Any] | None = None,
    ) -> None:
        self.retriever = retriever
        self.generator = generator
        self.template = load_prompt_template(prompt_template)
        self.top_k = top_k
        self.generation_params = generation_params or {"temperature": 0.0, "max_tokens": 512}

    def run(self, question: str) -> RAGResult:
        t0 = time.perf_counter()
        hits = self.retriever.search(question, k=self.top_k)
        retrieval_ms = (time.perf_counter() - t0) * 1000.0

        sources_text = format_sources(hits)
        prompt = self.template.format(sources=sources_text, question=question)
        messages = [{"role": "user", "content": prompt}]

        completion = self.generator.generate(messages, **self.generation_params)
        cited_indices, cited_doc_ids = parse_citations(completion.text, hits)

        return RAGResult(
            question=question,
            answer=completion.text,
            hits=hits,
            cited_indices=cited_indices,
            cited_doc_ids=cited_doc_ids,
            refused=is_refusal(completion.text),
            retrieval_latency_ms=retrieval_ms,
            generation_latency_ms=completion.latency_ms,
            completion=completion,
        )
