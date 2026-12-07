"""Draft evaluation questions from corpus chunks using a configured LLM provider."""

from __future__ import annotations

import json
import random
from pathlib import Path

import typer

from rag_evals.config import load_env
from rag_evals.corpus.chunk import chunk_documents
from rag_evals.corpus.fetch import load_corpus
from rag_evals.llm import LLMCache, build_provider

DRAFT_PROMPT = """You are creating an evaluation item for a RAG benchmark on UK business guidance.

Given the document excerpt below (doc_id={doc_id}, title={title}), write ONE question of type "{q_type}" and difficulty "{difficulty}".
Types:
- factual: directly answered by this document.
- numeric: asks for a specific threshold, rate, deadline, or amount in this document.
- multi_hop: requires combining this document with another related UK business rule.
- unanswerable: a plausible UK business question that is NOT answered by the corpus.

Return ONLY valid JSON:
{{"question": "...", "reference_answer": "...", "type": "{q_type}", "difficulty": "{difficulty}"}}

Excerpt:
{text}
"""


def main(
    corpus: Path = Path("data/corpus/govuk_corpus.jsonl"),
    output: Path = Path("data/eval/eval_set.draft.jsonl"),
    provider: str = "openai",
    model: str = "gpt-4o-mini",
    count: int = 80,
    seed: int = 42,
) -> None:
    env = load_env()
    llm = build_provider(provider, model, env=env, cache=LLMCache())
    docs = load_corpus(corpus)
    chunks = chunk_documents(docs, strategy="fixed", chunk_size=800, chunk_overlap=100)

    rng = random.Random(seed)
    sampled = rng.sample(chunks, k=min(count, len(chunks)))
    type_cycle = (
        ["factual"] * 50 + ["multi_hop"] * 20 + ["numeric"] * 15 + ["unanswerable"] * 15
    )
    diff_cycle = ["easy", "medium", "hard"]

    output.parent.mkdir(parents=True, exist_ok=True)
    drafts: list[dict] = []
    for idx, chunk in enumerate(sampled, start=1):
        q_type = type_cycle[(idx - 1) % len(type_cycle)]
        difficulty = diff_cycle[(idx - 1) % len(diff_cycle)]
        prompt = DRAFT_PROMPT.format(
            doc_id=chunk.doc_id,
            title=chunk.title,
            q_type=q_type,
            difficulty=difficulty,
            text=chunk.text[:2500],
        )
        comp = llm.generate([{"role": "user", "content": prompt}], temperature=0.2, max_tokens=300)
        try:
            parsed = json.loads(comp.text.strip())
        except json.JSONDecodeError:
            continue
        drafts.append(
            {
                "id": f"q{idx:03d}",
                "question": parsed.get("question", ""),
                "reference_answer": parsed.get("reference_answer", ""),
                "gold_doc_ids": [] if q_type == "unanswerable" else [chunk.doc_id],
                "type": q_type,
                "difficulty": difficulty,
                "review_status": "draft",
            }
        )

    with output.open("w", encoding="utf-8") as f:
        for row in drafts:
            f.write(json.dumps(row) + "\n")
    print(f"Wrote {len(drafts)} draft items to {output}. Review and mark review_status='reviewed'.")


if __name__ == "__main__":
    typer.run(main)
