"""Fetch the public GOV.UK small-business guidance corpus."""

from __future__ import annotations

from pathlib import Path

from rag_evals.corpus.fetch import fetch_govuk_corpus

if __name__ == "__main__":
    out = Path("data/corpus/govuk_corpus.jsonl")
    docs = fetch_govuk_corpus(output_path=out)
    print(f"Fetched {len(docs)} documents to {out}")
