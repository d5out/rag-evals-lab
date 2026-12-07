"""Terminal human-labelling script (wrapper around `rag-evals label`)."""

from __future__ import annotations

import typer

from rag_evals.cli import label

if __name__ == "__main__":
    typer.run(label)
