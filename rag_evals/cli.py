"""Typer CLI for rag-evals-lab."""

from __future__ import annotations

import json
from pathlib import Path

import typer
from rich.console import Console
from rich.panel import Panel

from rag_evals.config import load_env, load_gate_config, load_run_config
from rag_evals.corpus.fetch import fetch_govuk_corpus
from rag_evals.evals.agreement import evaluate_judge_agreement
from rag_evals.evals.report import check_gate, compare_runs, write_report
from rag_evals.evals.runner import build_or_load_retriever, run_evaluation

app = typer.Typer(
    name="rag-evals",
    help="RAG pipeline with evaluation framework, LLM-as-judge validation, and regression gating.",
    no_args_is_help=True,
)
console = Console()


@app.command()
def fetch(
    output: Path = typer.Option(
        Path("data/corpus/govuk_corpus.jsonl"),
        "--output",
        "-o",
        help="Output JSONL path for fetched GOV.UK pages.",
    ),
    rate_limit: float = typer.Option(
        0.5, "--rate-limit", help="Seconds to sleep between requests."
    ),
) -> None:
    """Fetch public UK business guidance pages from the GOV.UK Content API."""
    console.print(f"[cyan]Fetching GOV.UK corpus to {output}...[/cyan]")
    docs = fetch_govuk_corpus(output_path=output, rate_limit_seconds=rate_limit)
    console.print(f"[green]Fetched {len(docs)} documents.[/green]")


@app.command()
def index(
    config: Path = typer.Option(..., "--config", "-c", help="Path to YAML run config."),
    corpus: Path = typer.Option(
        Path("data/corpus/govuk_corpus.jsonl"),
        "--corpus",
        help="Path to corpus JSONL.",
    ),
) -> None:
    """Chunk and index the corpus according to the given config."""
    run_cfg = load_run_config(config)
    env = load_env()
    console.print(
        f"[cyan]Indexing {corpus} using backend={run_cfg.retrieval.backend}, mode={run_cfg.retrieval.mode}...[/cyan]"
    )
    build_or_load_retriever(run_cfg, env, corpus_path=corpus, force_reindex=True)
    console.print("[green]Index built successfully.[/green]")


@app.command()
def run(
    config: Path = typer.Option(..., "--config", "-c", help="Path to YAML run config."),
    smoke: bool = typer.Option(False, "--smoke", help="Run on the 10-item smoke_set.jsonl."),
    max_cost: float = typer.Option(5.0, "--max-cost", help="Spending cap in USD."),
    run_id: str | None = typer.Option(None, "--run-id", help="Explicit run ID folder name."),
    workers: int = typer.Option(4, "--workers", help="Number of parallel evaluation workers."),
    corpus: Path = typer.Option(
        Path("data/corpus/govuk_corpus.jsonl"),
        "--corpus",
        help="Path to corpus JSONL.",
    ),
    results_dir: Path = typer.Option(Path("results"), "--results-dir", help="Results directory."),
) -> None:
    """Run an evaluation configuration over the eval set (or smoke set)."""
    run_cfg = load_run_config(config)
    out_dir = run_evaluation(
        config=run_cfg,
        run_id=run_id,
        smoke=smoke,
        max_cost=max_cost,
        max_workers=workers,
        corpus_path=corpus,
        results_dir=results_dir,
        console=console,
    )
    console.print(f"[green]Run complete. Artifacts saved to {out_dir}[/green]")


@app.command()
def report(
    run_id: str = typer.Option(..., "--run", "-r", help="Run ID under results/."),
    results_dir: Path = typer.Option(Path("results"), "--results-dir", help="Results directory."),
) -> None:
    """Generate summary.md and report.html for a completed run."""
    run_dir = results_dir / run_id
    if not run_dir.exists():
        console.print(f"[red]Run directory not found: {run_dir}[/red]")
        raise typer.Exit(code=1)
    md_path, html_path = write_report(run_dir, results_dir=results_dir)
    console.print(f"[green]Wrote {md_path} and {html_path}[/green]")


@app.command()
def compare(
    run_id_a: str = typer.Argument(..., help="Baseline run ID."),
    run_id_b: str = typer.Argument(..., help="Candidate run ID."),
    results_dir: Path = typer.Option(Path("results"), "--results-dir", help="Results directory."),
) -> None:
    """Compare two evaluation runs side-by-side."""
    dir_a = results_dir / run_id_a
    dir_b = results_dir / run_id_b
    if not dir_a.exists() or not dir_b.exists():
        console.print("[red]One or both run directories do not exist.[/red]")
        raise typer.Exit(code=1)
    compare_runs(dir_a, dir_b, console=console)


@app.command()
def gate(
    run_id: str = typer.Option(..., "--run", "-r", help="Candidate run ID."),
    baseline: str = typer.Option(..., "--baseline", "-b", help="Baseline run ID."),
    gate_config: Path = typer.Option(
        Path("configs/gate.yaml"), "--gate-config", help="Gate thresholds YAML."
    ),
    results_dir: Path = typer.Option(Path("results"), "--results-dir", help="Results directory."),
) -> None:
    """Exit 1 if any metric drops beyond configured thresholds vs baseline."""
    cand_dir = results_dir / run_id
    base_dir = results_dir / baseline
    if not cand_dir.exists() or not base_dir.exists():
        console.print("[red]Candidate or baseline run directory not found.[/red]")
        raise typer.Exit(code=1)

    cfg = load_gate_config(gate_config)
    passed, failures = check_gate(cand_dir, base_dir, gate_config=cfg)
    if passed:
        console.print(f"[green]GATE PASSED: {run_id} meets thresholds vs {baseline}.[/green]")
        return

    console.print(f"[red]GATE FAILED: {run_id} regressed vs {baseline}:[/red]")
    for msg in failures:
        console.print(f"  - {msg}")
    raise typer.Exit(code=1)


@app.command()
def label(
    items_path: Path = typer.Option(
        Path("data/eval/eval_set.jsonl"),
        "--eval-set",
        help="Path to eval set or run items.jsonl to label.",
    ),
    output: Path = typer.Option(
        Path("data/eval/human_labels.jsonl"),
        "--output",
        "-o",
        help="Output path for human labels.",
    ),
    limit: int = typer.Option(30, "--limit", "-n", help="Number of items to label."),
    run_id: str | None = typer.Option(
        None, "--run", "-r", help="Optional run ID to compute judge-vs-human agreement after labelling."
    ),
    results_dir: Path = typer.Option(Path("results"), "--results-dir", help="Results directory."),
) -> None:
    """Interactive terminal tool for hand-labelling 30 items for correctness."""
    if run_id is not None:
        run_items = results_dir / run_id / "items.jsonl"
        if run_items.exists():
            items_path = run_items

    if not items_path.exists():
        console.print(f"[red]Items file not found: {items_path}[/red]")
        raise typer.Exit(code=1)

    existing: dict[str, dict] = {}
    if output.exists():
        with output.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    existing[row["id"]] = row

    rows: list[dict] = []
    with items_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))

    label_map = {"c": "correct", "p": "partially_correct", "i": "incorrect"}
    labeled_count = len(existing)

    for row in rows:
        if labeled_count >= limit:
            break
        qid = row["id"]
        if qid in existing:
            continue

        body = (
            f"[bold]ID:[/bold] {qid} ({row.get('type', '')}, {row.get('difficulty', '')})\n"
            f"[bold]Question:[/bold] {row['question']}\n\n"
            f"[bold]Reference:[/bold] {row['reference_answer']}\n\n"
            f"[bold]Model Answer:[/bold] {row.get('answer', '(no model answer in file)')}"
        )
        console.print(Panel(body, title="Human Correctness Labelling"))
        choice = typer.prompt("Label [c=correct / p=partially_correct / i=incorrect / q=quit]").strip().lower()
        if choice == "q":
            break
        if choice not in label_map:
            console.print("[yellow]Invalid choice; skipping.[/yellow]")
            continue

        existing[qid] = {
            "id": qid,
            "question": row["question"],
            "human_label": label_map[choice],
        }
        labeled_count += 1

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as f:
        for item in sorted(existing.values(), key=lambda x: x["id"]):
            f.write(json.dumps(item) + "\n")
    console.print(f"[green]Saved {len(existing)} human labels to {output}.[/green]")

    if run_id is not None and (results_dir / run_id / "items.jsonl").exists():
        agreement = evaluate_judge_agreement(results_dir / run_id / "items.jsonl", output)
        console.print(
            f"[cyan]Judge agreement (n={agreement['n_paired']}): "
            f"{agreement['percent_agreement']}% agreement, "
            f"Cohen's kappa = {agreement['cohens_kappa']}[/cyan]"
        )


if __name__ == "__main__":
    app()
