"""Evaluation runner with SQLite caching, spending cap, parallelism, and run manifests."""

from __future__ import annotations

import hashlib
import json
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.progress import BarColumn, Progress, SpinnerColumn, TaskProgressColumn, TextColumn
from rich.table import Table

from rag_evals.config import (
    EnvSettings,
    PricesConfig,
    RunConfig,
    load_env,
    load_prices,
)
from rag_evals.corpus.chunk import chunk_documents
from rag_evals.corpus.fetch import load_corpus
from rag_evals.embed.local import build_embedder
from rag_evals.evals.judge import LLMJudge
from rag_evals.evals.metrics import (
    aggregate_generation_metrics,
    citation_precision_recall,
    numeric_exactness,
)
from rag_evals.evals.retrieval import aggregate_retrieval_metrics
from rag_evals.index.base import Retriever
from rag_evals.index.elastic import ElasticRetriever
from rag_evals.index.memory import MemoryRetriever
from rag_evals.llm import LLMCache, build_provider
from rag_evals.rag.pipeline import (
    format_sources,
    is_refusal,
    load_prompt_template,
    parse_citations,
)


def _get_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
        )
        return out.decode("utf-8").strip()
    except Exception:
        return "unknown"


def _file_hash(path: Path) -> str:
    if not path.exists():
        return "missing"
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def _index_cache_dir(config: RunConfig) -> Path:
    key_payload = json.dumps(
        {
            "chunking": config.chunking.model_dump(mode="json"),
            "embedding": config.embedding.model_dump(mode="json"),
        },
        sort_keys=True,
    )
    key_hash = hashlib.sha256(key_payload.encode("utf-8")).hexdigest()[:12]
    return Path(".index") / f"{config.chunking.strategy}_{config.chunking.chunk_size}_{key_hash}"


def build_or_load_retriever(
    config: RunConfig,
    env: EnvSettings,
    corpus_path: Path = Path("data/corpus/govuk_corpus.jsonl"),
    force_reindex: bool = False,
) -> Retriever:
    """Build or load the configured retrieval backend."""
    embedder = (
        build_embedder(config.embedding)
        if config.retrieval.mode in ("dense", "hybrid")
        else None
    )

    if config.retrieval.backend == "elastic":
        retriever = ElasticRetriever(
            embedder=embedder,
            es_url=env.elasticsearch_url,
            index_name=config.retrieval.es_index,
            mode=config.retrieval.mode,
            rrf_k=config.retrieval.rrf_k,
        )
        if force_reindex:
            docs = load_corpus(corpus_path)
            chunks = chunk_documents(
                docs,
                strategy=config.chunking.strategy,
                chunk_size=config.chunking.chunk_size,
                chunk_overlap=config.chunking.chunk_overlap,
            )
            retriever.index(chunks)
        return retriever

    mem = MemoryRetriever(
        embedder=embedder,
        mode=config.retrieval.mode,
        rrf_k=config.retrieval.rrf_k,
    )
    idx_dir = _index_cache_dir(config)
    if not force_reindex and (idx_dir / "chunks.jsonl").exists():
        mem.load(idx_dir)
    else:
        docs = load_corpus(corpus_path)
        chunks = chunk_documents(
            docs,
            strategy=config.chunking.strategy,
            chunk_size=config.chunking.chunk_size,
            chunk_overlap=config.chunking.chunk_overlap,
        )
        mem.index(chunks)
        mem.save(idx_dir)
    return mem


def load_eval_items(eval_path: Path, only_reviewed: bool = True) -> list[dict[str, Any]]:
    """Load evaluation items from JSONL, optionally filtering to reviewed items."""
    if not eval_path.exists():
        raise FileNotFoundError(f"Eval set not found: {eval_path}")
    items: list[dict[str, Any]] = []
    with eval_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if only_reviewed and item.get("review_status") != "reviewed":
                continue
            items.append(item)
    return items


def _breakdown_scores(items: list[dict[str, Any]], key: str) -> dict[str, dict[str, float]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for it in items:
        val = str(it.get(key, "unknown"))
        groups.setdefault(val, []).append(it)
    out: dict[str, dict[str, float]] = {}
    for val, group in sorted(groups.items()):
        gen = aggregate_generation_metrics(group)
        ret = aggregate_retrieval_metrics(group)
        out[val] = {**ret, **gen}
    return out


def run_evaluation(
    config: RunConfig,
    run_id: str | None = None,
    smoke: bool = False,
    max_cost: float = 5.0,
    max_workers: int = 4,
    corpus_path: Path = Path("data/corpus/govuk_corpus.jsonl"),
    eval_path: Path | None = None,
    results_dir: Path = Path("results"),
    cache_path: Path = Path(".cache/llm_cache.sqlite"),
    env: EnvSettings | None = None,
    prices: PricesConfig | None = None,
    retriever: Retriever | None = None,
    console: Console | None = None,
) -> Path:
    """Execute an evaluation run and write manifest.json, items.jsonl, and scores.json."""
    console = console or Console()
    env = env or load_env()
    prices = prices or load_prices()

    target_eval_path = eval_path or (
        Path("data/eval/smoke_set.jsonl") if smoke else Path("data/eval/eval_set.jsonl")
    )
    items = load_eval_items(target_eval_path, only_reviewed=not smoke)
    if not items:
        raise ValueError(f"No evaluation items loaded from {target_eval_path}")

    if retriever is None:
        retriever = build_or_load_retriever(config, env, corpus_path=corpus_path)

    cache = LLMCache(cache_path)
    generator = build_provider(
        config.generator.provider, config.generator.model, env=env, cache=cache
    )
    judge_provider = build_provider(
        config.judge.provider, config.judge.model, env=env, cache=cache
    )
    judge = LLMJudge(
        provider=judge_provider,
        temperature=config.judge.temperature,
        max_tokens=config.judge.max_tokens,
    )
    template = load_prompt_template(config.generator.prompt_template)

    resolved_run_id = run_id or (
        f"{config.run_name}_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}"
    )
    out_dir = results_dir / resolved_run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    spend_lock = threading.Lock()
    state = {"actual_spend_usd": 0.0, "stopped": False}

    def _eval_one(item: dict[str, Any]) -> dict[str, Any] | None:
        with spend_lock:
            if state["stopped"] or state["actual_spend_usd"] >= max_cost:
                state["stopped"] = True
                return None

        question = item["question"]
        ret_k = max(config.retrieval.top_k, 10)
        t0 = time.perf_counter()
        all_hits = retriever.search(question, k=ret_k)
        retrieval_ms = (time.perf_counter() - t0) * 1000.0

        ctx_hits = all_hits[: config.retrieval.top_k]
        prompt = template.format(sources=format_sources(ctx_hits), question=question)
        gen_comp = generator.generate(
            [{"role": "user", "content": prompt}],
            temperature=config.generator.temperature,
            max_tokens=config.generator.max_tokens,
        )
        cited_indices, cited_doc_ids = parse_citations(gen_comp.text, ctx_hits)
        refused = is_refusal(gen_comp.text)

        corr = judge.judge_correctness(
            question=question,
            reference_answer=item["reference_answer"],
            candidate_answer=gen_comp.text,
            item_type=item.get("type", "factual"),
        )
        faith = judge.judge_faithfulness(
            question=question,
            candidate_answer=gen_comp.text,
            hits=ctx_hits,
        )

        gen_cost = prices.estimate_cost(
            config.generator.provider,
            config.generator.model,
            gen_comp.usage.input_tokens,
            gen_comp.usage.output_tokens,
        )
        corr_cost = prices.estimate_cost(
            config.judge.provider,
            config.judge.model,
            corr.completion.usage.input_tokens,
            corr.completion.usage.output_tokens,
        )
        faith_cost = prices.estimate_cost(
            config.judge.provider,
            config.judge.model,
            faith.completion.usage.input_tokens,
            faith.completion.usage.output_tokens,
        )
        estimated_cost = gen_cost + corr_cost + faith_cost
        actual_cost = (
            (0.0 if gen_comp.cached else gen_cost)
            + (0.0 if corr.completion.cached else corr_cost)
            + (0.0 if faith.completion.cached else faith_cost)
        )

        with spend_lock:
            state["actual_spend_usd"] += actual_cost
            if state["actual_spend_usd"] >= max_cost:
                state["stopped"] = True

        cit_prec, cit_rec = citation_precision_recall(
            cited_doc_ids, item.get("gold_doc_ids", [])
        )
        num_exact = (
            numeric_exactness(item["reference_answer"], gen_comp.text)
            if item.get("type") == "numeric"
            else 1.0
        )

        total_in = (
            gen_comp.usage.input_tokens
            + corr.completion.usage.input_tokens
            + faith.completion.usage.input_tokens
        )
        total_out = (
            gen_comp.usage.output_tokens
            + corr.completion.usage.output_tokens
            + faith.completion.usage.output_tokens
        )

        return {
            "id": item["id"],
            "question": question,
            "reference_answer": item["reference_answer"],
            "gold_doc_ids": item.get("gold_doc_ids", []),
            "type": item.get("type", "factual"),
            "difficulty": item.get("difficulty", "medium"),
            "retrieved_doc_ids": [h.doc_id for h in all_hits],
            "retrieved_chunk_ids": [h.chunk_id for h in ctx_hits],
            "answer": gen_comp.text,
            "cited_indices": cited_indices,
            "cited_doc_ids": cited_doc_ids,
            "refused": refused,
            "correctness_label": corr.label,
            "correctness_reason": corr.reason,
            "faithfulness_score": faith.score,
            "faithfulness_claims": [c.model_dump() for c in faith.claims],
            "citation_precision": cit_prec,
            "citation_recall": cit_rec,
            "numeric_exactness": num_exact,
            "retrieval_latency_ms": round(retrieval_ms, 2),
            "generation_latency_ms": round(gen_comp.latency_ms, 2),
            "input_tokens": total_in,
            "output_tokens": total_out,
            "cost_usd": round(estimated_cost, 6),
            "actual_spend_usd": round(actual_cost, 6),
            "cached": gen_comp.cached and corr.completion.cached and faith.completion.cached,
        }

    evaluated: list[dict[str, Any]] = []
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    ) as progress:
        task = progress.add_task(f"Evaluating {resolved_run_id}", total=len(items))
        if max_workers <= 1:
            for item in items:
                res = _eval_one(item)
                if res is not None:
                    evaluated.append(res)
                progress.advance(task)
                if state["stopped"]:
                    break
        else:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futures = [pool.submit(_eval_one, it) for it in items]
                for fut in as_completed(futures):
                    res = fut.result()
                    if res is not None:
                        evaluated.append(res)
                    progress.advance(task)

    evaluated.sort(key=lambda r: r["id"])

    items_file = out_dir / "items.jsonl"
    with items_file.open("w", encoding="utf-8") as f:
        for row in evaluated:
            f.write(json.dumps(row) + "\n")

    ret_metrics = aggregate_retrieval_metrics(evaluated)
    gen_metrics = aggregate_generation_metrics(evaluated)
    scores = {
        "run_id": resolved_run_id,
        "run_name": config.run_name,
        "overall": {**ret_metrics, **gen_metrics},
        "by_type": _breakdown_scores(evaluated, "type"),
        "by_difficulty": _breakdown_scores(evaluated, "difficulty"),
    }
    (out_dir / "scores.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")

    manifest = {
        "run_id": resolved_run_id,
        "config": config.model_dump(mode="json"),
        "config_hash": config.config_hash(),
        "git_commit": _get_git_commit(),
        "model_ids": {
            "embedding": config.embedding.model,
            "generator": f"{config.generator.provider}/{config.generator.model}",
            "judge": f"{config.judge.provider}/{config.judge.model}",
        },
        "eval_set_path": str(target_eval_path),
        "eval_set_hash": _file_hash(target_eval_path),
        "date": datetime.now(UTC).isoformat(),
        "num_items_total": len(items),
        "num_items_evaluated": len(evaluated),
        "total_input_tokens": int(gen_metrics.get("total_input_tokens", 0)),
        "total_output_tokens": int(gen_metrics.get("total_output_tokens", 0)),
        "estimated_cost_usd": gen_metrics.get("total_cost_usd", 0.0),
        "actual_spend_usd": round(state["actual_spend_usd"], 6),
        "max_cost_usd": max_cost,
        "stopped_due_to_cost_cap": state["stopped"],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    table = Table(title=f"Run Summary: {resolved_run_id}")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right", style="green")
    for k, v in scores["overall"].items():
        table.add_row(k, str(v))
    console.print(table)

    return out_dir
