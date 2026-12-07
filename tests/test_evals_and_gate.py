"""Unit tests for retrieval/generation metrics, agreement, runner, reporting, and gate."""

from __future__ import annotations

import json
from pathlib import Path

from rag_evals.config import GateConfig, GateThresholds, PricesConfig, RunConfig
from rag_evals.corpus.fetch import Document
from rag_evals.evals.agreement import cohens_kappa
from rag_evals.evals.metrics import citation_precision_recall, numeric_exactness
from rag_evals.evals.report import check_gate, compare_runs, write_report
from rag_evals.evals.retrieval import ndcg_at_k, recall_at_k, reciprocal_rank
from rag_evals.evals.runner import run_evaluation


def test_retrieval_and_rule_metrics() -> None:
    retrieved = ["doc_002", "doc_001", "doc_001", "doc_003"]
    gold = ["doc_001", "doc_003"]
    assert recall_at_k(retrieved, gold, k=2) == 0.5
    assert recall_at_k(retrieved, gold, k=3) == 1.0
    assert reciprocal_rank(retrieved, gold) == 0.5
    assert 0.0 < ndcg_at_k(retrieved, gold, k=3) <= 1.0

    prec, rec = citation_precision_recall(["doc_001", "doc_009"], gold)
    assert prec == 0.5
    assert rec == 0.5
    assert numeric_exactness("Threshold is £90,000 in 12 months.", "It is £90,000 over 12 months.") == 1.0


def test_cohens_kappa() -> None:
    pct, kappa = cohens_kappa(
        ["correct", "correct", "incorrect", "partially_correct"],
        ["correct", "correct", "incorrect", "partially_correct"],
    )
    assert pct == 100.0
    assert kappa == 1.0


def test_end_to_end_runner_report_and_gate(tmp_path: Path) -> None:
    corpus_path = tmp_path / "corpus.jsonl"
    docs = [
        Document(
            doc_id="doc_001",
            title="VAT Registration",
            url="https://www.gov.uk/vat-registration",
            fetched_at="2026-12-07T00:00:00Z",
            text="You must register for VAT if turnover exceeds £90,000.",
        ),
        Document(
            doc_id="doc_002",
            title="PAYE",
            url="https://www.gov.uk/paye",
            fetched_at="2026-12-07T00:00:00Z",
            text="Register for PAYE before the first payday.",
        ),
    ]
    corpus_path.write_text("\n".join(d.model_dump_json() for d in docs) + "\n", encoding="utf-8")

    eval_path = tmp_path / "eval.jsonl"
    eval_items = [
        {
            "id": "q001",
            "question": "What is the VAT turnover threshold?",
            "reference_answer": "£90,000",
            "gold_doc_ids": ["doc_001"],
            "type": "numeric",
            "difficulty": "easy",
            "review_status": "reviewed",
        },
        {
            "id": "q002",
            "question": "What is the unanswerable parking permit fee on Mars?",
            "reference_answer": "INSUFFICIENT_CONTEXT",
            "gold_doc_ids": [],
            "type": "unanswerable",
            "difficulty": "medium",
            "review_status": "reviewed",
        },
    ]
    eval_path.write_text("\n".join(json.dumps(it) for it in eval_items) + "\n", encoding="utf-8")

    cfg = RunConfig.model_validate(
        {
            "run_name": "test-mock",
            "embedding": {"provider": "hash", "model": "hash-384"},
            "retrieval": {"backend": "memory", "mode": "hybrid", "top_k": 2},
            "generator": {"provider": "mock", "model": "mock-model"},
            "judge": {"provider": "mock", "model": "mock-model"},
        }
    )

    results_dir = tmp_path / "results"
    run_dir = run_evaluation(
        config=cfg,
        run_id="run-a",
        max_cost=5.0,
        max_workers=1,
        corpus_path=corpus_path,
        eval_path=eval_path,
        results_dir=results_dir,
        cache_path=tmp_path / "cache.sqlite",
        prices=PricesConfig(),
    )
    assert (run_dir / "manifest.json").exists()
    assert (run_dir / "items.jsonl").exists()
    assert (run_dir / "scores.json").exists()

    md_path, html_path = write_report(run_dir, results_dir=results_dir)
    assert md_path.exists()
    assert html_path.exists()
    assert "per-item results" in html_path.read_text(encoding="utf-8").lower()

    # Create a second run and verify compare + gate pass
    run_dir_b = run_evaluation(
        config=cfg,
        run_id="run-b",
        max_cost=5.0,
        max_workers=1,
        corpus_path=corpus_path,
        eval_path=eval_path,
        results_dir=results_dir,
        cache_path=tmp_path / "cache.sqlite",
        prices=PricesConfig(),
    )
    diff = compare_runs(run_dir, run_dir_b)
    assert diff["item_diffs"] == []

    passed, failures = check_gate(run_dir_b, run_dir, GateConfig(max_drop=GateThresholds()))
    assert passed
    assert failures == []

    # Simulate a regression in run-b scores and verify gate fails
    scores_b = json.loads((run_dir_b / "scores.json").read_text(encoding="utf-8"))
    scores_b["overall"]["correctness_pct"] = 0.0
    (run_dir_b / "scores.json").write_text(json.dumps(scores_b), encoding="utf-8")
    passed_after, failures_after = check_gate(run_dir_b, run_dir, GateConfig(max_drop=GateThresholds()))
    assert not passed_after
    assert len(failures_after) == 1
