"""Evaluation framework exports."""

from rag_evals.evals.agreement import cohens_kappa, evaluate_judge_agreement
from rag_evals.evals.judge import LLMJudge
from rag_evals.evals.metrics import (
    aggregate_generation_metrics,
    citation_precision_recall,
    numeric_exactness,
)
from rag_evals.evals.report import check_gate, compare_runs, write_report
from rag_evals.evals.retrieval import (
    aggregate_retrieval_metrics,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
)
from rag_evals.evals.runner import run_evaluation

__all__ = [
    "LLMJudge",
    "aggregate_generation_metrics",
    "aggregate_retrieval_metrics",
    "check_gate",
    "citation_precision_recall",
    "cohens_kappa",
    "compare_runs",
    "evaluate_judge_agreement",
    "ndcg_at_k",
    "numeric_exactness",
    "recall_at_k",
    "reciprocal_rank",
    "run_evaluation",
    "write_report",
]
