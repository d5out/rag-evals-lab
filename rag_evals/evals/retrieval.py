"""Retrieval evaluation metrics: Recall@k, MRR, and nDCG@k."""

from __future__ import annotations

import math


def _dedup_doc_ids(retrieved_doc_ids: list[str]) -> list[str]:
    """Deduplicate doc IDs while preserving first-seen rank order."""
    seen: set[str] = set()
    ordered: list[str] = []
    for doc_id in retrieved_doc_ids:
        if doc_id not in seen:
            seen.add(doc_id)
            ordered.append(doc_id)
    return ordered


def recall_at_k(retrieved_doc_ids: list[str], gold_doc_ids: list[str], k: int) -> float:
    """Fraction of gold documents present in the top-k unique retrieved documents."""
    if not gold_doc_ids:
        return 0.0
    top_k = set(_dedup_doc_ids(retrieved_doc_ids)[:k])
    gold = set(gold_doc_ids)
    return len(top_k & gold) / len(gold)


def reciprocal_rank(retrieved_doc_ids: list[str], gold_doc_ids: list[str]) -> float:
    """Reciprocal rank of the first relevant document in retrieved_doc_ids."""
    if not gold_doc_ids:
        return 0.0
    gold = set(gold_doc_ids)
    for rank, doc_id in enumerate(_dedup_doc_ids(retrieved_doc_ids), start=1):
        if doc_id in gold:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_doc_ids: list[str], gold_doc_ids: list[str], k: int) -> float:
    """Binary-relevance nDCG@k over unique retrieved document IDs."""
    if not gold_doc_ids:
        return 0.0
    gold = set(gold_doc_ids)
    top_k = _dedup_doc_ids(retrieved_doc_ids)[:k]

    dcg = 0.0
    for idx, doc_id in enumerate(top_k, start=1):
        if doc_id in gold:
            dcg += 1.0 / math.log2(idx + 1)

    ideal_hits = min(len(gold), k)
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0.0 else 0.0


def aggregate_retrieval_metrics(
    items: list[dict],
    ks: tuple[int, ...] = (3, 5, 10),
) -> dict[str, float]:
    """Compute mean Recall@k, MRR, and nDCG@k across answerable items."""
    answerable = [it for it in items if it.get("type") != "unanswerable" and it.get("gold_doc_ids")]
    if not answerable:
        out: dict[str, float] = {"mrr": 0.0}
        for k in ks:
            out[f"recall@{k}"] = 0.0
            out[f"ndcg@{k}"] = 0.0
        return out

    n = len(answerable)
    mrr_sum = sum(
        reciprocal_rank(it["retrieved_doc_ids"], it["gold_doc_ids"]) for it in answerable
    )
    metrics: dict[str, float] = {"mrr": round(mrr_sum / n, 4)}
    for k in ks:
        rec_sum = sum(
            recall_at_k(it["retrieved_doc_ids"], it["gold_doc_ids"], k) for it in answerable
        )
        ndcg_sum = sum(
            ndcg_at_k(it["retrieved_doc_ids"], it["gold_doc_ids"], k) for it in answerable
        )
        metrics[f"recall@{k}"] = round(rec_sum / n, 4)
        metrics[f"ndcg@{k}"] = round(ndcg_sum / n, 4)
    return metrics
