"""Generation and operational metrics: citations, refusal accuracy, numeric exactness, latency."""

from __future__ import annotations

import re

import numpy as np

_NUMBER_RE = re.compile(r"(?:£|\$|€)?\d+(?:,\d{3})*(?:\.\d+)?%?")


def extract_numbers(text: str) -> list[str]:
    """Extract normalized numeric tokens (amounts, percentages, years, thresholds)."""
    raw = _NUMBER_RE.findall(text)
    normalized: list[str] = []
    for tok in raw:
        cleaned = tok.replace(",", "")
        if cleaned not in normalized:
            normalized.append(cleaned)
    return normalized


def numeric_exactness(reference_answer: str, candidate_answer: str) -> float:
    """Fraction of key numbers in reference_answer that appear in candidate_answer."""
    ref_nums = extract_numbers(reference_answer)
    if not ref_nums:
        return 1.0
    cand_nums = set(extract_numbers(candidate_answer))
    hits = sum(1 for n in ref_nums if n in cand_nums)
    return round(hits / len(ref_nums), 4)


def citation_precision_recall(
    cited_doc_ids: list[str], gold_doc_ids: list[str]
) -> tuple[float, float]:
    """Compute doc-level citation precision and recall."""
    cited = set(cited_doc_ids)
    gold = set(gold_doc_ids)
    if not cited and not gold:
        return 1.0, 1.0
    if not cited:
        return 0.0, 0.0
    if not gold:
        return 0.0, 1.0
    tp = len(cited & gold)
    return round(tp / len(cited), 4), round(tp / len(gold), 4)


def percentile_ms(values: list[float], pct: float) -> float:
    """Compute percentile latency in milliseconds."""
    if not values:
        return 0.0
    return round(float(np.percentile(values, pct)), 2)


def aggregate_generation_metrics(items: list[dict]) -> dict[str, float]:
    """Aggregate generation, refusal, citation, numeric, and operational metrics."""
    n = len(items)
    if n == 0:
        return {}

    correct_strict = sum(1 for it in items if it.get("correctness_label") == "correct")
    correct_weighted = sum(
        1.0
        if it.get("correctness_label") == "correct"
        else (0.5 if it.get("correctness_label") == "partially_correct" else 0.0)
        for it in items
    )
    faith_scores = [float(it.get("faithfulness_score", 0.0)) for it in items]

    answerable = [it for it in items if it.get("type") != "unanswerable"]
    unanswerable = [it for it in items if it.get("type") == "unanswerable"]

    unans_refusal_rate = (
        sum(1 for it in unanswerable if it.get("refused")) / len(unanswerable) * 100.0
        if unanswerable
        else 100.0
    )
    false_refusal_rate = (
        sum(1 for it in answerable if it.get("refused")) / len(answerable) * 100.0
        if answerable
        else 0.0
    )
    # Combined refusal accuracy: correct refusal on unanswerable + non-refusal on answerable
    refusal_correct = sum(1 for it in unanswerable if it.get("refused")) + sum(
        1 for it in answerable if not it.get("refused")
    )
    refusal_accuracy_pct = refusal_correct / n * 100.0

    cit_prec_list = [float(it.get("citation_precision", 0.0)) for it in answerable]
    cit_rec_list = [float(it.get("citation_recall", 0.0)) for it in answerable]

    numeric_items = [it for it in items if it.get("type") == "numeric"]
    numeric_exact_pct = (
        sum(float(it.get("numeric_exactness", 0.0)) for it in numeric_items)
        / len(numeric_items)
        * 100.0
        if numeric_items
        else 0.0
    )

    ret_latencies = [float(it.get("retrieval_latency_ms", 0.0)) for it in items]
    gen_latencies = [float(it.get("generation_latency_ms", 0.0)) for it in items]

    total_input_tokens = sum(int(it.get("input_tokens", 0)) for it in items)
    total_output_tokens = sum(int(it.get("output_tokens", 0)) for it in items)
    total_cost_usd = sum(float(it.get("cost_usd", 0.0)) for it in items)

    return {
        "num_items": float(n),
        "correctness_pct": round(correct_strict / n * 100.0, 2),
        "correctness_weighted_pct": round(correct_weighted / n * 100.0, 2),
        "faithfulness": round(sum(faith_scores) / n, 4),
        "citation_precision": round(
            sum(cit_prec_list) / len(cit_prec_list), 4
        )
        if cit_prec_list
        else 0.0,
        "citation_recall": round(
            sum(cit_rec_list) / len(cit_rec_list), 4
        )
        if cit_rec_list
        else 0.0,
        "refusal_accuracy_pct": round(refusal_accuracy_pct, 2),
        "unanswerable_refusal_pct": round(unans_refusal_rate, 2),
        "false_refusal_pct": round(false_refusal_rate, 2),
        "numeric_exactness_pct": round(numeric_exact_pct, 2),
        "retrieval_latency_p50_ms": percentile_ms(ret_latencies, 50),
        "retrieval_latency_p95_ms": percentile_ms(ret_latencies, 95),
        "generation_latency_p50_ms": percentile_ms(gen_latencies, 50),
        "generation_latency_p95_ms": percentile_ms(gen_latencies, 95),
        "total_input_tokens": float(total_input_tokens),
        "total_output_tokens": float(total_output_tokens),
        "total_cost_usd": round(total_cost_usd, 6),
        "cost_per_query_usd": round(total_cost_usd / n, 6),
    }
