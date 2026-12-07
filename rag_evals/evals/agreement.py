"""Judge-vs-human agreement calculation (% agreement and Cohen's kappa)."""

from __future__ import annotations

import json
from pathlib import Path


def cohens_kappa(labels_a: list[str], labels_b: list[str]) -> tuple[float, float]:
    """Return (percent_agreement, cohens_kappa) for two aligned label lists."""
    if len(labels_a) != len(labels_b):
        raise ValueError("Label lists must have the same length")
    n = len(labels_a)
    if n == 0:
        return 0.0, 0.0

    matches = sum(1 for a, b in zip(labels_a, labels_b, strict=True) if a == b)
    p_o = matches / n

    categories = sorted(set(labels_a) | set(labels_b))
    p_e = 0.0
    for cat in categories:
        count_a = sum(1 for a in labels_a if a == cat)
        count_b = sum(1 for b in labels_b if b == cat)
        p_e += (count_a / n) * (count_b / n)

    kappa = (1.0 if p_o == 1.0 else 0.0) if p_e >= 1.0 else (p_o - p_e) / (1.0 - p_e)

    return round(p_o * 100.0, 2), round(kappa, 4)


def evaluate_judge_agreement(
    items_path: Path,
    human_labels_path: Path = Path("data/eval/human_labels.jsonl"),
) -> dict[str, float | int]:
    """Compare judge correctness labels in items.jsonl against human_labels.jsonl."""
    judge_by_id: dict[str, str] = {}
    with items_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                judge_by_id[row["id"]] = row["correctness_label"]

    human_by_id: dict[str, str] = {}
    with human_labels_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                human_by_id[row["id"]] = row["human_label"]

    common_ids = sorted(set(judge_by_id) & set(human_by_id))
    labels_judge = [judge_by_id[qid] for qid in common_ids]
    labels_human = [human_by_id[qid] for qid in common_ids]
    pct_agree, kappa = cohens_kappa(labels_judge, labels_human)
    return {
        "n_paired": len(common_ids),
        "percent_agreement": pct_agree,
        "cohens_kappa": kappa,
    }
