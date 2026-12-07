# Video Walkthrough Running Order (10–15 Minutes)

1. **The problem (1–2 min):**
   Show why evaluating a RAG system requires measuring retrieval (`Recall@k`, `MRR`, `nDCG@k`) separately from generation (correctness, faithfulness, citations, refusal accuracy), and why unanswerable questions matter.

2. **The corpus and the eval set (2 min):**
   Walk through `scripts/fetch_corpus.py`, `data/README.md` (OGL v3.0 attribution), and `data/eval/smoke_set.jsonl` / `data/eval/eval_set.jsonl` showing the four question types (`factual`, `multi_hop`, `numeric`, `unanswerable`).

3. **A live run of the smoke set (2 min):**
   Run:
   ```bash
   rag-evals run --config configs/hybrid.yaml --smoke --run-id demo-smoke
   rag-evals report --run demo-smoke
   ```
   Show the `rich` progress bar, summary table, `manifest.json`, and SQLite caching on a repeat run (`$0.00` actual spend).

4. **Retrieval comparison, including Elasticsearch hybrid (2–3 min):**
   Compare `baseline` (dense), `bm25`, `hybrid` (RRF in memory), `hybrid-k10`, and `hybrid-es` (Elasticsearch 8.x via `docker-compose.yml`).

5. **The judge and its agreement check (2 min):**
   Show the rubrics in `rag_evals/evals/judge.py`, cross-provider generator/judge pairing in `configs/`, and `rag-evals label` computing `% agreement` and Cohen's kappa against `data/eval/human_labels.jsonl`.

6. **Cost vs quality chart (1–2 min):**
   Open `results/<run_id>/report.html` in a browser to show the per-run metric bar chart, the cost-vs-correctness scatter plot, and the filterable per-item table.

7. **Catching a regression with `prompt-v2` and `gate` (2 min):**
   Run:
   ```bash
   rag-evals compare baseline prompt-v2
   rag-evals gate --run prompt-v2 --baseline baseline
   ```
   Show `gate` exiting with code `1` when quality drops beyond `configs/gate.yaml`.
