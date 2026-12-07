# rag-evals-lab

A retrieval-augmented generation (RAG) pipeline with an evaluation framework that measures retrieval and generation separately, validates an LLM judge against human labels, compares configurations on quality, cost, and latency, and enforces regression gates.

## Results

The full experiment suite requires a fetched GOV.UK corpus, reviewed evaluation items, and provider API keys in `.env`. All curated experiment runs are currently **not run yet**.

| Run | Chunking | Retrieval | top-k | Generator | Correctness % | Faithfulness | Recall@5 | Cost (USD) |
|---|---|---|---|---|---|---|---|---|
| `baseline` | 800 / 100 | dense (memory) | 5 | Anthropic (Model A) | not run yet | not run yet | not run yet | not run yet |
| `small-chunks` | 300 / 50 | dense (memory) | 5 | Anthropic (Model A) | not run yet | not run yet | not run yet | not run yet |
| `bm25` | 800 / 100 | BM25 (memory) | 5 | Anthropic (Model A) | not run yet | not run yet | not run yet | not run yet |
| `hybrid` | 800 / 100 | hybrid RRF (memory) | 5 | Anthropic (Model A) | not run yet | not run yet | not run yet | not run yet |
| `hybrid-k10` | 800 / 100 | hybrid RRF (memory) | 10 | Anthropic (Model A) | not run yet | not run yet | not run yet | not run yet |
| `hybrid-es` | 800 / 100 | hybrid RRF (Elasticsearch) | 5 | Anthropic (Model A) | not run yet | not run yet | not run yet | not run yet |
| `model-b` | 800 / 100 | hybrid RRF (memory) | 5 | OpenAI (Model B) | not run yet | not run yet | not run yet | not run yet |
| `small-model` | 800 / 100 | hybrid RRF (memory) | 5 | Small / local model | not run yet | not run yet | not run yet | not run yet |
| `prompt-v2` | 800 / 100 | hybrid RRF (memory) | 5 | Anthropic (Model A), v2 | not run yet | not run yet | not run yet | not run yet |

## Key Findings

- Curated runs have not been executed yet; findings will be populated from `results/<run_id>/scores.json` after the full evaluation suite is run.

## Quickstart

Setup from clone to a first smoke run without Docker:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
```

1. Fetch the public GOV.UK small-business corpus (Open Government Licence v3.0):

```bash
rag-evals fetch
```

2. Run a zero-cost smoke check using the `mock` provider (or install `.[embeddings,providers]` and add API keys to `.env` for real models):

```bash
rag-evals run --config configs/mock-smoke.yaml --smoke --run-id smoke-mock
rag-evals report --run smoke-mock
```

3. Run the full test suite and linter:

```bash
ruff check .
pytest
```

### Optional: Elasticsearch 8.x Backend

To run `configs/hybrid-es.yaml` against Elasticsearch:

```bash
pip install -e ".[embeddings,providers,elastic]"
docker compose up -d
rag-evals index --config configs/hybrid-es.yaml
rag-evals run --config configs/hybrid-es.yaml --run-id hybrid-es
```

## How the Evaluation Works

### Metrics

- **Retrieval (no LLM):** `Recall@k`, `MRR`, and `nDCG@k` for `k = 3, 5, 10`, excluding `unanswerable` items.
- **Correctness:** An LLM judge compares the candidate answer against the reference answer (`correct`, `partially_correct`, `incorrect`) using a written rubric. Both strict `% correct` and weighted (`partially_correct = 0.5`) scores are reported.
- **Faithfulness:** An LLM judge splits the candidate answer into atomic claims and checks each against the retrieved sources (`supported claims / total claims`).
- **Citation precision / recall:** Rule-based comparison of cited `[1]`, `[2]` document IDs against `gold_doc_ids`.
- **Refusal accuracy:** Measures correct refusals on `unanswerable` items and false refusals on answerable items.
- **Numeric exactness:** Rule-based check of numbers, percentages, and currency amounts on `numeric` items.
- **Operations:** Retrieval and generation p50/p95 latency, token counts, and estimated cost from `configs/prices.yaml`. Every run enforces `--max-cost` (default USD 5.00) and caches LLM calls in `.cache/llm_cache.sqlite`.

### Judge Rubric and Cross-Provider Setup

By default, each experiment config pairs a generator from one provider with a judge from a different provider (for example, an Anthropic generator with an OpenAI judge) to reduce self-preference bias. Rubrics live in `rag_evals/evals/judge.py`.

### Judge-vs-Human Agreement

Run the interactive terminal labelling tool on 30 items and compute `% agreement` and Cohen's kappa:

```bash
rag-evals label --run <run_id> --limit 30
```

Human labels are stored in `data/eval/human_labels.jsonl`. If Cohen's kappa is below `0.6`, revise the rubric in `rag_evals/evals/judge.py` and re-evaluate. Agreement numbers: **not run yet**.

## Regression Gate

Compare two runs or fail CI when quality drops beyond `configs/gate.yaml`:

```bash
rag-evals compare baseline prompt-v2
rag-evals gate --run prompt-v2 --baseline baseline
```

## Using Your Own Documents and Questions

1. Replace `data/corpus/govuk_corpus.jsonl` with your own JSONL file containing `doc_id`, `title`, `url`, `fetched_at`, and `text`.
2. Draft questions with `python scripts/draft_eval_set.py` and review them in `data/eval/eval_set.jsonl`, setting `"review_status": "reviewed"`.
3. Create or edit a YAML config in `configs/` and run `rag-evals run --config <your-config.yaml>`.

## Limitations

- **Small eval set:** 80–100 items is enough to catch major regressions and compare retrieval modes, not to detect small statistical differences.
- **Judge bias:** Even with a separate provider, LLM judges can prefer verbose answers or miss subtle domain errors; human calibration via `rag-evals label` is required.
- **Single corpus domain:** Results on UK small-business guidance may not transfer directly to code, medical, or multi-lingual corpora.

## Licences

- **Data:** Public sector information from GOV.UK licensed under the [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/). See `data/README.md`.
- **Code:** MIT License. See [LICENSE](LICENSE).
