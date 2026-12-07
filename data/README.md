# Data Attribution and Structure

## Corpus (`data/corpus/`)

The corpus is fetched from the public [GOV.UK Content API](https://www.gov.uk/api/content) and covers UK government guidance on starting and running a small business (company formation, VAT, PAYE/payroll, self-assessment, invoicing, and business rates).

- **Licence:** Contains public sector information licensed under the [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).
- **Fetch date:** Run `rag-evals fetch` (or `python scripts/fetch_corpus.py`) to populate `data/corpus/govuk_corpus.jsonl` and record the current fetch timestamps in `fetched_at`.

## Evaluation Sets (`data/eval/`)

- `eval_set.jsonl`: 80–100 evaluation questions (`factual`, `multi_hop`, `numeric`, `unanswerable`). Only items with `"review_status": "reviewed"` are included in full evaluation runs.
- `smoke_set.jsonl`: 10-item smoke set for quick checks (`rag-evals run --smoke`).
- `human_labels.jsonl`: Owner hand-labelled correctness judgements for 30 items, used to measure judge-vs-human agreement (`% agreement` and Cohen's kappa).
