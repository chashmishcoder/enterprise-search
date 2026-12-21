# Enterprise Search with Citations

Ask "What's our parental leave policy?" and get a grounded answer that cites the Slack thread,
Confluence page or Jira ticket it came from, or an honest "I couldn't find this" when the data
doesn't say. Built over [EnterpriseRAG-Bench](https://github.com/onyx-dot-app/EnterpriseRAG-Bench)
(synthetic Slack, Gmail, Jira, Confluence, Linear, GitHub and more: ~500K docs, 500 questions),
with an eval harness that scores every design choice.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
make test     # unit tests
make smoke    # full pipeline + eval on a 12-doc sample corpus, offline, no API keys
```

`make smoke` appends a row to `results/results.md` and writes per-question detail to
`results/runs/<run_id>/`.

## Run the app (Windows, local GPU, free)

Needs [Ollama](https://ollama.com) with `qwen3.5:9b` pulled, and the processed corpus from `make data`.
From the repo root in PowerShell:

```powershell
.\.venv\Scripts\pip install -e ".[ml,api]"
$env:PYTHONPATH = "src;."
$env:ENTSEARCH_CONFIG = "configs/experiments/27_ctx10.yaml"   # best config (run 27)
.\.venv\Scripts\uvicorn app.api:app --port 8000
```

Open http://localhost:8000. The first start embeds the corpus (cached in `indexes/` afterwards).
Each answer shows numbered citation markers (click one to open the cited chunk in a side panel with its
title, source, author and date), cited sources and all results in tabs, a pipeline bar with the time spent
in search, rerank and answer generation, and a copy button. The sidebar has source toggles, recent searches
(kept in the browser), index status and a light/dark theme; press `/` to focus the search box.
Every query is logged to `logs/queries.jsonl`; `GET /metrics/latency` (and the Performance panel on the page)
gives P50/P95/P99 per stage. Without a GPU or Ollama, `configs/sample.yaml` (the default) runs offline on a
12-document sample with an extractive answerer.

## Public demo (free hosting)

`docs/deploy.md` deploys the app to an Oracle Cloud Always Free VM (Docker + Caddy HTTPS) with free LLM
APIs (Groq, Gemini, OpenRouter, tried in order) and tracks P50/P95/P99 latency per stage from real traffic
(Performance panel, `/metrics/latency`, `scripts/loadtest.py`).

## Real data

```bash
pip install -e ".[ml,llm,api,dev]"
make data              # questions + 1 slice (≤5K docs) each of slack/confluence/jira, then prints field names
make evalset           # 200-question stratified eval set (all info_not_found questions kept)
make retrieval-sweep   # every configs/experiments/*.yaml, retrieval metrics only (free)
ant auth login         # or set ANTHROPIC_API_KEY
make full-eval         # generation + LLM judge (costs API tokens: try --limit 20 first)
make serve             # FastAPI + minimal UI at http://localhost:8000
```

After `make data`, check the `inspect_data.py` output. The loader guesses field names
(`content`/`text`/`messages`/...); adjust the key lists in `src/entsearch/ingest/loader.py`
if a source keeps its text elsewhere.

## Layout

```
src/entsearch/
  ingest/loader.py      ERB zips/JSON → Document (keeps author, date, channel, url, acl)
  chunking.py           fixed | recursive | structure-aware (Slack thread whole, wiki by heading, Jira head + comments)
  embeddings.py         hash (offline) | sentence-transformers (BGE, E5) | Voyage API
  retrieval/            BM25, dense (numpy or Qdrant), hybrid RRF, cross-encoder rerank, metadata filters
  generation/           grounded prompt, [chunk_id] citations, refusal, citation validation in code
  pipeline.py           ingest → chunk → index → retrieve → generate, with per-stage timings
evals/
  metrics.py            recall@k, MRR, nDCG, context precision, citation precision/recall, percentiles
  judge.py              LLM judge: correctness, completeness (atomic facts), faithfulness
  harness.py            runs a config over the eval set → results table + per-question JSONL
  sweep.py              runs many configs
configs/                base.yaml + one small override file per experiment
app/                    FastAPI backend (/search, /metrics/latency) + static UI
data/sample/            tiny hand-written corpus + questions (incl. conflicting + unanswerable)
docs/experiments.md     experiment log template
```

## Metrics

| Stage | Metric | Notes |
|---|---|---|
| Retrieval | recall@1/5/10/20, MRR, nDCG@10 | document-level: a chunk counts for its parent doc |
| Retrieval | context precision | rank-weighted share of the chunks sent to the LLM that come from gold docs |
| Generation | correctness, completeness | LLM judge vs gold answer and ERB's atomic `answer_facts` |
| Generation | faithfulness | share of the answer's claims supported by the retrieved context |
| Citations | validity | share of cited ids that were actually in the context (catches hallucinated citations) |
| Citations | precision / recall | cited docs vs gold docs |
| Refusal | refusal on unanswerable / false refusal | `info_not_found` questions vs answerable ones |
| Ops | P50/P95/P99 per stage, cost per query | tokens × prices in config |

Validate the judge before trusting it: hand-label ~30 answers and check agreement.

## Adding an experiment

Create `configs/experiments/NN_name.yaml` with `extends: ../base.yaml` and only the keys you
change, run `python -m evals.harness --config <file>`, and log the takeaway in
`docs/experiments.md`. Keep the eval set fixed (seeded) across runs so rows are comparable.
