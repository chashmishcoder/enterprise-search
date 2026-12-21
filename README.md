# Enterprise Search with Citations

**Live demo: https://omkar-search.indiasouthcentral.cloudapp.azure.com**

Ask a question about your company's Slack threads, Confluence pages and Jira tickets, and get a short
answer where every claim links to the document it came from, or an honest "I couldn't find this in the
available documents" when the data doesn't say. Built over
[EnterpriseRAG-Bench](https://github.com/onyx-dot-app/EnterpriseRAG-Bench) (synthetic company data),
with an eval harness that scores every design choice and per-stage P50/P95/P99 latency tracking on
real traffic.

![Answer with a citation, retrieval and answer timings, and the cited Confluence page](docs/images/answer.png)

## What it does

- **Grounded answers with citations.** The LLM only sees the retrieved chunks and must cite them as
  `[chunk_id]`; citations are validated in code and any id that wasn't in the context is removed.
  Click a citation number to open the source with its author, date and channel.
- **Says when it doesn't know.** Unanswerable questions get a refusal instead of a guess.
- **Hybrid search.** BM25 keyword search plus `bge-small` dense vectors, fused with reciprocal rank
  fusion, over 50,000 documents (198,616 chunks). Source filters for Slack, Confluence and Jira.
- **Latency you can see.** Every answer shows how long search and generation took, and the
  Performance panel shows P50/P95/P99 per pipeline stage over the last hour, day, week or month.
- **Runs for free.** Answers come from free LLM API tiers (Groq, then Gemini, then OpenRouter) with
  automatic fallback when one runs out of quota, an answer cache, per-visitor rate limits, and plain
  search results if every model is busy.

| Citation panel | Performance panel |
|---|---|
| ![Citation side panel](docs/images/citation.png) | ![P50/P95/P99 latency per stage and over time](docs/images/performance.png) |

| Dark mode | Mobile |
|---|---|
| ![Dark mode](docs/images/answer-dark.png) | <img src="docs/images/mobile.png" alt="Mobile layout" width="260"> |

The latency chart above includes the day's load tests: P95 drops from about 5 s to under 0.1 s after
the CPU reranker was turned off and the keyword index was rebuilt as numpy arrays (see below).

## Results

Eval set: 214 questions (194 answerable from Slack/Confluence/Jira, 20 with no answer in the data).

| | recall@10 | MRR | Notes |
|---|---|---|---|
| BM25 baseline | 0.766 | 0.689 | |
| Hybrid + bge-reranker-base on GPU (best offline, run 17) | **0.823** | **0.710** | structure-aware 256-word chunks |
| Live demo (hybrid, no reranker, 2-vCPU VM) | 0.779 | 0.676 | the small CPU reranker added ~nothing and cost ~4 s |

Answers (run 27, local `qwen3.5:9b`, 10 chunks of context, judged by `phi4:14b`, which agreed 94.6%
with a labelled answer key): correct 64.8%, faithfulness 0.99+, citation validity ~96%, refusal on
unanswerable questions 80%, false refusals ~6%.

Live latency on the Azure VM (100 eval questions, search only, server side):
**P50 73 ms, P95 98 ms, P99 126 ms**. Answered questions add the LLM call, typically 0.7-1.5 s.

## How it works

```
question ──> BM25 (numpy CSR index) ─┐
         └─> bge-small embedding ────┴─> RRF fusion ─> top 10 chunks ─> LLM (Groq → Gemini → OpenRouter)
                                                                          │
              answer + [chunk_id] citations <── validate citations <──────┘
every request ─> logs/queries.jsonl (per-stage ms, status, provider) ─> /metrics/latency ─> Performance panel
```

Deployment: Docker + Caddy (automatic HTTPS) on an Azure B2als_v2 VM (2 vCPU, 4 GB), paid from
Azure for Students credit. Step-by-step guide, cost estimate and the reranker sweep: [docs/deploy.md](docs/deploy.md).
Error analysis of the misses: [docs/error_analysis.md](docs/error_analysis.md).

**Tech:** Python, FastAPI, numpy, sentence-transformers / fastembed (BGE), Ollama (local Qwen, phi4
judge), Groq / Gemini APIs, Docker, Caddy, vanilla JS UI.

**Privacy:** API keys live only in an untracked `deploy/.env` on the server; the query log stores
timings, not question text (unless `ENTSEARCH_LOG_QUERIES=1`).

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

`docs/deploy.md` deploys the app to a small Linux VM (Azure for Students or Oracle Cloud Always Free;
Docker + Caddy HTTPS) with free LLM APIs (Groq, Gemini, OpenRouter, tried in order) and tracks P50/P95/P99 latency per stage from real traffic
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
