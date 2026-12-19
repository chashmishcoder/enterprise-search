# Experiment log

Write one entry per question you're answering. The numbers come from `results/results.md`.

## Template

**Question:** e.g. Does structure-aware chunking beat fixed 256-token chunks on Slack?
**Configs:** `10_chunk_fixed256` vs `12_chunk_structure512`
**Result:** recall@5 X → Y, P95 retrieval A → B ms
**Why:** what you saw in failing questions (look at `results/runs/<run_id>/per_question.jsonl`)
**Decision:** what you kept

## Planned experiments

1. Chunking: fixed-256 vs recursive-512 vs structure-aware, per source type
2. Embeddings: BGE-small vs E5-base vs Voyage (quality / $ per 1M tokens / ms per query)
3. Retrieval: BM25 vs dense vs hybrid (RRF), broken down by question_type
4. Reranker: hybrid vs hybrid + bge-reranker, recall@5 gain vs added P95
5. Generation: citation validity and refusal rate on info_not_found, before vs after prompt changes
6. Stretch: metadata filters / ACLs, query rewriting, recency boost, cost per query

## Setup (2026-12-19)

- **Corpus:** 50,000 docs from `scripts/build_corpus.py`: all 5,189 Confluence pages, all 6,120
  Jira tickets, every gold doc for every question, and 38,691 sampled Slack threads (seed 13).
  138,623 chunks with structure-aware chunking at 512 tokens.
- **Eval set:** 214 questions: all 194 ERB questions whose sources are only Slack/Confluence/Jira,
  plus all 20 `info_not_found` (unanswerable) questions.

## 01: BM25 baseline

| metric | value |
|---|---|
| recall@1 / @5 / @10 / @20 | 0.531 / 0.734 / 0.766 / 0.809 |
| MRR / nDCG@10 | 0.689 / 0.688 |
| retrieval P50 / P95 / P99 | 156 / 269 / 348 ms (pure-Python BM25) |

recall@10 by question type: basic 0.84, constrained 0.91, intra-document 1.00, project 0.88,
completeness 0.60, **semantic 0.49**. Keyword search breaks down exactly where the question
paraphrases the document, which is the case dense retrieval should fix.
