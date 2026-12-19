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

## Hardware for 02 / 05 / 06 / 07 (2026-12-19)

Windows 11 laptop: AMD Ryzen 9 8940HX (16 cores / 32 threads), 23 GB RAM, NVIDIA RTX 5060 Laptop
GPU (8 GB). Embeddings ran on CPU through fastembed (ONNX). Embedding all 138,623 chunks with
`BAAI/bge-small-en-v1.5` took **81 min** (about 29 chunks/s). The vectors are cached under
`indexes/vectors/`, so 05/06/07 reused them. Run on Windows with `PYTHONUTF8=1`.

## 02: Dense (bge-small-en-v1.5)

| metric | value |
|---|---|
| recall@1 / @5 / @10 / @20 | 0.341 / 0.552 / 0.633 / 0.658 |
| MRR / nDCG@10 | 0.494 / 0.504 |
| retrieval P50 / P95 / P99 | 18 / 23 / 25 ms (exact numpy search, CPU) |

recall@10 by question type: basic 0.69, constrained 0.91, intra-document 0.94, project 0.60,
completeness 0.32, **semantic 0.29**. Dense alone is worse than BM25 everywhere, even on semantic
questions (0.29 vs 0.49). Likely cause is truncation: chunks are 512 *whitespace* tokens, but
bge-small reads at most 512 *subword* tokens. On a 3,000-chunk sample, 67% of Slack chunks and 58%
of Jira chunks are longer than 512 subwords (Slack median 731), so the end of most chunks is never
embedded. **Next:** rerun dense with 256-token chunks (`10_chunk_fixed256`) or a long-context
embedder before drawing conclusions about dense retrieval itself.

## 05: Hybrid (BM25 + bge-small, RRF k=60)

| metric | value |
|---|---|
| recall@1 / @5 / @10 / @20 | 0.504 / 0.690 / 0.766 / 0.802 |
| MRR / nDCG@10 | 0.667 / 0.665 |
| retrieval P50 / P95 / P99 | 171 / 287 / 342 ms (dominated by pure-Python BM25) |

recall@10 by question type: basic 0.82, constrained 0.93, intra-document 1.00, project 0.73,
completeness 0.44, semantic 0.55. Ties BM25 on recall@10 and is slightly below it at @1/@5 and MRR,
because equal-weight RRF lets the weak dense list push good BM25 hits down. Semantic does improve
(0.49 → 0.55), while completeness drops (0.60 → 0.44).

## 06 / 07: Hybrid + bge-reranker-base (50 candidates), CPU vs GPU

| metric | value |
|---|---|
| recall@1 / @5 / @10 / @20 | 0.536 / 0.728 / 0.792 / 0.825 |
| MRR / nDCG@10 | 0.697 / 0.694 |
| retrieval P50 / P95 / P99, **CPU** (06, fastembed ONNX) | 8,371 / 10,076 / 10,314 ms |
| retrieval P50 / P95 / P99, **GPU** (07, sentence-transformers on CUDA) | 843 / 971 / 1,069 ms |

recall@10 by question type: basic 0.84, constrained 0.89, intra-document 1.00, project 0.88,
completeness 0.49, semantic 0.63. These are the best numbers so far: recall@10 0.766 → 0.792 and
semantic 0.49 → 0.63 vs BM25. Quality is identical on CPU and GPU. Reranking 50 long chunks
costs ~8 s per query on the CPU and ~0.7 s on the GPU (about 10x faster), so the reranker is only
usable on a GPU, or with fewer and shorter candidates.

**Decision so far:** keep hybrid + rerank as the best pipeline. Fix chunk length vs embedder
context before tuning anything else, since truncated dense vectors are dragging hybrid down.
