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
