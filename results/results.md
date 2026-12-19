# Results

One row per eval run, appended by `evals/harness.py`. Retrieval metrics are document-level over answerable questions. Latencies in ms.

| run_id | config | chunking | retrieval | embedder | rerank | generator | n_q | recall@5 | recall@10 | mrr | ndcg@10 | ctx_precision | correct | completeness | faithfulness | citation_valid | citation_precision | refusal_on_unanswerable | false_refusal | ret_p50_ms | ret_p95_ms | ret_p99_ms | e2e_p50_ms | e2e_p95_ms | e2e_p99_ms | cost_per_q_usd |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 01_bm25-20261219T140418395 | 01_bm25 | structure/512 | bm25 | - | - | - | 214 | 0.734 | 0.766 | 0.689 | 0.688 | 0.660 |  |  |  |  |  |  |  | 156 | 269 | 348 | 156 | 269 | 348 | 0.000 |
