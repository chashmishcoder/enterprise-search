# Results

One row per eval run, appended by `evals/harness.py`. Retrieval metrics are document-level over answerable questions. Latencies in ms.

| run_id | config | chunking | retrieval | embedder | rerank | generator | n_q | recall@5 | recall@10 | mrr | ndcg@10 | ctx_precision | correct | completeness | faithfulness | citation_valid | citation_precision | refusal_on_unanswerable | false_refusal | ret_p50_ms | ret_p95_ms | ret_p99_ms | e2e_p50_ms | e2e_p95_ms | e2e_p99_ms | cost_per_q_usd |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 01_bm25-20261219T140418395 | 01_bm25 | structure/512 | bm25 | - | - | - | 214 | 0.734 | 0.766 | 0.689 | 0.688 | 0.660 |  |  |  |  |  |  |  | 156 | 269 | 348 | 156 | 269 | 348 | 0.000 |
| 02_dense_bge-20261219T170727957 | 02_dense_bge | structure/512 | dense | fastembed | - | - | 214 | 0.552 | 0.633 | 0.494 | 0.504 | 0.462 |  |  |  |  |  |  |  | 18.340 | 22.758 | 25.067 | 18.340 | 22.758 | 25.067 | 0.000 |
| 05_hybrid_bge-20261219T170813603 | 05_hybrid_bge | structure/512 | hybrid | fastembed | - | - | 214 | 0.690 | 0.766 | 0.667 | 0.665 | 0.629 |  |  |  |  |  |  |  | 171 | 287 | 342 | 171 | 287 | 342 | 0.000 |
| 06_hybrid_bge_rerank-20261219T170936448 | 06_hybrid_bge_rerank | structure/512 | hybrid | fastembed | BAAI/bge-reranker-base | - | 214 | 0.728 | 0.792 | 0.697 | 0.694 | 0.659 |  |  |  |  |  |  |  | 8371 | 10076 | 10314 | 8371 | 10076 | 10314 | 0.000 |
| 07_hybrid_bge_rerank_gpu-20261219T174518953 | 07_hybrid_bge_rerank_gpu | structure/512 | hybrid | fastembed | BAAI/bge-reranker-base | - | 214 | 0.728 | 0.792 | 0.697 | 0.694 | 0.659 |  |  |  |  |  |  |  | 843 | 971 | 1069 | 843 | 971 | 1069 | 0.000 |
