# Results

One row per eval run, appended by `evals/harness.py`. Retrieval metrics are document-level over answerable questions. Latencies in ms.

| run_id | config | chunking | retrieval | embedder | rerank | generator | n_q | recall@5 | recall@10 | mrr | ndcg@10 | ctx_precision | correct | completeness | faithfulness | citation_valid | citation_precision | refusal_on_unanswerable | false_refusal | ret_p50_ms | ret_p95_ms | ret_p99_ms | e2e_p50_ms | e2e_p95_ms | e2e_p99_ms | cost_per_q_usd |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 01_bm25-20261219T140418395 | 01_bm25 | structure/512 | bm25 | - | - | - | 214 | 0.734 | 0.766 | 0.689 | 0.688 | 0.660 |  |  |  |  |  |  |  | 156 | 269 | 348 | 156 | 269 | 348 | 0.000 |
| 02_dense_bge-20261219T170727957 | 02_dense_bge | structure/512 | dense | fastembed | - | - | 214 | 0.552 | 0.633 | 0.494 | 0.504 | 0.462 |  |  |  |  |  |  |  | 18.340 | 22.758 | 25.067 | 18.340 | 22.758 | 25.067 | 0.000 |
| 05_hybrid_bge-20261219T170813603 | 05_hybrid_bge | structure/512 | hybrid | fastembed | - | - | 214 | 0.690 | 0.766 | 0.667 | 0.665 | 0.629 |  |  |  |  |  |  |  | 171 | 287 | 342 | 171 | 287 | 342 | 0.000 |
| 06_hybrid_bge_rerank-20261219T170936448 | 06_hybrid_bge_rerank | structure/512 | hybrid | fastembed | BAAI/bge-reranker-base | - | 214 | 0.728 | 0.792 | 0.697 | 0.694 | 0.659 |  |  |  |  |  |  |  | 8371 | 10076 | 10314 | 8371 | 10076 | 10314 | 0.000 |
| 07_hybrid_bge_rerank_gpu-20261219T174518953 | 07_hybrid_bge_rerank_gpu | structure/512 | hybrid | fastembed | BAAI/bge-reranker-base | - | 214 | 0.728 | 0.792 | 0.697 | 0.694 | 0.659 |  |  |  |  |  |  |  | 843 | 971 | 1069 | 843 | 971 | 1069 | 0.000 |
| 13_dense_bge_gpu_512-20261219T180125705 | 13_dense_bge_gpu_512 | structure/512 | dense | BAAI/bge-small-en-v1.5 | - | - | 214 | 0.590 | 0.665 | 0.521 | 0.530 | 0.491 |  |  |  |  |  |  |  | 25.865 | 33.961 | 35.862 | 25.865 | 33.961 | 35.862 | 0.000 |
| 14_bm25_256-20261219T180217124 | 14_bm25_256 | structure/256 | bm25 | - | - | - | 214 | 0.719 | 0.781 | 0.683 | 0.689 | 0.654 |  |  |  |  |  |  |  | 174 | 298 | 365 | 174 | 298 | 365 | 0.000 |
| 15_dense_bge_256-20261219T181516474 | 15_dense_bge_256 | structure/256 | dense | BAAI/bge-small-en-v1.5 | - | - | 214 | 0.587 | 0.665 | 0.531 | 0.539 | 0.492 |  |  |  |  |  |  |  | 26.331 | 35.556 | 42.606 | 26.331 | 35.556 | 42.606 | 0.000 |
| 16_hybrid_bge_256-20261219T181616802 | 16_hybrid_bge_256 | structure/256 | hybrid | BAAI/bge-small-en-v1.5 | - | - | 214 | 0.700 | 0.779 | 0.676 | 0.678 | 0.637 |  |  |  |  |  |  |  | 212 | 333 | 391 | 212 | 333 | 391 | 0.000 |
| 17_hybrid_bge_256_rerank_gpu-20261219T181802677 | 17_hybrid_bge_256_rerank_gpu | structure/256 | hybrid | BAAI/bge-small-en-v1.5 | BAAI/bge-reranker-base | - | 214 | 0.759 | 0.823 | 0.710 | 0.717 | 0.675 |  |  |  |  |  |  |  | 875 | 1049 | 1138 | 875 | 1049 | 1138 | 0.000 |
