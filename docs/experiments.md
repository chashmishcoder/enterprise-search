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
embedder before drawing conclusions about dense retrieval itself. *(Update: 13–17 show truncation
was not the main cause; see below.)*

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

## 13–17: 256-word chunks (does fixing truncation help dense?)

**Question:** Does halving chunk size (structure-aware, 512 → 256 words) fix dense retrieval, which
looked weak because 512-word chunks overflow bge-small's 512-subword window?
**Configs:** `13_dense_bge_gpu_512` (control), `14_bm25_256`, `15_dense_bge_256`,
`16_hybrid_bge_256`, `17_hybrid_bge_256_rerank_gpu`. Embeddings run through sentence-transformers
(`kind: st`) on the RTX 5060 GPU, with the BGE query instruction prefix.

At 256 words, the share of chunks over 512 bge subwords drops to 17% for Slack, 7% for Jira and 7%
for Confluence (from 67% / 58% / 11% at 512). The corpus grows from 138,623 to 198,616 chunks.
GPU embedding takes 7.9 min at 512 and 11.7 min at 256, against 81 min on the CPU with fastembed.

| run | chunks | recall@1 / @5 / @10 / @20 | MRR | nDCG@10 | P50 / P95 / P99 ms |
|---|---|---|---|---|---|
| 01 BM25 @512 | 138,623 | 0.531 / 0.734 / 0.766 / 0.809 | 0.689 | 0.688 | 156 / 269 / 348 |
| 14 BM25 @256 | 198,616 | 0.526 / 0.719 / 0.781 / 0.825 | 0.683 | 0.689 | 174 / 298 / 365 |
| 02 dense @512 (fastembed, CPU) | 138,623 | 0.341 / 0.552 / 0.633 / 0.658 | 0.494 | 0.504 | 18 / 23 / 25 |
| 13 dense @512 (st, GPU) | 138,623 | 0.348 / 0.590 / 0.665 / 0.691 | 0.521 | 0.530 | 26 / 34 / 36 |
| 15 dense @256 (st, GPU) | 198,616 | 0.370 / 0.587 / 0.665 / 0.696 | 0.531 | 0.539 | 26 / 36 / 43 |
| 05 hybrid @512 | 138,623 | 0.504 / 0.690 / 0.766 / 0.802 | 0.667 | 0.665 | 171 / 287 / 342 |
| 16 hybrid @256 | 198,616 | 0.513 / 0.700 / 0.779 / 0.812 | 0.676 | 0.678 | 212 / 333 / 391 |
| 07 hybrid + rerank @512 (GPU) | 138,623 | 0.536 / 0.728 / 0.792 / 0.825 | 0.697 | 0.694 | 843 / 971 / 1,069 |
| 17 hybrid + rerank @256 (GPU) | 198,616 | **0.548 / 0.759 / 0.823 / 0.848** | **0.710** | **0.717** | 875 / 1,049 / 1,138 |

recall@10 by question type:

| type (n) | BM25 512 | BM25 256 | dense 512 (13) | dense 256 | hybrid 512 | hybrid 256 | rerank 512 | rerank 256 |
|---|---|---|---|---|---|---|---|---|
| basic (61) | 0.84 | 0.85 | 0.70 | 0.72 | 0.82 | 0.84 | 0.84 | **0.93** |
| semantic (51) | 0.49 | 0.53 | 0.39 | 0.37 | 0.55 | 0.55 | **0.63** | 0.59 |
| constrained (27) | 0.91 | 0.89 | 0.91 | 0.91 | 0.93 | 0.94 | 0.89 | **0.96** |
| intra-document (16) | 1.00 | 1.00 | 0.94 | 0.94 | 1.00 | 1.00 | 1.00 | 1.00 |
| miscellaneous (14) | – | 0.93 | 1.00 | 1.00 | 1.00 | 1.00 | 0.93 | 0.93 |
| completeness (12) | 0.60 | **0.65** | 0.33 | 0.33 | 0.44 | 0.49 | 0.49 | 0.51 |
| project (10) | 0.88 | 0.88 | 0.60 | 0.60 | 0.73 | 0.77 | 0.88 | 0.85 |

(– = not recorded in the BM25 write-up.)

**Result:** shorter chunks do **not** fix dense: recall@10 stays at 0.665 and semantic goes
0.39 → 0.37. Truncation was not the main problem; bge-small itself is simply weaker than BM25 on
this corpus. The 512-word fastembed run (02) was further handicapped because fastembed loads a
quantized ONNX copy of bge-small: the full-precision model (13) scores +3 points recall@10 and
+10 points on semantic with identical chunks. 256-word chunks do help everything that ranks with
BM25: BM25 +1.5, hybrid +1.3 and hybrid + rerank +3.1 points recall@10. More, smaller candidates
give the reranker better material, and latency barely moves (P95 1,049 vs 971 ms on the GPU).

**Decision:** 256-word structure chunks plus hybrid + rerank (17) is the new best pipeline:
recall@5 0.759, recall@10 0.823, MRR 0.710. Use `kind: st` (full precision) rather than fastembed
when a GPU is available. Next, try a stronger embedder (bge-base / e5-base / Voyage) rather than more
chunking, and tune the RRF weights since dense is the weaker list.

## 18–23: Stronger embedder (bge-base) and hybrid weight sweep

**Question 1:** Does a 3x larger embedder (`BAAI/bge-base-en-v1.5`, 768-d) close the dense gap?
**Configs:** `18_dense_bgebase_256`, `19_hybrid_bgebase_256`, `20_hybrid_bgebase_256_rerank_gpu`
against the bge-small runs 15/16/17. Same 256-word structure chunks (198,616), GPU, full precision.
Embedding the corpus with bge-base took **32.7 min** on the RTX 5060, against 11.7 min for bge-small.

| run | recall@1 / @5 / @10 / @20 | MRR | nDCG@10 | P50 / P95 / P99 ms |
|---|---|---|---|---|
| 15 dense bge-small | 0.370 / 0.587 / 0.665 / 0.696 | 0.531 | 0.539 | 26 / 36 / 43 |
| 18 dense bge-base | 0.444 / 0.620 / 0.671 / 0.711 | 0.592 | 0.582 | 40 / 48 / 54 |
| 16 hybrid bge-small | 0.513 / 0.700 / 0.779 / 0.812 | 0.676 | 0.678 | 212 / 333 / 391 |
| 19 hybrid bge-base | 0.529 / 0.700 / 0.770 / 0.806 | 0.678 | 0.679 | 233 / 375 / 430 |
| 17 hybrid + rerank bge-small | **0.548** / 0.759 / **0.823** / 0.848 | **0.710** | **0.717** | 875 / 1,049 / 1,138 |
| 20 hybrid + rerank bge-base | 0.532 / 0.757 / 0.815 / 0.848 | 0.692 | 0.701 | 895 / 1,059 / 1,129 |

recall@10 by question type (bge-small → bge-base):

| type (n) | dense | hybrid | hybrid + rerank |
|---|---|---|---|
| basic (61) | 0.72 → 0.75 | 0.84 → 0.84 | 0.93 → 0.93 |
| semantic (51) | 0.37 → 0.35 | 0.55 → 0.51 | 0.59 → 0.57 |
| constrained (27) | 0.91 → 0.91 | 0.94 → 0.94 | 0.96 → 0.96 |
| intra-document (16) | 0.94 → 0.88 | 1.00 → 0.94 | 1.00 → 1.00 |
| completeness (12) | 0.33 → 0.33 | 0.49 → 0.49 | 0.51 → 0.49 |
| project (10) | 0.60 → 0.72 | 0.77 → 0.90 | 0.85 → 0.82 |

**Result:** bge-base ranks better at the very top (dense recall@1 +7.4, MRR +6.1 points), but it
finds almost no new documents (recall@10 +0.6), and semantic questions do not improve (0.37 → 0.35).
In hybrid and after reranking the difference is within noise (≤1 point either way). The missing
semantic documents are not a model-size problem within the BGE family: the dense models miss the
same documents.

**Question 2:** Does weighting BM25 above dense in RRF help, given dense is the weaker list?
To avoid tuning on the test questions, the harness now has `--split dev|test`: a deterministic
~50/50 split stratified by question type (dev 109, test 105 questions, `info_not_found` in both).
Weights `[bm25, dense]` were swept on dev with bge-base (the better dense model), and the best
was then checked on test.

| weights (BM25:dense) | dev recall@10 | dev MRR | test recall@10 | test MRR |
|---|---|---|---|---|
| 1:1 (19) | 0.768 | 0.670 | **0.773** | **0.686** |
| 1.5:1 (21) | 0.772 | 0.669 | | |
| 2:1 (22) | 0.772 | 0.679 | | |
| 3:1 (23) | **0.793** | **0.687** | 0.770 | 0.682 |

**Result:** 3:1 was best on dev (+2.5 points recall@10), but on test it scores 0.770 against 0.773
for 1:1. The dev gain was noise, so the weights stay at 1:1 and the reranker was not re-run on top.
That is exactly the overfitting the split exists to catch.

**Decision:** keep **17** (bge-small, 256-word chunks, hybrid 1:1, bge-reranker-base on GPU) as
the best retrieval pipeline: recall@10 0.823, MRR 0.710. bge-base is not worth 3x the
embedding time and 1.5x the query latency for retrieval here. To lift semantic and completeness
questions, try a different model family (e5 / nomic / Voyage) or query rewriting, rather than a
bigger BGE or new fusion weights. Retrieval is now good enough to start answer-generation evals.

## 24: Answer generation with a local open-weight model (Qwen 3.5 9B, $0)

**Question:** With the best retrieval (run 17), how good are cited answers from a free local model
instead of a paid API?
**Config:** `24_generate_qwen_local`: run-17 retrieval, top-5 chunks, generator `qwen3.5:9b` via
Ollama (temperature 0, thinking off, 8K context). Judge: `granite4.1:8b` via Ollama with JSON-schema
output, a different model family to limit self-preference. Everything runs on the RTX 5060 (8 GB).
All 214 questions took 89 min end to end: retrieval first, then generation, then judging.

| metric | value |
|---|---|
| correct (judge) / completeness (judge) | 0.824 / 0.763 (judge is lenient, see below) |
| faithfulness (judge: claims supported by context) | 0.982 |
| citation validity (cited ids really in context) | 0.987 |
| citation precision / recall (doc level, answerable) | 0.692 / 0.643 |
| refusal on unanswerable (20) / false refusal (194) | **0.90** / 0.103 |
| uncited answers | 0.056 |
| retrieval P50 / P95 | 869 / 1,040 ms |
| generation P50 / P95 / P99 | 8.3 / 18.1 / 24.4 s |
| cost per question | $0 (local) |
| judge errors (unparseable JSON) | 4 / 214 |

Judged correctness by question type: basic 0.85, constrained 0.85, intra-document 0.81,
miscellaneous 0.93, project 1.00, **semantic 0.71** (20% refused), **completeness 0.50** (25%
refused), info_not_found 1.00. The weak types are the ones where retrieval is weak (semantic
recall@10 0.59, completeness 0.51), so most wrong answers are refusals or partial answers caused by
missing documents, not hallucinations: faithfulness stays at 0.98.

**Judge check.** I compared the judge's verdict with the gold answer by hand on 20 answers
(stratified sample). The first judge prompt agreed 15/20, and all 5 misses were lenient. One was a
refusal of an answerable question graded correct. The others were answers that gave a different
fix, a different update cadence, contradicted latency targets, or said "the docs don't specify"
when they did. Two changes followed:
(1) refusals are now scored by rule (correct only when the question is unanswerable), and
(2) the prompt says explicitly that a different cause or fix, or missing the main point, is wrong.
On the same 20 answers the judge now agrees **16/20**. The rule fixed the refusal case, but the 8B
judge still passes the four wrong answers. Treat the 0.82 correctness as an upper bound: on the
checked sample the judge said 19/20 where I count 15/20, so true correctness is probably around
0.65–0.75. An 8B judge is much weaker than a frontier model. Use it to compare runs, not as an
absolute score, and re-check by hand whenever a decision depends on it. The judge output is also
capped at 1,500 tokens, after Granite once looped to 19K tokens on a single answer.

Examples (from the 214 run):
- *Good:* "what time window did the team decide to audit for artifact uploads and repository
  pushes?" → "between 2026-03-13T17:50Z and 2026-03-13T18:20Z [dsid_9a08…::0]". Exact, cited.
- *Bad:* worker credential-refresh 429s. The gold fix is randomized 30–120 s jitter on refreshes.
  The model answered "add a warmup delay between worker boots" and "single-threaded token
  refresh", uncited, and the judge still marked it correct.
- *Unanswerable:* "which public blockchain network do we anchor to and what smart contract
  address…" → "I couldn't find this in the available documents. The provided context discusses
  anchoring to a 'public ledger' or a 'customer-provided ledger endpoint' [dsid_bc51…::0]…".
  Correct refusal, with a pointer to what the documents do say.

**Practical notes.** The GPU reranker and the LLM do not fit in 8 GB together: interleaved,
retrieval slowed to ~35 s per question. The harness now retrieves for all questions first, then
generates, then judges, so each model has the GPU in turn. Qwen still runs about 13% on the CPU
because the embedder and reranker keep ~1.5 GB loaded.

**Decision:** the local stack is usable. It refuses well (90% on unanswerable, 10% false refusals),
cites real chunks 99% of the time and rarely invents facts. The bottleneck is still retrieval on
semantic and completeness questions, plus a judge too weak to trust on its own. Next: a stronger
judge (a larger local model, or a small paid batch with Claude to calibrate the local judge),
and retrieval work for semantic questions.

## Judge calibration: which free local model can grade answers?

**Question:** The 8B judge used for run 24 looked lenient. Which local model agrees best with a
careful reading of the gold answers?

**Answer key.** `data/eval/judge_key.jsonl` holds 60 answers from run 24: 56 non-refused answers
stratified across all question types (13 basic, 14 semantic, 7 constrained, 5 intra-document,
5 completeness, 4 miscellaneous, 3 project, 3 conflicting-info, 2 info-not-found), plus 4 refusals
that are scored by rule and not sent to the judge. Each entry has a correct/incorrect label and a
one-line reason. **The labels were made by Claude reading each answer against the gold answer and
answer facts, not by a human** (`labeler: "claude-handcheck"`). A person should spot-check about 10
of them before relying on the key. On this key, 40 of the 56 answers are correct (71%).

**Method.** `python -m evals.calibrate_judge --kind ollama --model <model>` runs the judge's
correctness check (strict prompt) on the 56 answers and compares with the key. False-pass is the
share of truly wrong answers the judge passed; false-fail is the share of truly right answers it
failed. Rows are appended to `results/judge_calibration.md`.

| judge | size | agreement | Cohen's kappa | false-pass | false-fail | errors | s / call |
|---|---|---|---|---|---|---|---|
| granite4.1:8b (run-24 judge) | 5.3 GB | 0.815 | 0.37 | **0.71** | 0.00 | 2 | 7.4 |
| qwen3.5:9b (also the generator) | 6.6 GB | 0.865 | 0.70 | 0.07 | 0.16 | 4 | 9.7 |
| **phi4:14b** | 9.1 GB | **0.946** | **0.87** | 0.06 | 0.05 | **0** | 36.0 |

**Result:** **phi4:14b** wins clearly: it agrees on 53 of 56 answers, kappa 0.87, with no
unparseable outputs. It does not fit in 8 GB of VRAM, so Ollama runs it about 44% on the CPU,
at roughly 36 s per correctness call (5x slower than Granite). Granite passes 10 of the 14 wrong
answers. It approves almost anything that sounds plausible, so the run-24 "0.82 correct" was
inflated. Qwen is strict rather than self-favouring: it fails 6 of 37 right answers, mostly long
partial-but-consistent ones, and 4 of its replies broke off mid-JSON.

phi4's three disagreements: it passed one answer that said a header "is not specified" when the
gold answer gives it, and failed two long answers that cover the gold procedure with extra or
reworded steps.

**Decision:** phi4:14b is now the default judge in `24_generate_qwen_local` (Microsoft, MIT
license). Above the ~85% bar, so no paid judge is needed for now. Cost: a full 214-question judged
run takes about 3–4 h of judging on this laptop, which is fine overnight. Granite stays useful for
quick smoke tests only. The run-24 numbers above were graded by Granite. The key's 71% correct on a
stratified sample is a better estimate of the true answer quality until run 24 is re-judged with
phi4.

## Run 24 re-graded with phi4:14b

**Question:** What is the real answer quality of run 24 once a calibrated judge grades it?

`python -m evals.regrade --run results/runs/24_generate_qwen_local-20261219T213748653 --config configs/experiments/24_generate_qwen_local.yaml`
re-judges the stored answers without generating them again. It first rebuilds each answer's context by
re-running retrieval; the top-5 documents matched the stored run for all 214 questions. Judging took
2 h 24 min (correctness + faithfulness, two phi4 calls per answer), with 1 judge error.

| metric | Granite 8B judge | phi4 14B judge |
|---|---|---|
| correct | 0.824 | **0.592** |
| completeness | 0.763 | 0.623 |
| faithfulness | 0.982 | 0.991 |

| type (n) | Granite | phi4 |
|---|---|---|
| basic (61) | .85 | .70 |
| semantic (51) | .71 | **.33** |
| constrained (27) | .85 | .59 |
| info_not_found (20) | 1.0 | 1.0 |
| intra-document (16) | .81 | .69 |
| miscellaneous (14) | .93 | .71 |
| completeness (12) | .50 | **.18** |
| project (10) | 1.0 | .50 |
| conflicting info (3) | .67 | .67 |

On the 56 hand-labelled key answers, phi4's verdicts here agree with the key on 54 (same as its
calibration). The 0.59 counts refusals of answerable questions as wrong; it is lower than the key's
71% because the key covers only non-refused answers.

**Result:** answers are faithful (they rarely state anything the context doesn't support) but
often miss the point or are incomplete, worst on semantic and completeness questions. **0.59 is the
run-24 answer correctness of record**; the Granite 0.82 is superseded.

## Runs 25–26: query rewriting and HyDE (did not hold up)

**Question:** Do LLM-written search queries help the vague (semantic) and multi-part (completeness)
questions that retrieval misses?

**Method.** `python -m evals.make_rewrites` has qwen3.5:9b write, for each question, 3 rewrites worded
like internal docs/Slack/tickets plus one short hypothetical answer passage (HyDE); cached in
`data/processed/query_expansions.jsonl` (4.6 s per question P50, 5.6 s P95, no failures).
`MultiQueryRetriever` (`src/entsearch/retrieval/expand.py`) runs the run-17 hybrid retriever for the
original and for each expansion, fuses the lists with weighted RRF, and the GPU reranker then scores
the fused candidates against the **original** question. Variants chosen on `--split dev`, the best one
checked once on `--split test`. Retrieval-only (`--no-generate`).

Dev (109 questions), recall@10 and retrieval P50 (excludes the ~4.6 s LLM rewrite call):

| config | expansions | w_expansion | rerank pool | R@5 | R@10 | R@20 | MRR | semantic R@10 | completeness R@10 | ret P50 ms |
|---|---|---|---|---|---|---|---|---|---|---|
| 17 (baseline) | — | — | 50 | .750 | .840 | .854 | .690 | .615 | .500 | 882 |
| 25_qe_rewrites | rewrites | 0.5 | 50 | .755 | .837 | .863 | .689 | .615 | .528 | 1355 |
| 25_qe_hyde | HyDE | 0.5 | 50 | .750 | .840 | .854 | .690 | .615 | .500 | 1181 |
| 25_qe_both | both | 0.5 | 50 | .755 | .846 | .871 | .693 | .654 | .472 | 1629 |
| 26_qe_rewrites_w1 | rewrites | 1.0 | 50 | .775 | .841 | .878 | .694 | .654 | .431 | 1329 |
| **26_qe_hyde_w1** | HyDE | 1.0 | 50 | .764 | **.856** | .880 | .691 | .692 | .472 | 1186 |
| 26_qe_both_w1 | both | 1.0 | 50 | .766 | .852 | .879 | .700 | .692 | .451 | 1635 |
| 26_rerank_c100 (control) | — | — | 100 | .762 | .801 | .875 | .686 | .500 | .521 | 1468 |
| 26_qe_both_w1_c100 | both | 1.0 | 100 | .734 | .832 | .896 | .686 | .615 | .444 | 2292 |

A first-round bug in the design, worth knowing: at w_expansion 0.5 a document found **only** by a
single expansion can never enter the top-50 rerank pool, because the original list's 50th item
(1/110) outscores an expansion's rank-1 item (0.5/61). That is why 25_qe_hyde equals the baseline
exactly. Equal weights (runs 26) fix it. Widening the rerank pool to 100 hurts: more candidates give
the cross-encoder more chances to promote a wrong chunk.

Test (105 questions), the dev winner vs run 17 on the same split:

| config | R@1 | R@5 | R@10 | R@20 | MRR | nDCG@10 | semantic R@10 | ret P50 / P95 ms |
|---|---|---|---|---|---|---|---|---|
| 17 | .570 | .767 | .805 | .843 | .731 | .725 | .560 | 871 / 1039 |
| 26_qe_hyde_w1 | .543 | .725 | .806 | .833 | .711 | .708 | .560 | 1167 / 1411 |

**Result: no real gain.** The dev +1.6 points of recall@10 (already under the 2-point bar) became
+0.1 on test, with recall@1/@5 and MRR slightly worse, for ~5 s extra latency per query (LLM call +
300 ms more retrieval). Run 17 stays the retrieval config; query expansion is left off (the code and
configs stay for reference) and no generation run was made with it. The semantic misses are not
fixed by paraphrasing the question. Next candidates are elsewhere: give the generator more context or
better chunks for completeness questions, or look at what the missed semantic gold documents
actually contain.

## Run 27: 10 chunks of context (adopted) and an "answer if stated" prompt (not adopted)

**Question:** The error analysis found 15 wrong answers whose gold doc ranked 6–10 (cut off by
`context_k: 5`) and 14 that refused or said "not specified" with the fact in context. Do 10 chunks of
context and/or a less cautious prompt fix them?

**Variants** (run-24 pipeline otherwise: run-17 retrieval, qwen3.5:9b, phi4:14b judge):
`27_ctx10` (context_k 10, num_ctx 10240) and `27_ctx10_prompt` (plus prompt v2: "if any chunk states
the fact the question asks for, answer from it and cite it; refuse only when no chunk is relevant",
refusal sentence and citation rules unchanged). Chosen on `--split dev` (correctness-only judging,
`--no-faithfulness`), confirmed on `--split test` with full judging. The baseline is the phi4-re-graded
run 24 restricted to the same questions (same answers, same judge).

Dev (109 questions):

| | correct | completeness | false refusal | refusal on unanswerable (10) | citation valid | gen P50 / P95 |
|---|---|---|---|---|---|---|
| run 24 (5 chunks) | 0.560 (61) | 0.598 | 0.131 | 0.90 | 0.989 | 7.8 / 16.1 s |
| **27_ctx10** | **0.633 (69)** | 0.678 | 0.051 | 0.70 | 0.950 | 12.0 / 24.9 s |
| 27_ctx10_prompt | 0.624 (68) | 0.657 | 0.081 | 0.70 | 0.962 | 12.2 / 24.7 s |

The prompt adds nothing on top of the extra context, so only `27_ctx10` went to test. On dev, the
unanswerable questions that were not refused with the exact sentence still said the information was
missing and were all graded correct.

Test (105 questions, full judging):

| | correct | completeness | faithfulness | false refusal | refusal on unanswerable (10) | citation valid / precision | gen P50 / P95 |
|---|---|---|---|---|---|---|---|
| run 24 (5 chunks) | 0.625 (65) | 0.650 | 0.998 | 0.074 | 0.90 | 0.985 / 0.714 | 8.5 / 21.2 s |
| **27_ctx10** | **0.663 (69)** | 0.711 | 0.999 | 0.074 | 0.90 | 0.965 / 0.674 | 11.6 / 31.1 s |

Test correctness by type, 5 → 10 chunks: semantic .28 → .36, completeness .20 → .40,
project 0.80 → 1.0, basic .73 → .77; constrained, intra-document, miscellaneous and info_not_found
unchanged; the single conflicting-info question went from right to wrong.

**Result:** the gain holds but is modest. On test it is +3.8 points (6 answers fixed, 2 broken, +4 net).
Over both halves it is +5.6 points (18 fixed, 6 broken; two-sided sign test p ≈ 0.02). Of the 29
questions the error analysis targeted, 10 are now correct (7 of 18 on dev, 3 of 11 on test).
Faithfulness is unchanged. Costs: about 3 s more per answer (P95 up 10 s) and slightly lower citation
validity and precision, because more look-alike chunks get cited.

**Decision:** `27_ctx10` is the default pipeline (README and app). Prompt v2 stays in the code but is
off. Estimated answer correctness for the default over all 214 questions: about 0.59 + 0.056 ≈ 0.65.

## Web app (week 3)

`app/api.py` + `app/static/index.html` (FastAPI, no build step):
- **Answers and sources:** answers have numbered citation markers that open the cited chunk (title,
  source, author, date, channel, text), plus the other top results.
- **Filter and empty states:** a source-type filter (Slack / Confluence / Jira), and states for "no
  answer found" and "no results".
- **Timings:** search, rerank and answer generation are timed separately for each query. The pipeline
  now records `search` and `rerank` inside `retrieval`.
- **Query log:** every query goes to `logs/queries.jsonl` (gitignored). `GET /metrics/latency` returns
  P50/P95/P99 per stage over the last 1,000 queries, shown in a Latency panel.
- **Tests:** 6 API tests with FastAPI's TestClient on the offline sample config.

Smoke test on the real corpus with `27_ctx10` (Qwen on the laptop GPU):
- **Typical query:** search 0.2–0.5 s, rerank 0.5–0.9 s, generation 6–16 s.
- **First query:** about 17 s, including loading Qwen.
- **Start-up:** building the index from the embedding cache takes about 60 s.
