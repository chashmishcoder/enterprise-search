# Error analysis: where the 194 answerable questions go wrong

Setup analysed: run-17 retrieval (bge-small on GPU, structure/256 chunks, hybrid BM25 + dense 1:1,
bge-reranker-base over 50 candidates), qwen3.5:9b answers from run 24 with the top 5 chunks as
context, graded by phi4:14b (run 24 re-graded, 59% correct overall).

Regenerate with `python -m evals.error_analysis` (about 5 minutes on the laptop GPU; no LLM calls).
Per-question table: `results/error_analysis.csv`. For every answerable question it holds the gold doc's
rank in BM25, dense, hybrid and after reranking, which chunk of the gold doc best matches the gold answer
and how the reranker scores it, the top-3 retrieved docs, and the stage and cause below. Causes come from
rules in the script. Five verdicts were corrected by hand after reading the answers
(`evals/error_labels.json`, all grader errors). The 20 unanswerable questions are left out: all 20 were
refused correctly.

## Where each question fails

Each question is assigned to the first stage that went wrong.

| stage | questions | share | answer still correct |
|---|---|---|---|
| ok: gold in top 10 and graded correct | 102 | 53% | 102 |
| **retrieval**: a gold doc not in the final top 10 | 40 | 21% | 4 |
| **context cut-off**: gold ranked 6–10, but only the top 5 go to the LLM | 15 | 8% | 0 |
| **generation**: gold in the top 5, answer wrong | 32 | 16% | 0 |
| grader error: answer right, phi4 failed it | 5 | 3% | (right) |

Counting the grader errors as correct, about 107 of 194 answerable questions (55%) are answered
correctly. Semantic questions (51) are mostly retrieval failures: 21 retrieval, 4 context cut-off,
8 generation, 1 grader error, 17 ok.

## Retrieval misses (40)

| cause | n | what it means |
|---|---|---|
| vocab_mismatch | 14 | Gold not even among the 50 reranker candidates, and under 35% of the question's content words appear in the answer chunk (13 of the 14 are semantic) |
| multi_doc_partial | 12 | Questions with 2–9 gold docs: some are in the top 10, the rest are not (7 completeness, 3 project, 2 constrained) |
| rerank_demoted | 8 | Gold was a reranker candidate, but the cross-encoder pushed it below 10 |
| aggregation | 2 | "How many … / across all …": the answer needs every matching document |
| not_candidate_other / later_chunk | 4 | Not a candidate, for reasons the rules above don't capture |

Facts behind the categories:
- **Overlap:** for the retrieval misses, the median share of the question's content words found in the
  answer chunk is 0.27, against 0.54 for the questions that work. The semantic questions are deliberate
  paraphrases.
- **Missing everywhere:** of the 40 missed gold docs, only 25 appear anywhere in BM25's top 200, 15 in
  dense's top 300, and 12 in the reranker's 50 candidates.
- **Reranker would help if it saw them:** for 6 of the 28 gold docs that never became candidates, the
  reranker would have put the answer chunk in the top 10. So candidate generation, not reranking, is the
  main loss.
- **Reranker misses the paraphrase:** when the reranker demotes a gold doc, its score for the answer chunk
  is usually very low (0.001–0.4).

Examples:
- **vocab_mismatch, qst_0221:** "target turnaround time for getting them fully set up with accounts and
  tools" against the gold's "full provisioning SLA 5 business days". The answer is chunk 16 of 21 in a long
  Employee Lifecycle manual, and no retriever ranks the doc in its top 200.
- **vocab_mismatch, qst_0296:** "short animated demo to embed in the upcoming renewal business review"
  against "demo GIF for the QBR pack". The top 3 are other #customer-success threads.
- **vocab_mismatch plus an older look-alike, qst_0234:** asks for the ramp schedule of the "new version
  of our inference cost optimizer". *Optimize Conductor 2.0 release notes* ranks first, and the gold
  *Optimize Conductor 4.0* notes are not retrieved.
- **rerank_demoted, qst_0222:** the gold "Operational Flows and Policy Gallery" is hybrid rank 27. The
  reranker prefers three similarly named hub pages ("One-Stop Ops Ecosystem Guide", …), and the answer then
  names the wrong page.
- **rerank_demoted, qst_0244:** the gold Okta-issuer ticket is hybrid rank **2**, but the reranker drops it
  to 11 behind three other "approved but still forbidden" tickets.
- **multi_doc_partial, qst_0442:** "end-to-end process for making a production change" has 8 gold docs.
  The main policy is retrieved, but supporting docs such as *Change Freeze and Risk Assessment* share
  almost no words with the question (overlap 0.12).

**Noise docs:** 5 questions have a flagged `dataset_noise_document` ranked above the gold doc; 2 of them
are still answered correctly. This is minor.

## Context cut-off (15)

The gold doc is ranked 6–10, so it is retrieved but not passed to the LLM, which only sees the top 5
chunks. All 15 answers are wrong. Typically a look-alike document in the top 5 supplies a different
number or procedure.

- **qst_0021:** the gold "3 business days" for high-risk tool roles is ranked 8. The answer quotes 5
  business days from another policy.
- **qst_0279:** the gold rekey window "2026-03-24 02:00–04:00 UTC" is ranked 6. The answer gives a
  different date from an onboarding thread.
- **qst_0065:** the incident times shared with the customer are ranked 10. The answer gives internal
  times from another document.

## Generation misses (32)

| cause | n | what it means |
|---|---|---|
| wrong_refusal | 7 | Answers "I couldn't find this" although a gold chunk is in the top 5 |
| says_not_in_docs | 7 | Answers, but claims the documents lack the key fact, which they contain |
| partial | 7 | Right direction, misses gold facts (judge completeness ≥ 0.5) |
| misread | 7 | Gold cited, but the wrong fact or value extracted |
| wrong_doc_cited | 4 | Answers from a look-alike document in the context, not the gold one |

Over-caution is the largest single generation failure: **14 of 32** are refusals or "the documents do
not specify" while the answer sits in the context.

- **qst_0110 (wrong_refusal):** the gold chunk is ranked 1. The answer says "I couldn't find this", but the
  context contains the 1% → 5% → 20% ramp in 30-minute windows.
- **qst_0031 (says_not_in_docs):** "no specific command or procedure listed" while the top-ranked doc gives
  the UI steps and the `redwoodctl tenant update … --telemetry-mode local-only` fallback.
- **qst_0152 (misread):** blames an MTU mismatch from another doc in the context instead of the flapping
  LACP uplink in the gold thread.
- **qst_0458 (misread):** mixes watering intervals from two plant-care docs instead of the gold 4–6 weeks.

## Grader errors (5)

phi4 failed 5 answers that match the gold. Examples:
- **qst_0465:** "Thursday 18:00", which is right; phi4 failed it for an extra date.
- **qst_0295:** "v2.4.1", which is right; phi4 failed it for omitting the helm revision.

This is consistent with its 5% false-fail rate in calibration. The headline 59% is therefore slightly
pessimistic.

## Fixes, ranked by expected impact per unit of effort

| # | fix | targets | questions it could fix | cost / risk |
|---|---|---|---|---|
| 1 | **Pass 10 chunks to the LLM instead of 5** (`context_k: 10`; chunks are 256 tokens, so ~3.5k tokens, within num_ctx 8192) | context cut-off | up to **15** | One config change. More look-alike docs in the context may cause some new misreads, so it needs a measured run. |
| 2 | **Answer prompt against over-caution**: answer when any chunk states the fact, prefer the most specific chunk, refuse only when nothing relevant is present | wrong_refusal + says_not_in_docs | up to **14** | Prompt change. Must keep unanswerable-question refusals (now 90–100%) from dropping. |
| 3 | **Context headers on chunks** (prepend doc title + a one-line LLM summary of the doc to each chunk before embedding and BM25), and/or a stronger embedder (bge-base was flat; try e5-large/gte) | vocab_mismatch, later chunks of long docs | up to **14**, realistically a few | Re-index (summaries for 50k docs with a local LLM take hours). Query rewriting already failed on this category. |
| 4 | **Stronger reranker** (bge-reranker-v2-m3 / large), or blend reranker score with the hybrid rank so it can't bury a hybrid top-3 doc | rerank_demoted | up to **8** | Slower reranking; measure on dev/test. |
| 5 | **Question decomposition for multi-part questions** (split into sub-questions, retrieve per part, union the contexts) | multi_doc_partial, completeness | up to **12** | More LLM calls per query. Aggregation ("how many across all") needs structured extraction, out of scope. |
| 6 | Bigger generator (e.g. a 14B model) | misread, partial, wrong doc | up to **18** | Slower generation; less important than 1–2. |

**Recommended next step: fixes 1 and 2**, tested as two variants of the run-24 generation config (context
only; context + prompt). Neither needs re-indexing, together they target 29 of the 92 failing questions,
and each can be measured with one overnight generation + phi4-graded run on the dev/test split.
