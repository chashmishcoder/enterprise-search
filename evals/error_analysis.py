"""Error analysis: where does each answerable question go wrong, retrieval or answering?

    python -m evals.error_analysis \
        --config configs/experiments/17_hybrid_bge_256_rerank_gpu.yaml \
        --answers results/runs/24_generate_qwen_local+regrade-phi4_14b-20261220T051830457

For every answerable question it records where the gold document(s) rank in BM25, dense, hybrid
(the reranker's candidate pool) and after reranking; which chunk of the gold doc best matches the
gold answer, its rank, and the reranker's score for it; the top-3 retrieved docs; and whether a
dataset noise doc outranks the gold. It then assigns each question a stage and a cause:

  retrieval miss (a gold doc not in the final top 10):
    aggregation         - "how many / across all" questions that need every matching doc
    multi_doc_partial   - some gold docs in the top 10, others not
    distractor_outranks - gold was a reranker candidate, but a doc with a similar title ranks above it
    rerank_demoted      - gold was a reranker candidate but pushed below 10 (no look-alike above)
    gold not even in the hybrid top 50:
      vocab_mismatch    - < 35% of the question's content words appear in the answer chunk
      short_doc         - gold doc under 60 words
      later_chunk       - answer sits in chunk 2+ of a doc of 4+ chunks
      not_candidate_other
  generation miss (all gold docs in the top 5 given to the LLM, answer graded wrong):
    wrong_refusal / says_not_in_docs (answers but claims the docs lack the fact) / wrong_doc_cited /
    partial (completeness >= 0.5) / misread
  context cut (gold in top 10 but not the top 5 passed to the LLM, answer wrong): context_cutoff

Manual overrides from a human/Claude review live in evals/error_labels.json ({qid: {cause, note}}).
Writes results/error_analysis.csv and prints counts.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

from entsearch.config import load_config
from entsearch.ingest import load_questions
from entsearch.pipeline import Pipeline
from entsearch.retrieval.bm25 import tokenize
from evals.metrics import dedupe_docs

OVERRIDES = Path("evals/error_labels.json")
OUT = Path("results/error_analysis.csv")
NOT_FOUND = 999
HEDGE = re.compile(r"(there is no (specific|single)|no specific|do(es)? not (specify|contain|provide|state|define)|"
                   r"couldn't find|could not find|is not specified|are not specified)", re.I)


def doc_rank(hits, doc_id: str) -> int:
    docs = dedupe_docs([h.chunk.doc_id for h in hits])
    return docs.index(doc_id) + 1 if doc_id in docs else NOT_FOUND


def chunk_rank(hits, chunk_id: str) -> int:
    ids = [h.chunk.chunk_id for h in hits]
    return ids.index(chunk_id) + 1 if chunk_id in ids else NOT_FOUND


def overlap(a: str, b: str) -> float:
    ta, tb = set(tokenize(a)), set(tokenize(b))
    return len(ta & tb) / len(ta) if ta else 0.0


AGGREGATE = ("how many", "across all", "which team was assigned the most", "count of")


def classify(r: dict) -> tuple[str, str]:
    """(stage, cause) from the measured fields."""
    if r["recall@10"] < 1:
        if any(w in r["question"].lower() for w in AGGREGATE):
            return "retrieval", "aggregation"        # needs every matching doc; top-k can't cover it
        if r["recall@10"] > 0:
            return "retrieval", "multi_doc_partial"
        if r["hybrid_rank"] <= 50:
            return "retrieval", "distractor_outranks" if r["similar_doc_above"] else "rerank_demoted"
        if r["q_overlap"] < 0.35:
            return "retrieval", "vocab_mismatch"
        if r["gold_words"] < 60:
            return "retrieval", "short_doc"
        if r["answer_chunk_idx"] >= 1 and r["gold_n_chunks"] >= 4:
            return "retrieval", "later_chunk"
        return "retrieval", "not_candidate_other"
    if r["correct"] in ("", None) or r["correct"] >= 1:
        return "ok", ""
    if r["final_rank"] > 5:
        return "context", "context_cutoff"
    if r["refused"]:
        return "generation", "wrong_refusal"
    if r["hedged"]:
        return "generation", "says_not_in_docs"     # answers, but claims the docs lack the key fact
    if not r["cited_gold"]:
        return "generation", "wrong_doc_cited"
    if (r["completeness"] or 0) >= 0.5:
        return "generation", "partial"
    return "generation", "misread"


def title_sim(a: str, b: str) -> float:
    ta, tb = set(tokenize(a)), set(tokenize(b))
    return len(ta & tb) / len(ta | tb) if ta and tb else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiments/17_hybrid_bge_256_rerank_gpu.yaml")
    ap.add_argument("--answers", default="results/runs/24_generate_qwen_local+regrade-phi4_14b-20261220T051830457")
    a = ap.parse_args()
    cfg = load_config(a.config)
    pipe = Pipeline(cfg, with_generator=False)
    rr = pipe.retriever                      # CrossEncoderReranker(HybridRetriever([bm25, dense]))
    hyb = rr.base
    bm25, dense = hyb.retrievers
    by_doc: dict[str, list] = {}
    for c in pipe.chunks:
        by_doc.setdefault(c.doc_id, []).append(c)
    ans = {json.loads(l)["question_id"]: json.loads(l)
           for l in (Path(a.answers) / "per_question.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    overrides = json.loads(OVERRIDES.read_text(encoding="utf-8")) if OVERRIDES.exists() else {}
    qs = [q for q in load_questions(cfg["eval"]["questions"], cfg["data"].get("source_types"),
                                    corpus_doc_ids=set(pipe.docs)) if q.answerable]
    rows = []
    for i, q in enumerate(qs):
        hb, hd = bm25.search(q.question, 300), dense.search(q.question, 300)
        hh = hyb.search(q.question, 100)
        cands = hh[: rr.candidates]
        scores = rr.model.predict([(q.question, h.chunk.render()) for h in cands])
        final = [h for h, _ in sorted(zip(cands, scores), key=lambda x: -x[1])]
        tenth = sorted(scores, reverse=True)[min(9, len(scores) - 1)]
        top_docs = dedupe_docs([h.chunk.doc_id for h in final])
        noise = {d for d in top_docs[:10] if pipe.docs[d].metadata.get("dataset_noise_document")}
        target = q.gold_answer + " " + " ".join(q.answer_facts)
        # the gold doc that ranks worst decides the miss; report it
        per_gold = []
        for g in q.expected_doc_ids:
            chunks = by_doc.get(g, [])
            best = max(chunks, key=lambda c: overlap(target, c.render())) if chunks else None
            ce = float(rr.model.predict([(q.question, best.render())])[0]) if best else float("nan")
            per_gold.append(dict(
                gold=g, final_rank=doc_rank(final, g), hybrid_rank=doc_rank(hh, g), bm25_rank=doc_rank(hb, g),
                dense_rank=doc_rank(hd, g), gold_title=pipe.docs[g].title[:90], gold_source=pipe.docs[g].source_type,
                gold_words=len(pipe.docs[g].text.split()), gold_n_chunks=len(chunks),
                answer_chunk_idx=int(best.chunk_id.split("::")[1]) if best else -1,
                answer_chunk_final_rank=chunk_rank(final, best.chunk_id) if best else NOT_FOUND,
                answer_chunk_ce=round(ce, 3), ce_beats_10th=bool(ce > tenth),
                q_overlap=round(overlap(q.question, best.render()), 2) if best else 0.0,
            ))
        worst = max(per_gold, key=lambda d: d["final_rank"])
        r10 = sum(d["final_rank"] <= 10 for d in per_gold) / len(per_gold)
        first_gold = min(d["final_rank"] for d in per_gold)
        a_row = ans.get(q.question_id, {})
        cited = {c.split("::")[0] for c in a_row.get("cited", [])}
        gdoc = pipe.docs[worst["gold"]]
        above = top_docs[: min(worst["final_rank"] - 1, 10)]
        similar = [d for d in above if gdoc.source_type != "slack" and pipe.docs[d].source_type != "slack"
                   and title_sim(gdoc.title, pipe.docs[d].title) >= 0.3]
        row = dict(
            question_id=q.question_id, question_type=q.question_type, question=q.question,
            n_gold=len(q.expected_doc_ids), **{"recall@10": round(r10, 3)}, **worst,
            similar_doc_above=" | ".join(pipe.docs[d].title[:60] for d in similar),
            noise_above_gold=any(top_docs.index(d) + 1 < first_gold for d in noise),
            top3=" | ".join(f"{pipe.docs[d].source_type}:{pipe.docs[d].title[:50]}" for d in top_docs[:3]),
            correct=a_row.get("correct", ""), completeness=a_row.get("completeness", ""),
            refused=bool(a_row.get("refused")), hedged=bool(HEDGE.search((a_row.get("answer") or "")[:400])), cited_gold=bool(cited & set(q.expected_doc_ids)),
            judge_reasoning=(a_row.get("judge_reasoning") or "")[:300],
        )
        row["stage"], row["cause"] = classify(row)
        row["auto_cause"], row["note"] = row["cause"], ""
        if q.question_id in overrides:
            o = overrides[q.question_id]
            row["cause"], row["note"] = o.get("cause", row["cause"]), o.get("note", "")
            row["stage"] = o.get("stage", row["stage"])
        rows.append(row)
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{len(qs)}", flush=True)
    OUT.parent.mkdir(exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} answerable questions -> {OUT}")
    print("stage:", dict(Counter(r["stage"] for r in rows)))
    print("cause:", dict(Counter(r["cause"] for r in rows if r["cause"])))
    for t in sorted({r["question_type"] for r in rows}):
        print(f"  {t:26s}", dict(Counter(r["cause"] or "ok" for r in rows if r["question_type"] == t)))
    print("noise doc above gold:", sum(r["noise_above_gold"] for r in rows))


if __name__ == "__main__":
    main()
