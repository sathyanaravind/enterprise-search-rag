"""Benchmark the system on data/dev_questions.jsonl, before vs after.

    python -m src.eval.run_eval --mode full_system --limit 10
    python -m src.eval.run_eval --mode dense_only    --limit 10
    python -m src.eval.run_eval --mode both --limit 10 --out results.md

Modes
  dense_only    dense vector search -> top 6 docs -> generate.  No BM25, no
                reranker, no refusal gate: the naive baseline.
  full_system   the live pipeline: RETRIEVAL_MODE search (bm25, or dense+BM25+RRF)
                top 30 -> RERANKER_MODEL top 6 -> refusal gate -> generate.
                (Named hybrid_rerank in result files from before the switch to BM25.)
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import time
from pathlib import Path

from tqdm import tqdm

from src.config import settings
from src.eval.judge import judge_answer
from src.graph.prompts import REFUSAL_MESSAGE, SYSTEM_PROMPT, USER_TEMPLATE, build_context
from src.graph.workflow import answer_question
from src.retrieval.store import dense_search

INFO_NOT_FOUND = "info_not_found"
MODES = ("dense_only", "full_system")


def _generate(question: str, hits) -> str:
    """Plain generation for the baseline mode (no gate in front of it)."""
    from openai import OpenAI

    client = OpenAI(base_url=settings.ollama_base_url, api_key=settings.ollama_api_key,
                    timeout=settings.llm_timeout_s)
    resp = client.chat.completions.create(
        model=settings.ollama_model,
        temperature=settings.llm_temperature,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_TEMPLATE.format(
                context=build_context(hits), question=question)},
        ],
    )
    return (resp.choices[0].message.content or "").strip()


# Phrases a model uses when it declines. Matched only against the OPENING of an
# answer, never the whole body - see _looks_like_refusal.
_REFUSAL_CUES = (
    "could not find", "couldn't find", "not found in", "no information",
    "does not contain", "doesn't contain", "not stated in", "cannot be answered",
    "can't be answered", "not fully answerable", "insufficient information",
    "not enough information", "do not contain", "don't contain",
    "unable to answer", "not specified in", "not mentioned in",
    "not explicitly provided", "not explicitly stated", "does not provide",
)

# A hedge followed by one of these is a preamble, not a refusal: the model is
# about to answer anyway.
_PIVOTS = (
    "however", "that said", "nevertheless", "nonetheless",
    "based on the information available", "we can infer", "it is implied",
    "it can be inferred", "from what is available",
)

# Sentence boundary: punctuation followed by whitespace, so "0.5s" never splits.
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


def _looks_like_refusal(answer: str) -> bool:
    """Did the answer decline to answer?

    The gated path returns a fixed string, so that case is exact. The baseline
    has no gate, but the system prompt still lets the model admit a gap, and we
    must give it credit for doing so - otherwise the comparison is rigged.

    Why this is not a plain substring search over the whole answer: it used to
    be, and it scored a 1,110-character answer that confidently invented GL codes
    as a correct refusal, because the words "not specified in" appeared in a
    hedge 700 characters in. A real refusal *leads* with the decline and then
    stops, so the cue has to land in the FIRST SENTENCE - a window of characters
    is not enough, because a short answer that states a fact and then notes a
    gap ("The limit is 30s. The retry count is not specified in the docs.") is
    an answer, not a refusal. A contrastive pivot anywhere after the decline
    ("However, based on the information available, we can infer...") means the
    model hedged and then answered regardless.
    """
    text = (answer or "").strip()
    if text == REFUSAL_MESSAGE:
        return True
    if not text:
        return False

    low = text.lower()
    first_sentence = _SENTENCE_SPLIT.split(low, maxsplit=1)[0]
    if not any(c in first_sentence for c in _REFUSAL_CUES):
        return False
    return not any(pv in low for pv in _PIVOTS)


def run_one(q: dict, mode: str, rerank_k: int) -> dict:
    """Run a single question through one mode and collect raw outcomes."""
    t0 = time.perf_counter()
    if mode == "full_system":
        state = answer_question(q["question"], rerank_k=rerank_k)
        retrieved = [h.doc_id for h in state.get("reranked", [])]
        answer, refused = state.get("answer", ""), bool(state.get("refused"))
    else:
        # Fair comparison: give the baseline the SAME candidate budget (top 30
        # chunks) and the SAME output size (6 unique doc_ids) as the hybrid path.
        # Asking dense_search for only 6 chunks looks equivalent but is not -
        # several chunks come from one document, so it would return ~4 unique
        # docs: handicapped on recall, and flattered on "invalid extra docs"
        # simply for naming fewer documents.
        hits = dense_search(q["question"], top_k=settings.retrieve_top_k)
        seen, retrieved_hits = set(), []
        for h in hits:
            if h.doc_id not in seen:
                seen.add(h.doc_id)
                retrieved_hits.append(h)
            if len(retrieved_hits) >= rerank_k:
                break
        retrieved = [h.doc_id for h in retrieved_hits]
        answer, refused = _generate(q["question"], retrieved_hits), False

    expected = set(q["expected_doc_ids"])
    got = set(retrieved)
    return {
        "question_id": q["question_id"],
        "question_type": q["question_type"],
        "expected": sorted(expected),
        "retrieved": retrieved,
        "n_expected_found": len(expected & got),
        "n_expected": len(expected),
        "n_invalid_extra": len(got - expected),
        "answer": answer,
        "refused": refused or _looks_like_refusal(answer),
        "latency_s": round(time.perf_counter() - t0, 2),
    }


def aggregate(rows: list[dict], judged: bool) -> dict:
    """Turn per-question outcomes into the headline metrics."""
    # Recall only makes sense where documents were actually expected.
    answerable = [r for r in rows if r["n_expected"] > 0]
    recalls = [r["n_expected_found"] / r["n_expected"] for r in answerable]

    # Refusal is graded ONLY on info_not_found. `high_level` questions also have
    # no expected_doc_ids but ARE answerable, so keying on "no expected docs"
    # would wrongly reward refusing them.
    inf = [r for r in rows if r["question_type"] == INFO_NOT_FOUND]
    ans = [r for r in rows if r["question_type"] != INFO_NOT_FOUND]

    out = {
        "n": len(rows),
        "recall_at_k": statistics.fmean(recalls) if recalls else 0.0,
        "n_answerable": len(answerable),
        "invalid_extra_docs": statistics.fmean([r["n_invalid_extra"] for r in rows]) if rows else 0.0,
        "refusal_accuracy": statistics.fmean([1.0 if r["refused"] else 0.0 for r in inf]) if inf else None,
        "n_info_not_found": len(inf),
        # The mirror-image error: refusing a question that *was* answerable.
        "false_refusal_rate": statistics.fmean([1.0 if r["refused"] else 0.0 for r in ans]) if ans else None,
        # Skip gate refusals (cached_eval rows with "gated": they never call the LLM,
        # so their 0 s would make the model look faster than it is).
        "p50_latency_s": statistics.median([r["latency_s"] for r in rows if not r.get("gated")] or [0.0]),
    }
    # Rule-based citation checks (rows from src/eval/cached_eval.py carry "cited").
    # Measured only on questions the model actually answered.
    answered = [r for r in rows if "cited" in r and not r["refused"]]
    if answered:
        out["n_answered"] = len(answered)
        out["cite_rate"] = statistics.fmean([1.0 if r["cited"] else 0.0 for r in answered])
        out["fake_cite_rate"] = statistics.fmean(
            [1.0 if r["n_cited_not_in_context"] else 0.0 for r in answered])
        ans_gold = [r for r in answered if r["n_expected"] > 0]
        out["cited_gold_rate"] = (statistics.fmean([1.0 if r["cited_gold"] else 0.0 for r in ans_gold])
                                  if ans_gold else None)
    if judged:
        out["correctness"] = statistics.fmean([r["correctness"] for r in rows])
        out["completeness"] = statistics.fmean([r["completeness"] for r in rows])
        out["overall"] = statistics.fmean([r["overall"] for r in rows])
    return out


def _pct(v) -> str:
    return "n/a" if v is None else f"{v * 100:.1f}%"


def markdown_table(results: dict[str, dict], rerank_k: int, judged: bool) -> str:
    modes = list(results)
    head = "| Metric | " + " | ".join(f"`{m}`" for m in modes) + " |"
    sep = "|---|" + "|".join(["---"] * len(modes)) + "|"
    rows = [
        (f"**Document Recall@{rerank_k}**", lambda r: _pct(r["recall_at_k"])),
        ("**Invalid Extra Docs** (mean/question, lower is better)", lambda r: f"{r['invalid_extra_docs']:.2f}"),
        (f"**Refusal Accuracy** (`info_not_found`, n={results[modes[0]]['n_info_not_found']})",
         lambda r: _pct(r["refusal_accuracy"])),
        ("False Refusal Rate (answerable, lower is better)", lambda r: _pct(r["false_refusal_rate"])),
    ]
    if judged:
        rows += [
            ("Answer Correctness (judge)", lambda r: f"{r['correctness']:.3f}"),
            ("Answer Completeness (judge)", lambda r: f"{r['completeness']:.3f}"),
            ("**Overall** (correctness x completeness)", lambda r: f"{r['overall']:.3f}"),
        ]
    if all("cite_rate" in results[m] for m in modes):
        rows += [
            ("Answers with a citation (rule-based)", lambda r: _pct(r["cite_rate"])),
            ("Answers citing a doc NOT in context (lower is better)", lambda r: _pct(r["fake_cite_rate"])),
            ("Answers citing a correct (gold) doc", lambda r: _pct(r["cited_gold_rate"])),
        ]
    rows.append(("P50 latency / question", lambda r: f"{r['p50_latency_s']:.2f}s"))

    lines = [head, sep]
    for label, fn in rows:
        lines.append(f"| {label} | " + " | ".join(fn(results[m]) for m in modes) + " |")

    n = results[modes[0]]["n"]
    meta = (
        f"\n_Questions: {n} (of which {results[modes[0]]['n_info_not_found']} `info_not_found`, "
        f"{results[modes[0]]['n_answerable']} with expected documents). "
        f"Embeddings `{settings.embedding_model}`, reranker `{settings.reranker_model}`, "
        f"LLM `{settings.ollama_model}`, judge `{settings.judge_model}`._"
    )
    return "\n".join(lines) + "\n" + meta


def main() -> int:
    p = argparse.ArgumentParser(description="Evaluate the RAG system.")
    p.add_argument("--mode", choices=[*MODES, "both"], default="full_system")
    p.add_argument("--limit", type=int, default=10, help="How many questions to score.")
    p.add_argument("--rerank-k", type=int, default=settings.rerank_top_k)
    p.add_argument("--no-judge", action="store_true", help="Skip the LLM judge (retrieval metrics only).")
    p.add_argument("--questions", type=Path, default=settings.dev_questions_path)
    p.add_argument("--out", type=Path, default=None, help="Write the Markdown table here.")
    p.add_argument("--details", type=Path, default=None, help="Write per-question JSONL here.")
    args = p.parse_args()

    questions = [json.loads(l) for l in args.questions.open(encoding="utf-8")]
    if args.limit:
        # Take a spread across question types rather than the first N of one type.
        questions = sorted(questions, key=lambda q: (q["question_type"], q["question_id"]))
        step = max(1, len(questions) // args.limit)
        questions = questions[::step][: args.limit]

    judged = not args.no_judge
    modes = list(MODES) if args.mode == "both" else [args.mode]
    results, all_rows = {}, []

    # Write per-question rows as they are produced, not at the end. A 25-question
    # two-mode run takes over an hour, and anything that kills the process late
    # (a transient model download failure, Ctrl-C, a laptop sleeping) used to
    # discard every completed question with it. Streaming the JSONL means the raw
    # results survive and the table can be recomputed from the file.
    details_fh = args.details.open("w", encoding="utf-8") if args.details else None
    try:
        for mode in modes:
            print(f"\n=== mode: {mode} ({len(questions)} questions) ===")
            rows = []
            for q in tqdm(questions, desc=mode, unit="q"):
                row = run_one(q, mode, args.rerank_k)
                if judged:
                    # Answerability is a property of the QUESTION, so the judge is
                    # told it explicitly; it must not infer it from the answer.
                    row.update(judge_answer(
                        q["question"], q["gold_answer"], q.get("answer_facts") or [],
                        row["answer"], unanswerable=q["question_type"] == INFO_NOT_FOUND,
                    ))
                row["mode"] = mode
                rows.append(row)
                if details_fh:
                    details_fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    details_fh.flush()  # survive a hard kill, not just a clean exit
            results[mode] = aggregate(rows, judged)
            all_rows.extend(rows)
    finally:
        if details_fh:
            details_fh.close()

    table = markdown_table(results, args.rerank_k, judged)
    print("\n" + table)

    if args.out:
        args.out.write_text(f"## RAG evaluation ({len(questions)} questions)\n\n{table}\n", encoding="utf-8")
        print(f"\nwrote {args.out}")
    if args.details:
        print(f"wrote {args.details} ({len(all_rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
