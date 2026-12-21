"""Generation eval in two stages, so the LLM gets the whole laptop to itself.

    # 1) retrieve once (needs Qdrant + embedder + reranker), then exit:
    QDRANT_COLLECTION=enterprise_rag_10k python -m src.eval.cached_eval retrieve
    # 2) answer from the cache (needs ONLY Ollama), once per model:
    OLLAMA_MODEL=gemma3:4b python -m src.eval.cached_eval answer --out runs/gemma.jsonl
    # 3) grade with one judge:  python scripts/judge_details.py runs/*.jsonl

Why split it
------------
On a 16 GB laptop, run_eval kept the embedder, the reranker and the Qdrant index
in memory while the LLM ran, and the machine ran out of RAM: swap filled up and
Ollama started evicting models. Retrieval does not depend on which LLM answers,
so it is done ONCE and saved. That also guarantees every model is shown exactly
the same chunks, which is what makes a model comparison fair.

Faithfulness: stage 1 calls the real graph nodes (retrieve -> rerank -> gate),
and stage 2 uses the real prompt, so answers match what the live system gives.
What this does NOT measure is end-to-end latency - see scripts/latency_test.py.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

from tqdm import tqdm

from src.config import PROJECT_ROOT, settings
from src.eval.run_eval import MODES, _looks_like_refusal
from src.graph.prompts import REFUSAL_MESSAGE, SYSTEM_PROMPT, USER_TEMPLATE, build_context
from src.retrieval.store import Hit

DEFAULT_QUESTIONS = PROJECT_ROOT / "data/splits/gen_eval_test.jsonl"
DOC_ID = re.compile(r"dsid_[0-9a-f]{32}")  # every doc_id in this benchmark has this shape


def cache_path() -> Path:
    return PROJECT_ROOT / "data/runs" / settings.qdrant_collection / "context_cache.jsonl"


# ------------------------------------------------------------- stage 1 ----

def _dense_hits(question: str, rerank_k: int) -> list[Hit]:
    """The dense_only baseline, identical to run_eval.run_one: top 30 chunks -> 6 unique docs."""
    from src.retrieval.store import dense_search

    seen, out = set(), []
    for h in dense_search(question, top_k=settings.retrieve_top_k):
        if h.doc_id not in seen:
            seen.add(h.doc_id)
            out.append(h)
        if len(out) >= rerank_k:
            break
    return out


def stage_retrieve(questions: list[dict], rerank_k: int) -> None:
    from src.graph.workflow import gate, rerank, retrieve
    from src.retrieval.store import close_client

    threshold = settings.rerank_score_threshold
    path = cache_path()
    with path.open("w", encoding="utf-8") as fh:
        for q in tqdm(questions, desc="retrieve", unit="q"):
            for mode in MODES:
                t0 = time.perf_counter()
                if mode == "full_system":
                    # The real graph nodes, called in order - same as the live system.
                    st = {"question": q["question"], "top_k": settings.retrieve_top_k,
                          "rerank_k": rerank_k, "threshold": threshold}
                    st.update(retrieve(st))
                    st.update(rerank(st))
                    hits, gated = st["reranked"], gate(st) == "refuse"
                    top = st["top_score"]
                else:
                    hits, gated, top = _dense_hits(q["question"], rerank_k), False, None
                fh.write(json.dumps({
                    "question_id": q["question_id"], "mode": mode, "gated": gated,
                    "top_score": top, "threshold": threshold,
                    "retrieval_s": round(time.perf_counter() - t0, 2),
                    "hits": [h.__dict__ for h in hits],
                }, ensure_ascii=False) + "\n")
    close_client()  # release Qdrant's file lock and memory before any LLM runs
    print(f"wrote {path}  (threshold {threshold})")


# ------------------------------------------------------------- stage 2 ----

def _llm_client():
    from openai import OpenAI
    return OpenAI(base_url=settings.ollama_base_url, api_key=settings.ollama_api_key,
                  timeout=settings.llm_timeout_s)


def _ask(client, question: str, hits: list[Hit]) -> str:
    resp = client.chat.completions.create(
        model=settings.ollama_model,
        temperature=settings.llm_temperature,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_TEMPLATE.format(context=build_context(hits), question=question)},
        ],
    )
    return (resp.choices[0].message.content or "").strip()


def stage_answer(questions: list[dict], modes: list[str], out: Path) -> None:
    by_key = {(r["question_id"], r["mode"]): r
              for r in map(json.loads, cache_path().open(encoding="utf-8"))}
    done = set()
    if out.exists():  # resumable: a crash or a sleeping laptop loses nothing
        done = {(r["question_id"], r["mode"]) for r in map(json.loads, out.open(encoding="utf-8"))}

    client = _llm_client()
    # Warm-up: load the model BEFORE timing anything, so question #1 is not
    # charged with the 10-50 s it takes Ollama to load weights into memory.
    t0 = time.perf_counter()
    client.chat.completions.create(model=settings.ollama_model, max_tokens=1,
                                   messages=[{"role": "user", "content": "OK"}])
    print(f"model {settings.ollama_model} loaded in {time.perf_counter() - t0:.1f}s (not counted)")

    with out.open("a", encoding="utf-8") as fh:
        for mode in modes:
            todo = [q for q in questions if (q["question_id"], mode) not in done]
            for q in tqdm(todo, desc=f"{settings.ollama_model}:{mode}", unit="q"):
                c = by_key[(q["question_id"], mode)]
                hits = [Hit(**h) for h in c["hits"]]
                t0 = time.perf_counter()
                # The gate already decided at retrieval time: below threshold the
                # live system returns a fixed refusal with no LLM call at all.
                answer = REFUSAL_MESSAGE if c["gated"] else _ask(client, q["question"], hits)
                gen_s = round(time.perf_counter() - t0, 2)
                fh.write(json.dumps(score_row(q, mode, hits, answer, gen_s, c["gated"]),
                                    ensure_ascii=False) + "\n")
                fh.flush()


def score_row(q: dict, mode: str, hits: list[Hit], answer: str, gen_s: float, gated: bool) -> dict:
    """Same fields as run_eval.run_one (so aggregate() works), plus rule-based citation checks."""
    expected = set(q["expected_doc_ids"])
    retrieved = [h.doc_id for h in hits]
    got = set(retrieved)
    # Deterministic citation checks - no judge involved, so no judge bias.
    cited = sorted(set(DOC_ID.findall(answer)))
    return {
        "question_id": q["question_id"], "question_type": q["question_type"], "mode": mode,
        "model": settings.ollama_model,
        "expected": sorted(expected), "retrieved": retrieved,
        "n_expected_found": len(expected & got), "n_expected": len(expected),
        "n_invalid_extra": len(got - expected),
        "answer": answer,
        "refused": gated or _looks_like_refusal(answer),
        "gated": gated,
        # Generation time only (retrieval was cached); 0 when the gate refused.
        "latency_s": gen_s,
        "cited": cited,
        "n_cited_not_in_context": len(set(cited) - got),   # invented doc_ids = hallucinated sources
        "cited_gold": bool(set(cited) & expected),          # cited at least one correct document
    }


# ---------------------------------------------------------------- CLI ----

def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="stage", required=True)
    r = sub.add_parser("retrieve", help="stage 1: retrieve + rerank + gate for every question, save, exit")
    r.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    r.add_argument("--rerank-k", type=int, default=settings.rerank_top_k)
    a = sub.add_parser("answer", help="stage 2: answer from the cache with $OLLAMA_MODEL")
    a.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS,
                   help="must be a subset of the questions the cache was built from")
    a.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    a.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    questions = [json.loads(l) for l in args.questions.open(encoding="utf-8")]
    if args.stage == "retrieve":
        stage_retrieve(questions, args.rerank_k)
    else:
        stage_answer(questions, args.modes, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
