"""End-to-end test of the LangGraph pipeline on two contrasting questions.

    python scripts/test_graph.py

Picks one answerable question and one `info_not_found` question from the dev
sample, so you can see both branches of the gate actually fire.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import settings  # noqa: E402
from src.graph.workflow import answer_question  # noqa: E402


def run(q: dict) -> dict:
    expected = set(q["expected_doc_ids"])
    print("=" * 78)
    print(f"[{q['question_type']}] {q['question_id']}")
    print(f"Q: {q['question']}")
    print(f"expected docs: {sorted(expected) or '[] (unanswerable)'}")

    state = answer_question(q["question"])
    reranked = state.get("reranked", [])

    print(f"\nretrieved {len(state.get('retrieved', []))} chunks -> kept {len(reranked)} unique docs")
    for i, h in enumerate(reranked, 1):
        mark = "HIT " if h.doc_id in expected else "    "
        print(f"  {mark}{i}. score={h.score:+.3f} [{h.source_type}] {h.title[:56]}  {h.doc_id}")

    gate = "REFUSE" if state.get("refused") else "GENERATE"
    print(f"\ntop_rerank_score = {state.get('top_score'):+.3f}  "
          f"threshold = {settings.rerank_score_threshold:+.3f}  -> {gate}")
    print(f"\nANSWER:\n{state.get('answer')}")
    print(f"\ncited doc_ids : {state.get('cited_doc_ids')}")
    print(f"timings (ms)  : {state.get('timings_ms')}")

    if expected:
        found = {h.doc_id for h in reranked} & expected
        print(f"recall@{len(reranked)}  : {len(found)}/{len(expected)}")
    print()
    return state


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--normal-id", default=None, help="question_id to use as the answerable case.")
    args = p.parse_args()

    questions = [json.loads(l) for l in settings.dev_questions_path.open(encoding="utf-8")]
    by_id = {q["question_id"]: q for q in questions}

    if args.normal_id:
        normal = by_id[args.normal_id]
    else:
        # A question with exactly one expected doc is the clearest positive case.
        normal = next(q for q in questions
                      if q["question_type"] == "basic" and len(q["expected_doc_ids"]) == 1)
    inf = next(q for q in questions if q["question_type"] == "info_not_found")

    print("\n######## 1. NORMAL (answerable) question ########\n")
    s1 = run(normal)
    print("\n######## 2. INFO NOT FOUND (unanswerable) question ########\n")
    s2 = run(inf)

    print("=" * 78)
    print("SUMMARY")
    print(f"  normal question          -> refused={s1.get('refused')}  (want False)")
    print(f"  info_not_found question  -> refused={s2.get('refused')}  (want True)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
