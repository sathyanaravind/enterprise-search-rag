"""Smoke-test hybrid retrieval against one question from the dev sample.

Run:  python scripts/test_search.py            # first question
      python scripts/test_search.py --index 3 --top-k 5
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import settings  # noqa: E402
from src.retrieval.store import hybrid_search  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--index", type=int, default=0, help="Which dev question to use.")
    p.add_argument("--question", type=str, default=None, help="Ask free text instead.")
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--filter-source-types", action="store_true",
                   help="Restrict to the question's own source_types.")
    args = p.parse_args()

    questions = [json.loads(l) for l in settings.dev_questions_path.open(encoding="utf-8")]
    q = questions[args.index]
    query = args.question or q["question"]
    expected = set(q["expected_doc_ids"])

    print(f"question_id : {q['question_id']}  ({q['question_type']})")
    print(f"question    : {query}")
    print(f"expected    : {sorted(expected) or '[] (nothing to find)'}\n")

    hits = hybrid_search(
        query,
        top_k=args.top_k,
        source_types=q["source_types"] if args.filter_source_types else None,
    )

    print(f"--- top {len(hits)} hybrid (dense + bm25, RRF) results ---")
    for i, h in enumerate(hits, 1):
        mark = "HIT " if h.doc_id in expected else "    "
        body = h.text.split("\n", 1)[-1].replace("\n", " ")[:120]
        print(f"{mark}{i}. rrf={h.score:.4f}  [{h.source_type}] {h.title[:62]}")
        print(f"       doc_id={h.doc_id} chunk={h.chunk_index}")
        print(f"       {body}...")

    found = {h.doc_id for h in hits} & expected
    if expected:
        print(f"\nrecall@{args.top_k}: {len(found)}/{len(expected)} expected documents retrieved")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
