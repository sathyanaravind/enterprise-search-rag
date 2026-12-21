"""Why does dense retrieval lose to BM25 here? Breakdown from the cached retrieval runs.

    python scripts/analyze_dense_failures.py --collection enterprise_rag_10k --out data/runs/enterprise_rag_10k/dense_failures.md

Reads data/runs/<collection>/candidates.jsonl (written by retrieval_eval candidates),
so it needs no models and no Qdrant. For the held-out test split it reports:
  1. Recall@10 by question type, dense vs BM25 - is the gap everywhere, or concentrated?
  2. Where the gold document landed - a near miss (rank 11-30) or nowhere in the top 100 chunks?
  3. A few questions BM25 gets in its top 3 and dense misses, with dense's #1 pick,
     so a human can see WHAT dense retrieves instead.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import PROJECT_ROOT  # noqa: E402

SPLITS = PROJECT_ROOT / "data/splits"


def doc_rank(chunk_list: list, gold: list[str]) -> int | None:
    """Rank of the first gold DOCUMENT, after collapsing chunks to unique docs (1-based)."""
    seen: list[str] = []
    for _pid, doc_id in chunk_list:
        if doc_id not in seen:
            seen.append(doc_id)
    ranks = [seen.index(g) + 1 for g in gold if g in seen]
    return min(ranks) if ranks else None


def bucket(rank: int | None) -> str:
    if rank is None:
        return "not in top 100 chunks"
    return "1-10" if rank <= 10 else "11-30" if rank <= 30 else "31+"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--collection", default="enterprise_rag_10k")
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args()

    run = PROJECT_ROOT / "data/runs" / a.collection
    qs = {q["question_id"]: q for q in map(json.loads, (SPLITS / "questions_all.jsonl").open())}
    test = set(json.loads((SPLITS / "split_manifest.json").read_text())["test"]["question_ids"])
    cands = [json.loads(l) for l in (run / "candidates.jsonl").open()]
    chunks = {}
    if (run / "chunks.jsonl").exists():
        chunks = {c["pid"]: c for c in map(json.loads, (run / "chunks.jsonl").open())}

    by_type = collections.defaultdict(lambda: {"dense": [], "bm25": []})
    depth = {"dense": collections.Counter(), "bm25": collections.Counter()}
    examples = []
    for c in cands:
        q = qs[c["question_id"]]
        if c["question_id"] not in test or not q["expected_doc_ids"]:
            continue
        gold = q["expected_doc_ids"]
        rd, rb = doc_rank(c["dense"], gold), doc_rank(c["sparse"], gold)  # "sparse" = BM25 leg
        for leg, r in (("dense", rd), ("bm25", rb)):
            by_type[q["question_type"]][leg].append(r is not None and r <= 10)
            depth[leg][bucket(r)] += 1
        if (rd is None or rd > 10) and rb and rb <= 3 and len(examples) < 6:
            top = chunks.get(c["dense"][0][0], {}).get("text", "")
            examples.append((q["question_type"], q["question"], rd, rb, top.split("\n", 1)[0][:110]))

    n = sum(len(v["dense"]) for v in by_type.values())
    lines = [f"## Dense vs BM25 failure analysis - `{a.collection}`, test split ({n} questions with gold docs)",
             "", "### Recall@10 by question type", "", "| Type | n | dense | BM25 | gap |", "|---|---|---|---|---|"]
    for t, v in sorted(by_type.items(), key=lambda kv: -len(kv[1]["dense"])):
        k = len(v["dense"])
        d, b = 100 * sum(v["dense"]) / k, 100 * sum(v["bm25"]) / k
        lines.append(f"| {t} | {k} | {d:.1f} | {b:.1f} | {b - d:+.1f} |")
    lines += ["", "### Where the first gold document landed", "",
              "| Rank | dense | BM25 |", "|---|---|---|"]
    for bk in ("1-10", "11-30", "31+", "not in top 100 chunks"):
        lines.append(f"| {bk} | {depth['dense'][bk]} | {depth['bm25'][bk]} |")
    lines += ["", "### Examples: BM25 top-3, dense misses the top 10", ""]
    for t, qtext, rd, rb, top in examples:
        lines.append(f"- **{t}** (dense rank {rd or '>100 chunks'}, BM25 rank {rb}): {qtext}  \n"
                     f"  dense #1 was: `{top}`")
    text = "\n".join(lines)
    print(text)
    if a.out:
        a.out.write_text(text + "\n", encoding="utf-8")
        print(f"\nwrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
