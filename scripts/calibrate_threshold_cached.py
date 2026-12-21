"""Calibrate the refusal threshold for ANY retrieval config from cached scores.

    QDRANT_COLLECTION=enterprise_rag_10k python scripts/calibrate_threshold_cached.py \
        --config bm25+bge-base --out data/runs/enterprise_rag_10k/threshold_bm25+bge-base.json

Why: each reranker scores on its own scale (MiniLM logits are not bge logits), so a
threshold never transfers between rerankers. The gate uses the top reranker score
over the retrieved pool, and retrieval_eval already cached exactly that for every
question - so this needs no Qdrant and no model, and runs in seconds.

Chosen on the 100 DEV questions only (same rule as calibrate_threshold.py). The
held-out test split is then reported for information, never used to choose.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from calibrate_threshold import INFO_NOT_FOUND, choose_threshold  # noqa: E402
from src.eval.retrieval_eval import build_rankings, load_questions, load_rerank_scores, run_dir  # noqa: E402


def top_scores(config: str) -> dict[str, float]:
    """question_id -> top reranker score under `config` (e.g. 'bm25+bge-base')."""
    reranker = config.split("+", 1)[1]
    scores, _ = load_rerank_scores(run_dir() / f"rerank_{reranker}.jsonl")
    out = {}
    for l in (run_dir() / "candidates.jsonl").open(encoding="utf-8"):
        row = json.loads(l)
        # pid2doc only matters for document rankings; the top score is per chunk.
        pid2doc = {p: d for p, d in row["dense"] + row["sparse"]}
        r = build_rankings(row, pid2doc, {reranker: scores.get(row["question_id"], {})})
        if config in r:
            out[row["question_id"]] = r[config]["top_score"]
    return out


def rates(t: float, pos: list[float], neg: list[float]) -> str:
    fr = sum(s < t for s in pos) / len(pos)
    ra = sum(s < t for s in neg) / len(neg)
    return f"refusal accuracy {ra:.1%} (n={len(neg)}), false refusal {fr:.1%} (n={len(pos)})"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, help="A reranked config, e.g. hybrid_k2+minilm")
    p.add_argument("--max-false-refusal", type=float, default=0.10)
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args()

    qs, split = load_questions()
    ts = top_scores(a.config)
    pops = {}
    for sp in ("dev", "test"):
        sub = [q for q in qs if split.get(q["question_id"]) == sp and q["question_id"] in ts]
        pops[sp] = ([ts[q["question_id"]] for q in sub if q["question_type"] != INFO_NOT_FOUND],
                    [ts[q["question_id"]] for q in sub if q["question_type"] == INFO_NOT_FOUND])

    best, curve = choose_threshold(*pops["dev"], a.max_false_refusal)
    t = best["threshold"]
    print(f"[{a.config}] threshold chosen on dev: {t:+.3f}")
    print(f"  dev : {rates(t, *pops['dev'])}")
    print(f"  test: {rates(t, *pops['test'])}   <- held out, information only")
    if a.out:
        a.out.write_text(json.dumps({"config": a.config, "best": best, "curve": curve,
                                     "test_at_threshold": rates(t, *pops["test"])}, indent=2),
                         encoding="utf-8")
        print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
