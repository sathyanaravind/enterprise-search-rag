"""Pick RERANK_SCORE_THRESHOLD from data instead of guessing it.

The gate refuses when the best reranked chunk scores below a threshold. A
cross-encoder emits unbounded logits whose useful range depends on the model AND
the corpus, so the only honest way to set the line is to measure both populations
on the dev set:

  * answerable questions      -> we want these ABOVE the line (answer them)
  * info_not_found questions  -> we want these BELOW the line (refuse them)

Then choose the cut that refuses the most unanswerable questions while wrongly
refusing at most --max-false-refusal of the answerable ones.

    python scripts/calibrate_threshold.py --limit 100

To calibrate a reranker from cached retrieval scores instead (no Qdrant, any
config), see scripts/calibrate_threshold_cached.py - it shares choose_threshold().
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tqdm import tqdm  # noqa: E402

from src.config import settings  # noqa: E402
from src.graph.workflow import rerank, retrieve  # noqa: E402

INFO_NOT_FOUND = "info_not_found"


def choose_threshold(pos: list[float], neg: list[float],
                     max_false_refusal: float) -> tuple[dict, list[dict]]:
    """Sweep every midpoint between observed scores; return (best, curve).

    pos = top scores of answerable questions (should be answered),
    neg = top scores of info_not_found questions (should be refused).
    """
    candidates = sorted({round(s, 3) for s in pos + neg})
    curve = []
    for i in range(len(candidates)):
        t = candidates[i] if i == 0 else (candidates[i - 1] + candidates[i]) / 2
        tpr = sum(1 for s in pos if s >= t) / len(pos) if pos else 0.0   # answered correctly
        tnr = sum(1 for s in neg if s < t) / len(neg) if neg else 0.0    # refused correctly
        curve.append({"threshold": round(t, 3), "answer_rate_on_answerable": round(tpr, 4),
                      "refusal_accuracy": round(tnr, 4),
                      "false_refusal_rate": round(1 - tpr, 4),
                      "balanced_accuracy": round((tpr + tnr) / 2, 4)})
    # Selection rule: maximise refusal accuracy, but never at the cost of wrongly
    # refusing more than `max_false_refusal` of answerable questions. Pure balanced
    # accuracy looks tempting and is a trap here: the dev set is 88 answerable vs 12
    # unanswerable, so it happily trades 28 wrong refusals for 12 right ones.
    feasible = [r for r in curve if r["false_refusal_rate"] <= max_false_refusal]
    best = max(feasible or curve, key=lambda r: (r["refusal_accuracy"], -r["false_refusal_rate"]))
    return best, curve


def top_score(question: str) -> float:
    """Run retrieve + rerank only — no LLM call, so this is cheap."""
    state = {"question": question, "top_k": settings.retrieve_top_k,
             "rerank_k": settings.rerank_top_k}
    state.update(retrieve(state))
    state.update(rerank(state))
    return float(state["top_score"])


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, default=100)
    p.add_argument("--max-false-refusal", type=float, default=0.10,
                   help="Largest share of ANSWERABLE questions we tolerate refusing.")
    p.add_argument("--out", type=Path, default=Path("data/threshold_calibration.json"))
    args = p.parse_args()

    questions = [json.loads(l) for l in settings.dev_questions_path.open(encoding="utf-8")][: args.limit]

    rows = []
    for q in tqdm(questions, desc="scoring", unit="q"):
        rows.append({
            "question_id": q["question_id"],
            "question_type": q["question_type"],
            "unanswerable": q["question_type"] == INFO_NOT_FOUND,
            "top_score": top_score(q["question"]),
        })

    pos = [r["top_score"] for r in rows if not r["unanswerable"]]   # should answer
    neg = [r["top_score"] for r in rows if r["unanswerable"]]        # should refuse

    def describe(name, xs):
        if not xs:
            print(f"  {name}: none")
            return
        xs = sorted(xs)
        print(f"  {name:<22} n={len(xs):3d}  min={xs[0]:+.2f}  p25={xs[len(xs)//4]:+.2f}  "
              f"median={statistics.median(xs):+.2f}  p75={xs[3*len(xs)//4]:+.2f}  max={xs[-1]:+.2f}")

    print("\n--- top reranker score distributions ---")
    describe("answerable", pos)
    describe("info_not_found", neg)

    best, curve = choose_threshold(pos, neg, args.max_false_refusal)

    print("\n--- tradeoff curve ---")
    print(f"  {'thresh':>8} {'answered':>10} {'refuse_acc':>12} {'false_refuse':>13}")
    for row in curve:
        if row["threshold"] % 1 < 0.08 or abs(row["threshold"]) < 3:
            print(f"  {row['threshold']:>8.2f} {row['answer_rate_on_answerable']*100:>9.1f}% "
                  f"{row['refusal_accuracy']*100:>11.1f}% {row['false_refusal_rate']*100:>12.1f}%")

    print(f"\n--- chosen (max refusal accuracy with false-refusal <= "
          f"{args.max_false_refusal:.0%}) ---")
    for key, v in best.items():
        print(f"  {key:<28} {v}")
    print(f"\n  current .env value: {settings.rerank_score_threshold:+.3f}")
    print(f"  suggested          : {best['threshold']:+.3f}")
    print(f"\n  -> set RERANK_SCORE_THRESHOLD={best['threshold']} in .env")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"best": best, "curve": curve, "scores": rows}, indent=2),
                        encoding="utf-8")
    print(f"  wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
