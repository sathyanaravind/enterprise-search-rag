"""Grade already-generated answers in a separate pass, then compare runs side by side.

    # 1) generate answers WITHOUT judging (only the answer model is loaded):
    OLLAMA_MODEL=gemma3:4b python -m src.eval.run_eval --mode full_system --no-judge \
        --limit 0 --questions data/splits/bakeoff12.jsonl --details runs/gemma.jsonl
    # 2) grade every run with ONE judge, then print a comparison table:
    JUDGE_MODEL=qwen2.5:7b python scripts/judge_details.py runs/gemma.jsonl runs/qwen.jsonl --out cmp.md

Why a separate pass: on a 16 GB laptop Ollama cannot keep the answer model and
the judge model in memory together, so judging inline swapped models on EVERY
question (20-50 s reload each time). That doubled the run and polluted the
latency numbers. Splitting the phases keeps one model loaded at a time.

Rows that already have a judge score are left alone, so re-running is cheap.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from tqdm import tqdm

# Same as the other scripts: make `src` importable when run as `python scripts/...`.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import PROJECT_ROOT, settings
from src.eval.judge import judge_answer
from src.eval.run_eval import INFO_NOT_FOUND, aggregate, markdown_table


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("details", nargs="+", type=Path, help="per-question JSONL files written by run_eval --details")
    p.add_argument("--questions", type=Path, default=PROJECT_ROOT / "data/splits/questions_all.jsonl",
                   help="where the gold answers live (looked up by question_id)")
    p.add_argument("--out", type=Path, default=None, help="write the comparison table here")
    p.add_argument("--by-mode", action="store_true",
                   help="one column per mode (dense_only / full_system) instead of one per file")
    a = p.parse_args()

    gold = {q["question_id"]: q for q in map(json.loads, a.questions.open(encoding="utf-8"))}
    results = {}
    for path in a.details:
        rows = [json.loads(l) for l in path.open(encoding="utf-8")]
        for r in tqdm(rows, desc=f"judge:{path.stem}", unit="q"):
            if "overall" in r:  # already graded
                continue
            q = gold[r["question_id"]]
            r.update(judge_answer(q["question"], q["gold_answer"], q.get("answer_facts") or [],
                                  r["answer"], unanswerable=q["question_type"] == INFO_NOT_FOUND))
        # Write the scores back next to the answers, so nothing is graded twice.
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        if a.by_mode:
            for mode in sorted({r["mode"] for r in rows}):
                results[mode] = aggregate([r for r in rows if r["mode"] == mode], judged=True)
        else:
            results[path.stem] = aggregate(rows, judged=True)
        errors = sum(1 for r in rows if str(r.get("reason", "")).startswith("judge error"))
        if errors:
            print(f"WARNING {path.name}: {errors} judge call(s) failed and were scored 0")

    table = markdown_table(results, settings.rerank_top_k, judged=True)
    table = table.rsplit("\n", 1)[0] + f"\n\n_Judge `{settings.judge_model}` for every column._"
    print("\n" + table)
    if a.out:
        a.out.write_text(table + "\n", encoding="utf-8")
        print(f"\nwrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
