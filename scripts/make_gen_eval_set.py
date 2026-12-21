"""Build the generation-eval question set from the held-out TEST split.

    python scripts/make_gen_eval_set.py --n 60

Why not just take every Nth question: the test split has only 8 `info_not_found`
questions out of 400, so a stratified sample of 60 would contain about one, and
refusal accuracy would again rest on a single coin flip. So all 8 are included,
and the remaining slots are filled proportionally across the other question
types. Refusal accuracy is still n=8 - that is all the benchmark's test split has.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=60)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=ROOT / "data/splits/gen_eval_test.jsonl")
    a = p.parse_args()

    manifest = json.loads((ROOT / "data/splits/split_manifest.json").read_text())
    test_ids = set(manifest["test"]["question_ids"])
    qs = [json.loads(l) for l in (ROOT / "data/splits/questions_all.jsonl").open(encoding="utf-8")]
    test = [q for q in qs if q["question_id"] in test_ids]

    rng = random.Random(a.seed)
    refusal = [q for q in test if q["question_type"] == "info_not_found"]
    by_type: dict[str, list[dict]] = {}
    for q in test:
        if q["question_type"] != "info_not_found":
            by_type.setdefault(q["question_type"], []).append(q)

    slots = a.n - len(refusal)
    total = sum(len(v) for v in by_type.values())
    share = {t: len(v) / total * slots for t, v in by_type.items()}
    take = {t: int(x) for t, x in share.items()}
    for t, _ in sorted(share.items(), key=lambda kv: kv[1] - int(kv[1]), reverse=True)[: slots - sum(take.values())]:
        take[t] += 1

    chosen = list(refusal)
    for t, rows in sorted(by_type.items()):
        chosen += rng.sample(rows, take[t])
    chosen.sort(key=lambda q: q["question_id"])

    a.out.write_text("".join(json.dumps(q, ensure_ascii=False) + "\n" for q in chosen), encoding="utf-8")
    from collections import Counter
    print(f"wrote {len(chosen)} test questions -> {a.out}")
    print(dict(Counter(q["question_type"] for q in chosen)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
