"""Build the tiny local dev sample from `onyx-dot-app/EnterpriseRAG-Bench`.

Why this script exists
----------------------
The full `documents` split is ~512k rows / ~1.4 GB. Loading that on every dev
iteration would make Sprints 2-5 unbearably slow, so we carve out a small,
*self-consistent* slice once and commit to working against it:

  * every document a sampled question needs (its `expected_doc_ids`), so
    retrieval recall is actually achievable, plus
  * ~1,900 random "distractor" documents, so retrieval still has to work for
    its living instead of picking from a handful of right answers.

Outputs: data/dev_questions.jsonl and data/dev_docs.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter
from pathlib import Path

from datasets import load_dataset
from dotenv import load_dotenv
from tqdm import tqdm

# The question_type that marks an unanswerable question. These are the rows our
# "refuse instead of hallucinating" behaviour (Sprint 3) is graded on, so the
# dev sample must contain a decent number of them.
INFO_NOT_FOUND = "info_not_found"


def load_questions(dataset: str) -> list[dict]:
    """Read the whole `questions` subset (only ~500 rows / 0.4 MB, so no need to stream)."""
    ds = load_dataset(dataset, "questions", split="test")
    return [dict(row) for row in ds]


def select_questions(
    questions: list[dict],
    n: int,
    min_info_not_found: int,
    strategy: str,
    seed: int,
) -> list[dict]:
    """Pick `n` questions, always including at least `min_info_not_found` unanswerable ones.

    Why a strategy flag: the split is *sorted by question_type*, so a literal
    "first 100" is 100 `basic` questions and zero of anything else. That makes a
    poor benchmark, hence `stratified` is the default.
    """
    rng = random.Random(seed)

    inf_pool = [q for q in questions if q["question_type"] == INFO_NOT_FOUND]
    quota = min(min_info_not_found, len(inf_pool), n)
    forced = rng.sample(inf_pool, quota)
    forced_ids = {q["question_id"] for q in forced}

    if strategy == "first_n":
        # Literal reading: dataset order, with the info_not_found quota appended
        # (and the tail trimmed) so the guarantee still holds.
        rest = [q for q in questions if q["question_id"] not in forced_ids]
        selected = rest[: n - quota] + forced
    else:  # "stratified"
        # Proportional share of every question_type, so the dev sample mirrors
        # the real benchmark's mix (basic, semantic, conflicting_info, ...).
        by_type: dict[str, list[dict]] = {}
        for q in questions:
            if q["question_id"] not in forced_ids:
                by_type.setdefault(q["question_type"], []).append(q)

        remaining = n - quota
        total = sum(len(v) for v in by_type.values())
        selected = list(forced)

        # Largest-remainder allocation keeps the counts proportional and exact.
        shares = {t: len(v) / total * remaining for t, v in by_type.items()}
        take = {t: int(s) for t, s in shares.items()}
        leftover = remaining - sum(take.values())
        for t, _ in sorted(shares.items(), key=lambda kv: kv[1] - int(kv[1]), reverse=True)[:leftover]:
            take[t] += 1

        for t, rows in by_type.items():
            selected.extend(rng.sample(rows, min(take[t], len(rows))))

    # Stable, reproducible ordering in the output file.
    return sorted(selected, key=lambda q: q["question_id"])


def collect_documents(
    dataset: str,
    needed_ids: set[str],
    n_distractors: int,
    seed: int,
) -> tuple[list[dict], list[dict]]:
    """One streaming pass over ~512k docs: keep the needed ones, reservoir-sample the rest.

    Reservoir sampling gives a uniformly random sample of the distractors
    without knowing the row count up front and without holding 1.4 GB in RAM.
    """
    rng = random.Random(seed)
    gold: dict[str, dict] = {}
    reservoir: list[dict] = []
    seen_other = 0

    stream = load_dataset(dataset, "documents", split="test", streaming=True)
    for row in tqdm(stream, desc="scanning documents", unit="doc", mininterval=2.0):
        doc = {
            "doc_id": row["doc_id"],
            "source_type": row["source_type"],
            "title": row["title"],
            "content": row["content"],
        }
        if doc["doc_id"] in needed_ids:
            gold[doc["doc_id"]] = doc
            continue  # never double-count a gold doc as a distractor

        seen_other += 1
        if len(reservoir) < n_distractors:
            reservoir.append(doc)
        else:
            j = rng.randrange(seen_other)
            if j < n_distractors:
                reservoir[j] = doc

    return list(gold.values()), reservoir


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> int:
    load_dotenv()
    env = os.getenv

    p = argparse.ArgumentParser(description="Build the local dev sample.")
    p.add_argument("--dataset", default=env("HF_DATASET", "onyx-dot-app/EnterpriseRAG-Bench"))
    p.add_argument("--num-questions", type=int, default=int(env("DEV_NUM_QUESTIONS", 100)))
    p.add_argument("--num-distractors", type=int, default=int(env("DEV_NUM_DISTRACTORS", 1900)))
    p.add_argument("--min-info-not-found", type=int, default=10,
                   help="Guaranteed number of unanswerable questions in the sample.")
    p.add_argument("--strategy", choices=["stratified", "first_n"], default="stratified",
                   help="stratified: proportional over all question_types (default). "
                        "first_n: dataset order, which is sorted by type.")
    p.add_argument("--seed", type=int, default=int(env("DEV_RANDOM_SEED", 42)))
    p.add_argument("--questions-out", type=Path, default=Path(env("DEV_QUESTIONS_PATH", "data/dev_questions.jsonl")))
    p.add_argument("--docs-out", type=Path, default=Path(env("DEV_DOCS_PATH", "data/dev_docs.jsonl")))
    args = p.parse_args()

    print(f"Loading questions from {args.dataset} ...")
    all_questions = load_questions(args.dataset)
    print(f"  {len(all_questions)} questions available")

    selected = select_questions(
        all_questions, args.num_questions, args.min_info_not_found, args.strategy, args.seed
    )
    needed_ids: set[str] = {d for q in selected for d in q["expected_doc_ids"]}
    print(f"  selected {len(selected)} questions needing {len(needed_ids)} unique documents")

    gold, distractors = collect_documents(args.dataset, needed_ids, args.num_distractors, args.seed)

    write_jsonl(args.questions_out, selected)
    write_jsonl(args.docs_out, gold + distractors)

    # ---- Verification summary (so a failed sample is obvious, not silent) ----
    missing = needed_ids - {d["doc_id"] for d in gold}
    types = Counter(q["question_type"] for q in selected)
    print("\n=== Dev sample summary ===")
    print(f"questions written : {len(selected)} -> {args.questions_out}")
    for t, c in types.most_common():
        print(f"    {t:<26} {c}")
    print(f"documents written : {len(gold) + len(distractors)} -> {args.docs_out}")
    print(f"    gold (expected)        {len(gold)}")
    print(f"    random distractors     {len(distractors)}")
    print(f"info_not_found questions  : {types[INFO_NOT_FOUND]}")
    print(f"missing expected doc_ids  : {len(missing)}")
    if missing:
        print(f"  WARNING: not found in the documents split: {sorted(missing)[:5]}")
        return 1
    print("\nOK: every expected document for every sampled question is present.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
