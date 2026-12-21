"""Freeze the dev/test question split and build nested, evidence-complete corpus tiers.

    python -m src.ingestion.build_tiers                    # 10K, 25K, 50K tiers
    python -m src.ingestion.build_tiers --tiers 10000 25000

Why this exists
---------------
The 2K dev sample only contains the evidence for its own 100 questions, so it
cannot evaluate the other 400. And a *random* 25K slice would be missing most
answer documents, so retrieval would fail for reasons that have nothing to do
with the retrieval algorithm. Each tier here is therefore:

  * every document any of the 500 questions expects (722 docs) - so every
    question is answerable from every tier, plus
  * uniformly random distractors from the rest of the corpus.

Tiers are NESTED: the distractors are one shuffled list and tier N takes its
first N - 722 entries. So 10K is a strict subset of 25K, which is a strict
subset of 50K, and a scaling curve across tiers varies only in size - never in
which documents happened to be drawn.

This is a *question-conditioned* slice, not a miniature of the corpus: evidence
density is far higher than in the real 512K corpus. The manifest records that.

The split
---------
`dev` is the 100 questions in data/dev_questions.jsonl. They were already used
to build the first sample, calibrate the refusal threshold and run the first
eval, so they cannot be held out any more. `test` is the other 400. Configs are
chosen on dev and test is reported once, after the choice is made.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from collections import Counter
from pathlib import Path

from datasets import load_dataset
from tqdm import tqdm

from src.config import PROJECT_ROOT

DATASET = "onyx-dot-app/EnterpriseRAG-Bench"
INFO_NOT_FOUND = "info_not_found"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def freeze_split(questions: list[dict], dev_path: Path, out_dir: Path) -> dict:
    """Write all 500 questions plus a manifest saying which are dev and which are test."""
    dev_ids = {json.loads(l)["question_id"] for l in dev_path.open(encoding="utf-8")}
    test_ids = {q["question_id"] for q in questions} - dev_ids

    def counts(ids: set[str]) -> dict[str, int]:
        return dict(Counter(q["question_type"] for q in questions if q["question_id"] in ids).most_common())

    manifest = {
        "dataset": DATASET,
        "n_questions": len(questions),
        "dev": {
            "n": len(dev_ids),
            "by_type": counts(dev_ids),
            "used_for": [
                "building the 2K dev sample (src/ingestion/sample_data.py)",
                "refusal-threshold calibration (scripts/calibrate_threshold.py)",
                "the first 10-question before/after eval",
                "retrieval config SELECTION (this phase)",
            ],
            "question_ids": sorted(dev_ids),
        },
        "test": {
            "n": len(test_ids),
            "by_type": counts(test_ids),
            "used_for": ["reported once, after configs are chosen on dev"],
            "question_ids": sorted(test_ids),
        },
        "note": (
            f"Only {counts(test_ids).get(INFO_NOT_FOUND, 0)} info_not_found questions are "
            "unseen; refusal results on test rest on that many items."
        ),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_dir / "questions_all.jsonl", questions)
    (out_dir / "split_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def stream_corpus(evidence_ids: set[str], n_distractors: int, seed: int):
    """One streaming pass: keep every evidence doc, reservoir-sample the rest."""
    rng = random.Random(seed)
    evidence: dict[str, dict] = {}
    reservoir: list[dict] = []
    seen = 0
    source_counts: Counter = Counter()

    stream = load_dataset(DATASET, "documents", split="test", streaming=True)
    for row in tqdm(stream, desc="scanning corpus", unit="doc", mininterval=5.0):
        doc = {k: row[k] for k in ("doc_id", "source_type", "title", "content")}
        source_counts[doc["source_type"]] += 1
        if doc["doc_id"] in evidence_ids:
            evidence[doc["doc_id"]] = doc
            continue
        seen += 1
        if len(reservoir) < n_distractors:
            reservoir.append(doc)
        else:
            j = rng.randrange(seen)
            if j < n_distractors:
                reservoir[j] = doc

    # Reservoir order is biased toward late stream positions; shuffle once so
    # every PREFIX is itself a uniform random sample. That is what makes the
    # tiers nested and still unbiased.
    rng.shuffle(reservoir)
    return evidence, reservoir, seen + len(evidence), source_counts


def main() -> int:
    p = argparse.ArgumentParser(description="Freeze the split and build nested corpus tiers.")
    p.add_argument("--tiers", type=int, nargs="+", default=[10000, 25000, 50000])
    p.add_argument("--seed", type=int, default=20261218)
    p.add_argument("--dev-questions", type=Path, default=PROJECT_ROOT / "data/dev_questions.jsonl")
    p.add_argument("--splits-dir", type=Path, default=PROJECT_ROOT / "data/splits")
    p.add_argument("--tiers-dir", type=Path, default=PROJECT_ROOT / "data/tiers")
    args = p.parse_args()
    tiers = sorted(set(args.tiers))

    print("Loading all questions ...")
    questions = [dict(r) for r in load_dataset(DATASET, "questions", split="test")]
    split = freeze_split(questions, args.dev_questions, args.splits_dir)
    print(f"  split frozen: dev={split['dev']['n']} test={split['test']['n']}")

    evidence_ids = {d for q in questions for d in q["expected_doc_ids"]}
    n_distractors = max(tiers) - len(evidence_ids)
    print(f"  evidence docs needed: {len(evidence_ids)}; distractors to sample: {n_distractors:,}")

    t0 = time.time()
    evidence, distractors, corpus_n, corpus_sources = stream_corpus(evidence_ids, n_distractors, args.seed)
    print(f"  scanned {corpus_n:,} docs in {(time.time() - t0) / 60:.1f} min")

    missing = evidence_ids - set(evidence)
    if missing:
        print(f"ERROR: {len(missing)} evidence docs not found in corpus, e.g. {sorted(missing)[:3]}")
        return 1

    evidence_rows = [evidence[d] for d in sorted(evidence)]
    manifest = {
        "dataset": DATASET,
        "seed": args.seed,
        "corpus_docs": corpus_n,
        "corpus_by_source": dict(corpus_sources.most_common()),
        "evidence_docs": len(evidence_rows),
        "construction": (
            "evidence = every expected_doc_id of all 500 questions; distractors = uniform "
            "reservoir sample of all other docs, shuffled once; tier N = evidence + first "
            "N - evidence distractors. Tiers are nested."
        ),
        "tiers": {},
    }
    for n in tiers:
        rows = evidence_rows + distractors[: n - len(evidence_rows)]
        path = args.tiers_dir / f"tier_{n // 1000}k.jsonl"
        write_jsonl(path, rows)
        manifest["tiers"][f"{n // 1000}k"] = {
            "path": str(path.relative_to(PROJECT_ROOT)),
            "docs": len(rows),
            "evidence_density": round(len(evidence_rows) / len(rows), 4),
            "evidence_density_vs_real_corpus": round(
                (len(evidence_rows) / len(rows)) / (len(evidence_rows) / corpus_n), 1
            ),
            "by_source": dict(Counter(r["source_type"] for r in rows).most_common()),
            "sha256": sha256_file(path),
        }
        print(f"  wrote {path.name}: {len(rows):,} docs")

    (args.tiers_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Verify nesting rather than assume it.
    prev: set[str] | None = None
    for n in tiers:
        ids = {json.loads(l)["doc_id"] for l in (args.tiers_dir / f"tier_{n // 1000}k.jsonl").open()}
        assert evidence_ids <= ids, f"tier {n}: evidence missing"
        if prev is not None:
            assert prev < ids, f"tier {n}: not a superset of the previous tier"
        prev = ids
    print("\nOK: every tier contains all evidence, and tiers are strictly nested.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
