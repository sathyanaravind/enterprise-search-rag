"""Retrieval-only experiments: no LLM, every config computed from one cached retrieval.

    QDRANT_COLLECTION=enterprise_rag_25k python -m src.eval.retrieval_eval candidates
    QDRANT_COLLECTION=enterprise_rag_25k python -m src.eval.retrieval_eval rerank --reranker minilm
    QDRANT_COLLECTION=enterprise_rag_25k python -m src.eval.retrieval_eval rerank --reranker qwen3
    QDRANT_COLLECTION=enterprise_rag_25k python -m src.eval.retrieval_eval report

Why three stages
----------------
Every config under test is a different way of *combining* two rankings that do
not change: BM25's and dense's. So the expensive part - querying Qdrant - runs
once per question (`candidates`), and fusion is recomputed offline for free.
Reranker scores are cached per (question, chunk) (`rerank`), so adding a config
never re-runs a model. Each stage appends to its file and skips finished
questions, so a crash or a sleeping laptop loses nothing.

Why fusion is done here and not by Qdrant
-----------------------------------------
qdrant-client's RRF hard-codes the constant k=2 (qdrant_client/hybrid/fusion.py).
The literature default, and the best value in a sweep on this exact benchmark,
is k=60. Doing RRF ourselves lets us test both.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import time
from pathlib import Path

from qdrant_client import models
from tqdm import tqdm

from src.config import PROJECT_ROOT, settings
from src.retrieval.embedders import embed_dense_query, get_sparse_encoder
from src.retrieval.store import get_client

SPLITS = PROJECT_ROOT / "data/splits"
LEG_DEPTH = 100   # chunks fetched per leg (BM25, dense) - deep enough for Recall@10 at doc level
POOL = 30         # chunks handed to the reranker - production's RETRIEVE_TOP_K
CUTOFFS = (6, 10)  # 6 = what the LLM actually sees; 10 = the standard comparison point


def run_dir() -> Path:
    d = PROJECT_ROOT / "data/runs" / settings.qdrant_collection
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_questions() -> tuple[list[dict], dict[str, str]]:
    qs = [json.loads(l) for l in (SPLITS / "questions_all.jsonl").open(encoding="utf-8")]
    m = json.loads((SPLITS / "split_manifest.json").read_text())
    split = {qid: "dev" for qid in m["dev"]["question_ids"]}
    split.update({qid: "test" for qid in m["test"]["question_ids"]})
    return qs, split


def repair_tail(path: Path) -> None:
    """Drop a half-written last line left by a process killed mid-write.

    Without this, the next run would crash parsing it - or worse, append a new
    row onto the same line and corrupt both.
    """
    if not path.exists():
        return
    raw = path.read_bytes()
    if raw and not raw.endswith(b"\n"):
        path.write_bytes(raw[: raw.rfind(b"\n") + 1])
        print(f"[repair] dropped a half-written last line in {path.name}")


def done_ids(path: Path) -> set[str]:
    repair_tail(path)
    if not path.exists():
        return set()
    return {json.loads(l)["question_id"] for l in path.open(encoding="utf-8") if l.strip()}


# ------------------------------------------------------------ stage 1 ----

def stage_candidates(limit: int | None = None) -> None:
    """Query both legs once per question; store ranked chunk ids + chunk text."""
    client = get_client()
    coll = settings.qdrant_collection
    out = run_dir() / "candidates.jsonl"
    chunks_out = run_dir() / "chunks.jsonl"
    qs, _ = load_questions()
    qs = qs[:limit] if limit else qs
    skip = done_ids(out)
    sparse_enc = get_sparse_encoder()
    seen_chunks = set()
    repair_tail(chunks_out)
    if chunks_out.exists():
        seen_chunks = {json.loads(l)["pid"] for l in chunks_out.open(encoding="utf-8")}

    with out.open("a", encoding="utf-8") as fh, chunks_out.open("a", encoding="utf-8") as ch:
        for q in tqdm([q for q in qs if q["question_id"] not in skip], desc="candidates", unit="q"):
            t0 = time.perf_counter()
            dense = client.query_points(
                coll, query=embed_dense_query(q["question"]).tolist(),
                using=settings.dense_vector_name, limit=LEG_DEPTH, with_payload=True,
            ).points
            t1 = time.perf_counter()
            sv = next(sparse_enc.query_embed(q["question"]))
            sparse = client.query_points(
                coll, query=models.SparseVector(indices=sv.indices.tolist(), values=sv.values.tolist()),
                using=settings.sparse_vector_name, limit=LEG_DEPTH, with_payload=True,
            ).points
            t2 = time.perf_counter()

            for p in dense + sparse:
                pid = str(p.id)
                if pid not in seen_chunks:
                    seen_chunks.add(pid)
                    ch.write(json.dumps({"pid": pid, "doc_id": p.payload["doc_id"],
                                         "text": p.payload["text"]}, ensure_ascii=False) + "\n")

            fh.write(json.dumps({
                "question_id": q["question_id"],
                "dense": [[str(p.id), p.payload["doc_id"]] for p in dense],
                "sparse": [[str(p.id), p.payload["doc_id"]] for p in sparse],
                "ms": {"dense": round((t1 - t0) * 1000, 1), "sparse": round((t2 - t1) * 1000, 1)},
            }) + "\n")
            fh.flush()
            ch.flush()


# ------------------------------------------------------------- fusion ----

def rrf(lists: list[list[str]], k: int) -> list[str]:
    """Reciprocal Rank Fusion over ranked id lists (rank is 1-based)."""
    scores: dict[str, float] = {}
    for lst in lists:
        for rank, pid in enumerate(lst, start=1):
            scores[pid] = scores.get(pid, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=lambda p: (-scores[p], p))


def to_docs(pids: list[str], pid2doc: dict[str, str]) -> list[str]:
    """Chunk ranking -> document ranking: a doc ranks where its best chunk ranks (MaxP)."""
    seen, out = set(), []
    for pid in pids:
        d = pid2doc[pid]
        if d not in seen:
            seen.add(d)
            out.append(d)
    return out


# ------------------------------------------------------------ stage 2 ----

def rerank_pools(row: dict) -> list[str]:
    """Chunks to score: union of the top-POOL of both fusion variants and of BM25 alone.

    Scoring the union once lets the report rerank any of those pools from cache.
    """
    d = [p for p, _ in row["dense"]]
    s = [p for p, _ in row["sparse"]]
    pool = []
    for ranking in (rrf([d, s], 2), rrf([d, s], 60), s):
        for pid in ranking[:POOL]:
            if pid not in pool:
                pool.append(pid)
    return pool


def load_rerank_scores(path: Path) -> tuple[dict[str, dict[str, float]], list[float]]:
    """Merge every row per question; return (scores, full-pool latencies in ms).

    A question can have several rows: the full pool, plus "top-up" rows added when
    the pool definition grew. Top-ups score only a few chunks, so their timings are
    left out of latency stats.
    """
    scores: dict[str, dict[str, float]] = {}
    ms: list[float] = []
    if not path.exists():
        return scores, ms
    for l in path.open(encoding="utf-8"):
        try:
            r = json.loads(l)
        except json.JSONDecodeError:
            continue  # half-written last line from a stage still running
        scores.setdefault(r["question_id"], {}).update(r["scores"])
        if not r.get("topup"):
            ms.append(r["ms"])
    return scores, ms


def stage_rerank(name: str) -> None:
    from src.retrieval.rerankers import get_reranker_by_name

    cands = [json.loads(l) for l in (run_dir() / "candidates.jsonl").open(encoding="utf-8")]
    text = {}
    for l in (run_dir() / "chunks.jsonl").open(encoding="utf-8"):
        c = json.loads(l)
        text[c["pid"]] = c["text"]
    qtext = {q["question_id"]: q["question"] for q in load_questions()[0]}

    out = run_dir() / f"rerank_{name}.jsonl"
    repair_tail(out)
    have, _ = load_rerank_scores(out)
    # Score only chunks not yet scored, so growing the pool never re-runs a model
    # on chunks it has already seen (and a crash loses at most one question).
    todo = []
    for row in cands:
        missing = [p for p in rerank_pools(row) if p not in have.get(row["question_id"], {})]
        if missing:
            todo.append((row["question_id"], missing))
    # Dev first: if a long run dies, the questions decisions are made on are done.
    _, split = load_questions()
    todo.sort(key=lambda t: (split.get(t[0]) != "dev", t[0]))
    if not todo:
        print(f"rerank:{name}: every pool already scored")
        return
    model = get_reranker_by_name(name)
    with out.open("a", encoding="utf-8") as fh:
        for qid, pids in tqdm(todo, desc=f"rerank:{name}", unit="q"):
            t0 = time.perf_counter()
            scores = model.score(qtext[qid], [text[p] for p in pids])
            fh.write(json.dumps({
                "question_id": qid,
                "scores": dict(zip(pids, [round(s, 5) for s in scores])),
                "ms": round((time.perf_counter() - t0) * 1000, 1),
                "topup": qid in have,
            }) + "\n")
            fh.flush()


# ------------------------------------------------------------ metrics ----

def recall_at(ranked: list[str], gold: set[str], k: int) -> float:
    return len(set(ranked[:k]) & gold) / len(gold)


def ndcg_at(ranked: list[str], gold: set[str], k: int = 10) -> float:
    dcg = sum(1.0 / math.log2(i + 2) for i, d in enumerate(ranked[:k]) if d in gold)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(gold), k)))
    return dcg / idcg


def paired_bootstrap(a: list[float], b: list[float], n: int = 5000, seed: int = 0) -> tuple[float, float, float]:
    """Mean of (a - b) with a 95% CI, resampling questions."""
    rng = random.Random(seed)
    diffs = [x - y for x, y in zip(a, b)]
    m = len(diffs)
    boots = sorted(statistics.fmean(diffs[rng.randrange(m)] for _ in range(m)) for _ in range(n))
    return statistics.fmean(diffs), boots[int(0.025 * n)], boots[int(0.975 * n)]


# Cheapest first: the decision rule prefers a cheaper config when it is
# statistically indistinguishable from the best one.
# BM25+reranker sits below hybrid+reranker: it skips the dense leg entirely.
COST_ORDER = ["bm25", "dense", "hybrid_k2", "hybrid_k60",
              "bm25+minilm", "hybrid_k2+minilm", "hybrid_k60+minilm",
              "bm25+bge-base", "hybrid_k2+bge-base", "hybrid_k60+bge-base",
              "bm25+qwen3", "hybrid_k2+qwen3", "hybrid_k60+qwen3"]


def cv_select(per: dict, ids: list[str], qtype: dict[str, str], cfgs: list[str],
              metric: str = "R@6", reps: int = 50, seed: int = 0) -> tuple[dict[str, int], float]:
    """Repeated, type-stratified 2-fold CV of the rule 'pick the best mean `metric`'.

    Returns how often each config was picked, and the mean OUT-OF-FOLD score of
    whatever was picked - an honest estimate of the selection procedure, because
    no question is ever scored by a choice it helped make.
    """
    rng = random.Random(seed)
    picks: dict[str, int] = {c: 0 for c in cfgs}
    oof: list[float] = []
    by_type: dict[str, list[str]] = {}
    for q in ids:
        by_type.setdefault(qtype[q], []).append(q)
    for _ in range(reps):
        a, b = [], []
        for qs in by_type.values():
            qs = qs[:]
            rng.shuffle(qs)
            a += qs[: len(qs) // 2]
            b += qs[len(qs) // 2:]
        for sel, ev in ((a, b), (b, a)):
            best = max(cfgs, key=lambda c: (statistics.fmean(per[c][q][metric] for q in sel), -COST_ORDER.index(c)))
            picks[best] += 1
            oof.append(statistics.fmean(per[best][q][metric] for q in ev))
    return picks, statistics.fmean(oof)


# ------------------------------------------------------------ stage 3 ----

def build_rankings(row: dict, pid2doc: dict[str, str], rr: dict[str, dict[str, float]]) -> dict[str, dict]:
    """Every config's document ranking for one question, plus its rerank pool."""
    d = [p for p, _ in row["dense"]]
    s = [p for p, _ in row["sparse"]]
    out = {"dense": {"docs": to_docs(d, pid2doc)}}
    # (name, first-stage ranking) - each gets an unreranked config and one per reranker.
    for base, ranking in (("bm25", s), ("hybrid_k2", rrf([d, s], 2)), ("hybrid_k60", rrf([d, s], 60))):
        pool = ranking[:POOL]
        out[base] = {"docs": to_docs(ranking, pid2doc), "pool": to_docs(pool, pid2doc)}
        for name, scores in rr.items():
            if not all(p in scores for p in pool):
                continue  # this reranker has not scored this question's pool yet
            reranked = sorted(pool, key=lambda p: -scores[p])
            # Reranked pool first; then the rest of the first-stage ranking, so
            # Recall@10 is defined even when the pool holds fewer than 10 unique docs.
            docs = to_docs(reranked + ranking[POOL:], pid2doc)
            out[f"{base}+{name}"] = {"docs": docs, "pool": to_docs(pool, pid2doc),
                                     "top_score": scores[reranked[0]]}
    return out


def stage_report(baseline: str, out_md: Path | None) -> None:
    qs, split = load_questions()
    gold = {q["question_id"]: set(q["expected_doc_ids"]) for q in qs}
    qtype = {q["question_id"]: q["question_type"] for q in qs}
    cands = [json.loads(l) for l in (run_dir() / "candidates.jsonl").open(encoding="utf-8")]
    pid2doc = {}
    for r in cands:
        for p, doc in r["dense"] + r["sparse"]:
            pid2doc[p] = doc

    rr: dict[str, dict[str, dict]] = {}
    rr_ms: dict[str, list[float]] = {}
    for f in sorted(run_dir().glob("rerank_*.jsonl")):
        name = f.stem.removeprefix("rerank_")
        rr[name], rr_ms[name] = load_rerank_scores(f)

    # per (config, question) metrics
    per: dict[str, dict[str, dict[str, float]]] = {}
    for row in cands:
        qid = row["question_id"]
        g = gold[qid]
        if not g:
            continue  # info_not_found / high_level: no gold documents to recall
        rankings = build_rankings(row, pid2doc, {n: rr[n].get(qid, {}) for n in rr})
        for cfg, r in rankings.items():
            m = {f"R@{k}": recall_at(r["docs"], g, k) for k in CUTOFFS}
            m["nDCG@10"] = ndcg_at(r["docs"], g, 10)
            if "pool" in r:
                m["pool_recall"] = len(set(r["pool"]) & g) / len(g)
            per.setdefault(cfg, {})[qid] = m

    order = ["bm25", "dense", "hybrid_k2", "hybrid_k60"] + sorted(c for c in per if "+" in c)
    lines: list[str] = []

    def table(which: str) -> None:
        ids = sorted(q for q in per[baseline] if split[q] == which)
        lines.append(f"\n### {which} split ({len(ids)} questions with gold documents)\n")
        lines.append("| Config | R@6 | R@10 | nDCG@10 | Pool recall@30 | Δ R@10 vs `" + baseline + "` (95% CI) |")
        lines.append("|---|---|---|---|---|---|")
        for cfg in order:
            if cfg not in per or not all(q in per[cfg] for q in ids):
                continue
            vals = {k: statistics.fmean(per[cfg][q][k] for q in ids) for k in ("R@6", "R@10", "nDCG@10")}
            pool = (f"{statistics.fmean(per[cfg][q]['pool_recall'] for q in ids) * 100:.1f}"
                    if "pool_recall" in per[cfg][ids[0]] else "-")
            if cfg == baseline:
                delta = "baseline"
            else:
                mean, lo, hi = paired_bootstrap([per[cfg][q]["R@10"] for q in ids],
                                                [per[baseline][q]["R@10"] for q in ids])
                sig = " **" if lo > 0 or hi < 0 else ""
                delta = f"{mean * 100:+.1f} [{lo * 100:+.1f}, {hi * 100:+.1f}]{sig}"
            lines.append(f"| `{cfg}` | {vals['R@6'] * 100:.1f} | {vals['R@10'] * 100:.1f} | "
                         f"{vals['nDCG@10'] * 100:.1f} | {pool} | {delta} |")

    lines.append(f"## Retrieval experiments - `{settings.qdrant_collection}`\n")
    lines.append(f"Document-level metrics. Legs fetch top-{LEG_DEPTH} chunks; rerankers score the "
                 f"top-{POOL} fused chunks. `**` = 95% CI excludes zero. Configs are chosen on **dev**.")
    for which in ("dev", "test"):
        table(which)
    lines.append("\n> The test split was printed by an earlier interim report, so it is **not** an "
                 "unseen held-out estimate for retrieval. Selection below uses cross-validation instead.")

    # ---- Selection: repeated 2-fold CV over every question with gold docs ----
    all_ids = sorted(per[baseline])
    complete = [c for c in COST_ORDER if c in per and all(q in per[c] for q in all_ids)]
    picks, oof = cv_select(per, all_ids, qtype, complete)
    full = {c: statistics.fmean(per[c][q]["R@6"] for q in all_ids) for c in complete}
    best = max(complete, key=lambda c: (picks[c], full[c]))
    lines.append(f"\n### Selection - repeated 2-fold CV, all {len(all_ids)} questions with gold documents\n")
    lines.append("Rule (pre-registered in docs/experiments.md): highest out-of-fold **R@6**; prefer a "
                 "cheaper config if its paired 95% CI against the best includes zero.\n")
    lines.append("| Config | R@6 (all) | R@10 (all) | nDCG@10 (all) | picked in CV (of 100) | Δ R@6 vs most-picked (95% CI) |")
    lines.append("|---|---|---|---|---|---|")
    indist = []
    for c in complete:
        r10 = statistics.fmean(per[c][q]["R@10"] for q in all_ids)
        nd = statistics.fmean(per[c][q]["nDCG@10"] for q in all_ids)
        if c == best:
            d = "-"
        else:
            m, lo, hi = paired_bootstrap([per[c][q]["R@6"] for q in all_ids],
                                         [per[best][q]["R@6"] for q in all_ids])
            d = f"{m * 100:+.1f} [{lo * 100:+.1f}, {hi * 100:+.1f}]" + (" **" if lo > 0 or hi < 0 else "")
            if lo <= 0 <= hi:
                indist.append(c)
        lines.append(f"| `{c}` | {full[c] * 100:.1f} | {r10 * 100:.1f} | {nd * 100:.1f} | {picks[c]} | {d} |")
    cheaper = [c for c in indist if COST_ORDER.index(c) < COST_ORDER.index(best)]
    chosen = cheaper[0] if cheaper else best
    lines.append(f"\nOut-of-fold R@6 of the selection procedure: **{oof * 100:.1f}**.")
    lines.append(f"Most-picked config: `{best}`. Statistically indistinguishable and cheaper: "
                 f"{', '.join(f'`{c}`' for c in cheaper) or 'none'}.")
    lines.append(f"\n**Selected retrieval config: `{chosen}`.**")
    missing = [c for c in per if c not in complete]
    if missing:
        lines.append(f"\n_Not yet complete on all questions, excluded from selection: "
                     f"{', '.join(f'`{c}`' for c in missing)}._")

    lat = [r["ms"] for r in cands]
    lines.append("\n### Latency per query (median ms)\n")
    lines.append(f"- dense leg: {statistics.median(x['dense'] for x in lat):.0f} ms; "
                 f"BM25 leg: {statistics.median(x['sparse'] for x in lat):.0f} ms")
    for n, ms in rr_ms.items():
        lines.append(f"- rerank `{n}` (~{POOL}-40 chunks): {statistics.median(ms):.0f} ms")

    # Per-type breakdown on dev, to see WHERE configs differ.
    lines.append("\n### Dev R@10 by question type\n")
    cfgs = [c for c in order if c in per]
    lines.append("| Type | n | " + " | ".join(f"`{c}`" for c in cfgs) + " |")
    lines.append("|---|---|" + "|".join(["---"] * len(cfgs)) + "|")
    types = sorted({qtype[q] for q in per[baseline] if split[q] == "dev"})
    for t in types:
        ids = [q for q in per[baseline] if split[q] == "dev" and qtype[q] == t]
        cells = [f"{statistics.fmean(per[c][q]['R@10'] for q in ids) * 100:.0f}"
                 if all(q in per[c] for q in ids) else "-" for c in cfgs]
        lines.append(f"| {t} | {len(ids)} | " + " | ".join(cells) + " |")

    text = "\n".join(lines)
    print(text)
    if out_md:
        out_md.write_text(text + "\n", encoding="utf-8")
        print(f"\nwrote {out_md}")


def main() -> int:
    p = argparse.ArgumentParser(description="Retrieval-only experiments.")
    sub = p.add_subparsers(dest="stage", required=True)
    c = sub.add_parser("candidates")
    c.add_argument("--limit", type=int, default=None, help="Smoke test: first N questions only.")
    r = sub.add_parser("rerank")
    r.add_argument("--reranker", choices=["minilm", "bge-base", "qwen3"], required=True)
    rep = sub.add_parser("report")
    rep.add_argument("--baseline", default="hybrid_k2+minilm",
                     help="Config every other is compared against. Default = current production.")
    rep.add_argument("--out", type=Path, default=None)
    a = p.parse_args()

    print(f"[retrieval_eval] collection={settings.qdrant_collection}")
    if a.stage == "candidates":
        stage_candidates(a.limit)
    elif a.stage == "rerank":
        stage_rerank(a.reranker)
    else:
        stage_report(a.baseline, a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
