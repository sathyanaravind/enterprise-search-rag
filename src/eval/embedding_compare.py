"""Compare embedding models on the SAME corpus, questions, split and BM25 leg.

    QDRANT_COLLECTION=enterprise_rag_25k python -m src.eval.embedding_compare embed --model bge-base
    QDRANT_COLLECTION=enterprise_rag_25k python -m src.eval.embedding_compare report

Why this is a fair test: only the dense vectors change. The chunks (45k, cut with
the bge tokenizer), the 500 questions, the frozen dev/test split, the BM25 ranking
cached in candidates.jsonl, the fusion code and the metrics are all reused from
retrieval_eval, so any difference between rows is the embedding model.

The corpus is read from the Qdrant collection itself (every point), NOT from
chunks.jsonl. chunks.jsonl only caches chunks some question retrieved - on the 25K
tier that is 45,413 of 89,547 - so embedding it would let a new model search only
the half of the corpus that bge-small and BM25 had already preselected. An earlier
version of this script did exactly that; `embed` now refuses to run unless its
chunk count equals the collection's point count.

Search is a brute-force matrix product rather than Qdrant. That is exact (no
approximate-search error to blame) and lets us score a model without rebuilding an
index; Qdrant's local mode is brute force anyway.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
from tqdm import tqdm

from src.eval.retrieval_eval import (
    LEG_DEPTH, load_questions, ndcg_at, paired_bootstrap, recall_at, rrf, run_dir, to_docs,
)
from src.retrieval.embedders import _device

# name -> (hf id, query prefix, document prefix, trust_remote_code).
# Prefixes are what each model was trained with; using the wrong one silently
# costs recall, so they live next to the model id instead of in a global.
MODELS = {
    "bge-small": ("BAAI/bge-small-en-v1.5", "Represent this sentence for searching relevant passages: ", "", False),
    "bge-base": ("BAAI/bge-base-en-v1.5", "Represent this sentence for searching relevant passages: ", "", False),
    "gte-base": ("thenlper/gte-base", "", "", False),
    "e5-base": ("intfloat/e5-base-v2", "query: ", "passage: ", False),
    "minilm-l12": ("sentence-transformers/all-MiniLM-L12-v2", "", "", False),
    # Qwen3 is instruction-tuned: queries carry a task instruction, documents carry
    # none. This exact string is the "query" prompt shipped in the model's own
    # sentence-transformers config.
    "qwen3-0.6b": ("Qwen/Qwen3-Embedding-0.6B",
                   "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:",
                   "", False),
}


def collection_size() -> int:
    from src.config import settings
    from src.retrieval.store import get_client

    return get_client().count(settings.qdrant_collection, exact=True).count


def load_chunks() -> list[dict]:
    """Every chunk in the collection, cached to corpus.jsonl after the first scroll."""
    cache = run_dir() / "corpus.jsonl"
    if not cache.exists():
        from src.config import settings
        from src.retrieval.store import get_client

        client, offset, tmp = get_client(), None, cache.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as fh:
            while True:
                pts, offset = client.scroll(settings.qdrant_collection, limit=1000, offset=offset,
                                            with_payload=["doc_id", "text"], with_vectors=False)
                for pt in pts:
                    fh.write(json.dumps({"pid": str(pt.id), "doc_id": pt.payload["doc_id"],
                                         "text": pt.payload["text"]}, ensure_ascii=False) + "\n")
                if offset is None:
                    break
        tmp.rename(cache)  # only a complete scroll becomes the cache
    return [json.loads(l) for l in cache.open(encoding="utf-8")]


def stage_embed(name: str, batch_size: int) -> None:
    from sentence_transformers import SentenceTransformer

    hf, qpre, dpre, remote = MODELS[name]
    out = run_dir() / f"emb_{name}.npy"
    if out.exists():
        print(f"{out.name} exists; skipping (delete it to redo)")
        return
    chunks = load_chunks()
    n_index = collection_size()
    if len(chunks) != n_index:
        raise SystemExit(f"corpus has {len(chunks)} chunks but the collection has {n_index}: "
                         "refusing to compare models on a partial corpus")
    # Release Qdrant's local-mode file lock: embedding takes an hour or more and
    # needs no database, and holding the lock would block every other job.
    from src.retrieval import store
    if store._client is not None:
        store._client.close()
        store._client = None
    print("[qdrant] lock released", flush=True)
    model = SentenceTransformer(hf, device=_device(), trust_remote_code=remote)
    model.max_seq_length = 512
    texts = [dpre + c["text"] for c in chunks]
    # Length-sorted batches waste far less padding, which is most of the cost here.
    order = np.argsort([len(t) for t in texts])
    mat = np.zeros((len(texts), model.get_sentence_embedding_dimension()), dtype=np.float32)
    t0 = time.perf_counter()
    for s in tqdm(range(0, len(order), batch_size), desc=f"embed:{name}", unit="batch"):
        idx = order[s : s + batch_size]
        mat[idx] = model.encode([texts[i] for i in idx], batch_size=batch_size,
                                normalize_embeddings=True, show_progress_bar=False)
    np.save(out, mat)

    # Dense top-100 per question, same shape as candidates.jsonl's "dense".
    qs, _ = load_questions()
    qv = model.encode([qpre + q["question"] for q in qs], normalize_embeddings=True, batch_size=32)
    pids = [c["pid"] for c in chunks]
    docs = [c["doc_id"] for c in chunks]
    with (run_dir() / f"dense_{name}.jsonl").open("w", encoding="utf-8") as fh:
        for q, v in zip(qs, qv):
            top = np.argsort(-(mat @ v))[:LEG_DEPTH]
            fh.write(json.dumps({"question_id": q["question_id"],
                                 "dense": [[pids[i], docs[i]] for i in top]}) + "\n")
    print(f"{name}: {len(chunks)} chunks in {time.perf_counter() - t0:.0f}s -> {out.name}")


def stage_report(out_md: Path | None) -> None:
    qs, split = load_questions()
    gold = {q["question_id"]: set(q["expected_doc_ids"]) for q in qs}
    qtype = {q["question_id"]: q["question_type"] for q in qs}
    cands = {r["question_id"]: r for r in map(json.loads, (run_dir() / "candidates.jsonl").open(encoding="utf-8"))}
    pid2doc = {c["pid"]: c["doc_id"] for c in load_chunks()}

    dense = {"bge-small(prod)": {qid: [p for p, _ in r["dense"]] for qid, r in cands.items()}}
    for name in MODELS:
        f = run_dir() / f"dense_{name}.jsonl"
        if f.exists() and name != "bge-small":
            dense[name] = {r["question_id"]: [p for p, _ in r["dense"]]
                           for r in map(json.loads, f.open(encoding="utf-8"))}
    # bge-small is recomputed here too, as a check that this harness reproduces
    # the production numbers before trusting it on the other models.
    if (run_dir() / "dense_bge-small.jsonl").exists():
        dense["bge-small(replica)"] = {r["question_id"]: [p for p, _ in r["dense"]]
                                       for r in map(json.loads, (run_dir() / "dense_bge-small.jsonl").open(encoding="utf-8"))}

    bm25 = {qid: [p for p, _ in r["sparse"]] for qid, r in cands.items()}

    def rank(model: str, cfg: str, qid: str) -> list[str]:
        d, s = dense[model][qid], bm25[qid]
        chunks = d if cfg == "dense" else rrf([d, s], 60 if cfg == "hybrid_k60" else 2)
        return to_docs(chunks, pid2doc)

    lines = ["## Embedding model comparison - `" + run_dir().name + "`", "",
             "Same chunks, questions, split and BM25 leg; only the dense vectors differ. "
             "Document-level, gold-bearing questions only.", ""]
    per: dict = {}
    for sp in ("dev", "test"):
        ids = [q["question_id"] for q in qs if split.get(q["question_id"]) == sp and gold[q["question_id"]]]
        lines += [f"### {sp} split ({len(ids)} questions)", "",
                  "| Embedding | Config | R@6 | R@10 | nDCG@10 |", "|---|---|---|---|---|"]
        for m in dense:
            for cfg in ("dense", "hybrid_k2", "hybrid_k60"):
                r6 = [recall_at(rank(m, cfg, i), gold[i], 6) for i in ids]
                r10 = [recall_at(rank(m, cfg, i), gold[i], 10) for i in ids]
                nd = [ndcg_at(rank(m, cfg, i), gold[i]) for i in ids]
                per[(sp, m, cfg)] = r10
                lines.append(f"| `{m}` | {cfg} | {100*statistics.fmean(r6):.1f} | "
                             f"{100*statistics.fmean(r10):.1f} | {100*statistics.fmean(nd):.1f} |")
        lines.append("")

    base = "bge-small(prod)"
    lines += ["### Paired difference in R@10 vs `bge-small(prod)`, hybrid_k2, test split (95% CI)", "",
              "| Embedding | delta R@10 | 95% CI | excludes 0 |", "|---|---|---|---|"]
    for m in dense:
        if m == base:
            continue
        d, lo, hi = paired_bootstrap(per[("test", m, "hybrid_k2")], per[("test", base, "hybrid_k2")])
        lines.append(f"| `{m}` | {100*d:+.1f} | [{100*lo:+.1f}, {100*hi:+.1f}] | {'**yes**' if lo > 0 or hi < 0 else 'no'} |")
    text = "\n".join(lines)
    print(text)
    if out_md:
        out_md.write_text(text + "\n", encoding="utf-8")


def main() -> int:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("embed"); e.add_argument("--model", required=True, choices=list(MODELS)); e.add_argument("--batch-size", type=int, default=32)
    r = sub.add_parser("report"); r.add_argument("--out", type=Path, default=None)
    a = p.parse_args()
    stage_embed(a.model, a.batch_size) if a.cmd == "embed" else stage_report(a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
