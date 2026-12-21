"""Chunk data/dev_docs.jsonl and load it into a hybrid Qdrant collection.

Run:  python -m src.ingestion.index_qdrant --recreate
"""

from __future__ import annotations

import argparse
import json
import uuid
from pathlib import Path

from qdrant_client import models
from tqdm import tqdm

from src.config import settings
from src.ingestion.chunking import chunk_documents
from src.retrieval.embedders import dense_dim, embed_dense_documents, get_sparse_encoder
from src.retrieval.store import ensure_collection, get_client


def load_docs(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def point_id(doc_id: str, chunk_index: int) -> str:
    """Deterministic UUID per chunk.

    Why deterministic: re-running the indexer then *overwrites* the same points
    instead of creating duplicates, so the script is safe to run twice.
    """
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{doc_id}:{chunk_index}"))


def main() -> int:
    p = argparse.ArgumentParser(description="Build the hybrid Qdrant index.")
    p.add_argument("--docs", type=Path, default=settings.dev_docs_path)
    p.add_argument("--recreate", action="store_true", help="Drop and rebuild the collection.")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--limit", type=int, default=None, help="Index only the first N documents.")
    args = p.parse_args()

    docs = load_docs(args.docs)
    if args.limit:
        docs = docs[: args.limit]
    print(f"Loaded {len(docs)} documents from {args.docs}")

    print("Chunking ...")
    chunks = chunk_documents(docs)
    multi = len({c.doc_id for c in chunks if c.chunk_index > 0})
    print(f"  {len(chunks)} chunks ({multi} documents needed more than one chunk)")

    client = get_client()
    ensure_collection(client, dim=dense_dim(), recreate=args.recreate)

    sparse_encoder = get_sparse_encoder()
    total = 0
    for start in tqdm(range(0, len(chunks), args.batch_size), desc="indexing", unit="batch"):
        batch = chunks[start : start + args.batch_size]
        texts = [c.text for c in batch]

        dense_vecs = embed_dense_documents(texts, batch_size=args.batch_size)
        sparse_vecs = list(sparse_encoder.embed(texts))

        points = [
            models.PointStruct(
                id=point_id(c.doc_id, c.chunk_index),
                vector={
                    settings.dense_vector_name: dense_vecs[i].tolist(),
                    settings.sparse_vector_name: models.SparseVector(
                        indices=sparse_vecs[i].indices.tolist(),
                        values=sparse_vecs[i].values.tolist(),
                    ),
                },
                payload={
                    "doc_id": c.doc_id,
                    "chunk_index": c.chunk_index,
                    "source_type": c.source_type,
                    "title": c.title,
                    "text": c.text,
                },
            )
            for i, c in enumerate(batch)
        ]
        client.upsert(collection_name=settings.qdrant_collection, points=points, wait=True)
        total += len(points)

    count = client.count(settings.qdrant_collection, exact=True).count
    print(f"\nIndexed {total} chunks; collection '{settings.qdrant_collection}' now holds {count} points.")
    return 0 if count >= total else 1


if __name__ == "__main__":
    raise SystemExit(main())
