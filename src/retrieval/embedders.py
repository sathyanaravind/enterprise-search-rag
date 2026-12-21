"""Lazily-loaded, process-wide singletons for the three local models.

Why singletons: loading bge-small or a cross-encoder costs seconds and ~100 MB.
The API (Sprint 5) and the eval loop (Sprint 4) both call these on every query,
so they must be loaded once and reused.
"""

from __future__ import annotations

import os
from functools import lru_cache

from src.config import settings


def _device() -> str:
    """Prefer Apple Silicon's MPS, then CUDA, else CPU."""
    forced = os.getenv("TORCH_DEVICE")
    if forced:
        return forced
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


@lru_cache(maxsize=1)
def get_dense_encoder():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(settings.embedding_model, device=_device())


@lru_cache(maxsize=1)
def get_sparse_encoder():
    """Qdrant/bm25 from fastembed: produces sparse term vectors.

    The IDF half of BM25 is applied by Qdrant itself (we declare
    `modifier=IDF` on the collection), because IDF depends on the whole corpus,
    which only the database knows.
    """
    from fastembed import SparseTextEmbedding

    return SparseTextEmbedding(model_name=settings.sparse_model)


@lru_cache(maxsize=1)
def get_reranker():
    """Reranker named in RERANKER_MODEL; call .score(query, passages) -> logits."""
    from src.retrieval.rerankers import get_reranker_for_model  # lazy: rerankers imports this module

    return get_reranker_for_model(settings.reranker_model)


def embed_dense_documents(texts: list[str], batch_size: int = 64):
    return get_dense_encoder().encode(
        texts, batch_size=batch_size, show_progress_bar=False, normalize_embeddings=True
    )


def embed_dense_query(text: str):
    """bge models want a short instruction prefix on the *query* side only."""
    prefix = "Represent this sentence for searching relevant passages: "
    q = prefix + text if "bge" in settings.embedding_model.lower() else text
    return get_dense_encoder().encode([q], normalize_embeddings=True)[0]


def dense_dim() -> int:
    return int(get_dense_encoder().get_sentence_embedding_dimension())
