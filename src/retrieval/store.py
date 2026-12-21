"""Qdrant client, collection schema, and the hybrid (dense + BM25 + RRF) query."""

from __future__ import annotations

from dataclasses import dataclass

from qdrant_client import QdrantClient, models

from src.config import settings
from src.retrieval.embedders import embed_dense_query, get_sparse_encoder

_client: QdrantClient | None = None


def get_client() -> QdrantClient:
    """Use the Dockerised Qdrant server if it answers; otherwise embedded local mode.

    Why the fallback: the same code then runs on a machine without Docker. Local
    mode speaks the identical API (including RRF fusion); it only lacks payload
    indexes, which matter for performance at scale, not for a 2k-doc dev sample.
    Note that local mode keeps a file lock, so only one process may open it.
    """
    global _client
    if _client is not None:
        return _client

    if not settings.prefer_local:
        try:
            c = QdrantClient(url=settings.qdrant_url, timeout=5)
            c.get_collections()  # cheap round-trip to prove it is really up
            print(f"[qdrant] connected to server at {settings.qdrant_url}")
            _client = c
            return _client
        except Exception as exc:  # noqa: BLE001 - any failure means "no server"
            print(f"[qdrant] no server at {settings.qdrant_url} ({type(exc).__name__}); using local mode")

    settings.qdrant_local_path.mkdir(parents=True, exist_ok=True)
    _client = QdrantClient(path=str(settings.qdrant_local_path))
    print(f"[qdrant] embedded local mode at {settings.qdrant_local_path}")
    return _client


def close_client() -> None:
    """Release the client. In embedded mode this frees the file lock and the
    in-memory index, so another process (or the LLM) can use that memory."""
    global _client
    if _client is not None:
        _client.close()
        _client = None


def is_server(client: QdrantClient) -> bool:
    return not str(type(client._client)).endswith("QdrantLocal'>")


def ensure_collection(client: QdrantClient, dim: int, recreate: bool = False) -> None:
    """Create the collection with one dense and one sparse vector per point."""
    name = settings.qdrant_collection
    if client.collection_exists(name):
        if not recreate:
            return
        client.delete_collection(name)

    client.create_collection(
        collection_name=name,
        vectors_config={
            settings.dense_vector_name: models.VectorParams(
                size=dim, distance=models.Distance.COSINE
            )
        },
        sparse_vectors_config={
            # IDF modifier = Qdrant computes the inverse-document-frequency term
            # of BM25 across the corpus at query time.
            settings.sparse_vector_name: models.SparseVectorParams(
                modifier=models.Modifier.IDF
            )
        },
    )
    # Keyword index on source_type so `source_types` filters stay fast.
    # (No-op in local mode; required for performance on the server.)
    if is_server(client):
        client.create_payload_index(
            collection_name=name,
            field_name="source_type",
            field_schema=models.PayloadSchemaType.KEYWORD,
        )


@dataclass
class Hit:
    doc_id: str
    chunk_index: int
    source_type: str
    title: str
    text: str
    score: float


def _source_filter(source_types: list[str] | None) -> models.Filter | None:
    if not source_types:
        return None
    return models.Filter(
        must=[
            models.FieldCondition(
                key="source_type", match=models.MatchAny(any=list(source_types))
            )
        ]
    )


def _to_hits(points) -> list[Hit]:
    """Qdrant points -> Hits (shared by every search function)."""
    return [
        Hit(
            doc_id=p.payload["doc_id"],
            chunk_index=p.payload.get("chunk_index", 0),
            source_type=p.payload.get("source_type", ""),
            title=p.payload.get("title", ""),
            text=p.payload.get("text", ""),
            score=float(p.score),
        )
        for p in points
    ]


def hybrid_search(
    query: str,
    top_k: int | None = None,
    source_types: list[str] | None = None,
    client: QdrantClient | None = None,
) -> list[Hit]:
    """Dense + BM25 retrieval fused with Reciprocal Rank Fusion.

    Dense catches paraphrase ("how do I undo a release" -> "rollback"); BM25
    catches the exact identifiers enterprise search lives on (`dp-132-usw`,
    error codes, ticket ids). RRF merges the two rankings without needing the
    two score scales to be comparable.
    """
    client = client or get_client()
    top_k = top_k or settings.retrieve_top_k

    dense_vec = embed_dense_query(query).tolist()
    sparse = next(get_sparse_encoder().query_embed(query))
    sparse_vec = models.SparseVector(
        indices=sparse.indices.tolist(), values=sparse.values.tolist()
    )

    flt = _source_filter(source_types)
    # The filter goes on each prefetch branch, not the outer query: with a fusion
    # query the outer filter is not applied to the prefetched candidates.
    result = client.query_points(
        collection_name=settings.qdrant_collection,
        prefetch=[
            models.Prefetch(
                query=dense_vec, using=settings.dense_vector_name,
                limit=top_k * 2, filter=flt,
            ),
            models.Prefetch(
                query=sparse_vec, using=settings.sparse_vector_name,
                limit=top_k * 2, filter=flt,
            ),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=top_k,
        with_payload=True,
    )

    return _to_hits(result.points)


def dense_search(
    query: str,
    top_k: int | None = None,
    source_types: list[str] | None = None,
    client: QdrantClient | None = None,
) -> list[Hit]:
    """Dense-vector-only retrieval — the 'before' baseline for Sprint 4.

    Deliberately no BM25 and no fusion, so the eval can show what hybrid search
    and reranking actually buy us.
    """
    client = client or get_client()
    top_k = top_k or settings.retrieve_top_k

    result = client.query_points(
        collection_name=settings.qdrant_collection,
        query=embed_dense_query(query).tolist(),
        using=settings.dense_vector_name,
        query_filter=_source_filter(source_types),
        limit=top_k,
        with_payload=True,
    )
    return _to_hits(result.points)


def sparse_search(
    query: str,
    top_k: int | None = None,
    source_types: list[str] | None = None,
    client: QdrantClient | None = None,
) -> list[Hit]:
    """BM25-only retrieval (Qdrant applies IDF server-side).

    On this corpus BM25 alone recalls as much as hybrid search: the questions
    stack exact names, ids and dates, which keyword matching sums up, while a
    small embedding model returns same-topic-but-wrong documents.
    """
    client = client or get_client()
    top_k = top_k or settings.retrieve_top_k
    sparse = next(get_sparse_encoder().query_embed(query))
    result = client.query_points(
        collection_name=settings.qdrant_collection,
        query=models.SparseVector(indices=sparse.indices.tolist(), values=sparse.values.tolist()),
        using=settings.sparse_vector_name,
        query_filter=_source_filter(source_types),
        limit=top_k,
        with_payload=True,
    )
    return _to_hits(result.points)
