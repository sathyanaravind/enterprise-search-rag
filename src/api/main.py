"""FastAPI wrapper around the LangGraph RAG pipeline.

    uvicorn src.api.main:app --port 8000

Endpoints
    GET  /            - demo web UI (search box, answer, cited sources, timings)
    GET  /health      - liveness + which models and backends are wired up
    GET  /v1/samples  - 5 held-out benchmark questions with their gold answers
    POST /v1/search   - run a question through retrieve -> rerank -> gate -> generate

The Streamlit front end (src/ui/streamlit_app.py) is a client of these endpoints.
"""

from __future__ import annotations

import json
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from src.api.tracing import get_tracer, setup_tracing
from src.config import PROJECT_ROOT, settings

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("rag.api")


class SearchRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Natural-language question.")
    source_types: list[str] | None = Field(
        default=None, description="Optional source_type allow-list, e.g. ['confluence','jira']."
    )
    top_k: int | None = Field(default=None, ge=1, le=200, description="Candidates to retrieve.")
    rerank_k: int | None = Field(default=None, ge=1, le=50, description="Documents to keep after reranking.")
    threshold: float | None = Field(default=None, description="Override the refusal threshold.")


class RetrievedDoc(BaseModel):
    doc_id: str
    source_type: str
    title: str
    rerank_score: float
    snippet: str


class SampleQuestion(BaseModel):
    question_id: str
    question_type: str
    question: str
    gold_answer: str
    expected_doc_ids: list[str]


class SearchResponse(BaseModel):
    question: str
    answer: str
    refused: bool
    cited_doc_ids: list[str]
    documents: list[RetrievedDoc]
    top_rerank_score: float | None
    timings_ms: dict[str, float]


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Warm the models at startup so the first real request is not 10s slower
    # than the rest, which would wreck the P99 in the latency test.
    setup_tracing()
    from src.graph.workflow import get_graph
    from src.retrieval.embedders import get_dense_encoder, get_reranker, get_sparse_encoder
    from src.retrieval.store import get_client

    log.info("warming models ...")
    get_dense_encoder(); get_sparse_encoder(); get_reranker(); get_client(); get_graph()
    log.info("ready")
    yield


app = FastAPI(
    title="Enterprise Search RAG",
    version="1.0.0",
    description="Local, open-source RAG over EnterpriseRAG-Bench (BM25 or hybrid search + reranker + refusal gate).",
    lifespan=lifespan,
)


STATIC_DIR = Path(__file__).parent / "static"


@app.get("/", include_in_schema=False)
def ui() -> FileResponse:
    """The single-page demo UI (src/api/static/index.html)."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health() -> dict:
    from src.retrieval.store import get_client, is_server

    try:
        client = get_client()
        count = client.count(settings.qdrant_collection, exact=True).count
        backend = "server" if is_server(client) else "local"
    except Exception as exc:  # noqa: BLE001
        count, backend = -1, f"unavailable ({type(exc).__name__})"

    return {
        "status": "ok",
        "qdrant": {"backend": backend, "collection": settings.qdrant_collection, "points": count},
        "models": {
            "embedding": settings.embedding_model,
            "sparse": settings.sparse_model,
            "reranker": settings.reranker_model,
            "llm": settings.ollama_model,
        },
        "retrieval_mode": settings.retrieval_mode,
        "refusal_threshold": settings.rerank_score_threshold,
        "phoenix": settings.phoenix_endpoint,
    }


# Five question types that show different behaviour, including one the system
# should refuse. Taken from the held-out generation eval set by a fixed rule
# (lowest question_id of each type), so they are not hand-picked successes.
SAMPLE_TYPES = ("basic", "semantic", "project_related", "conflicting_info", "info_not_found")
SAMPLES_PATH = PROJECT_ROOT / "data/splits/gen_eval_test.jsonl"


@app.get("/v1/samples", response_model=list[SampleQuestion])
def samples() -> list[SampleQuestion]:
    rows = [json.loads(l) for l in SAMPLES_PATH.open(encoding="utf-8")]
    out = []
    for t in SAMPLE_TYPES:
        q = min((r for r in rows if r["question_type"] == t), key=lambda r: r["question_id"])
        out.append(SampleQuestion(**{k: q[k] for k in SampleQuestion.model_fields}))
    return out


@app.post("/v1/search", response_model=SearchResponse)
def search(req: SearchRequest) -> SearchResponse:
    from src.graph.workflow import answer_question

    tracer = get_tracer()
    t0 = time.perf_counter()
    # One parent span per request, so Phoenix shows retrieval, reranking and the
    # LLM call nested under the request that caused them.
    with tracer.start_as_current_span("rag.search") as span:
        span.set_attribute("openinference.span.kind", "CHAIN")
        span.set_attribute("input.value", req.question)
        try:
            state = answer_question(
                req.question,
                source_types=req.source_types,
                top_k=req.top_k,
                rerank_k=req.rerank_k,
                threshold=req.threshold,
            )
        except Exception as exc:  # noqa: BLE001
            log.exception("search failed")
            raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc

        docs = [
            RetrievedDoc(
                doc_id=h.doc_id,
                source_type=h.source_type,
                title=h.title,
                rerank_score=round(h.score, 4),
                snippet=h.text.split("\n", 1)[-1][:300],
            )
            for h in state.get("reranked", [])
        ]
        timings = dict(state.get("timings_ms") or {})
        timings["request_total"] = round((time.perf_counter() - t0) * 1000, 1)

        span.set_attribute("output.value", state.get("answer", "")[:2000])
        span.set_attribute("rag.refused", bool(state.get("refused")))
        span.set_attribute("rag.n_documents", len(docs))

        return SearchResponse(
            question=req.question,
            answer=state.get("answer", ""),
            refused=bool(state.get("refused")),
            cited_doc_ids=state.get("cited_doc_ids", []),
            documents=docs,
            top_rerank_score=(round(state["top_score"], 4)
                              if state.get("top_score") not in (None, float("-inf")) else None),
            timings_ms=timings,
        )
