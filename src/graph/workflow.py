"""The LangGraph RAG pipeline.

    retrieve -> rerank -> (gate) -> generate
                            \\-> refuse

Why a graph rather than a straight function: the gate is a real branch. A
question whose best reranked chunk scores below the threshold must NOT reach the
LLM at all — that is what stops the model inventing an answer for the
`info_not_found` questions in the benchmark.
"""

from __future__ import annotations

import time
from typing import Annotated, Any, Literal, TypedDict

from langgraph.graph import END, StateGraph

from src.config import settings
from src.graph.prompts import REFUSAL_MESSAGE, SYSTEM_PROMPT, USER_TEMPLATE, build_context
from src.retrieval.embedders import get_reranker
from src.retrieval.store import Hit, hybrid_search, sparse_search


class GraphState(TypedDict, total=False):
    # ---- inputs ----
    question: str
    source_types: list[str] | None
    top_k: int
    rerank_k: int
    threshold: float
    # ---- working state ----
    retrieved: list[Hit]
    reranked: list[Hit]
    top_score: float
    # ---- outputs ----
    answer: str
    refused: bool
    cited_doc_ids: list[str]
    timings_ms: dict[str, float]


def _timed(state: GraphState, name: str, started: float) -> dict[str, float]:
    t = dict(state.get("timings_ms") or {})
    t[name] = round((time.perf_counter() - started) * 1000, 1)
    return t


# ---------------------------------------------------------------- nodes ----

def retrieve(state: GraphState) -> dict[str, Any]:
    """First-stage search: BM25 only, or hybrid dense + BM25 fused with RRF (RETRIEVAL_MODE)."""
    t0 = time.perf_counter()
    search = sparse_search if settings.retrieval_mode == "bm25" else hybrid_search
    hits = search(
        state["question"],
        top_k=state.get("top_k") or settings.retrieve_top_k,
        source_types=state.get("source_types"),
    )
    return {"retrieved": hits, "timings_ms": _timed(state, "retrieve", t0)}


def rerank(state: GraphState) -> dict[str, Any]:
    """Cross-encode (question, chunk) pairs and keep the best chunk per doc_id.

    RRF ranks by *position* in two lists; a cross-encoder actually reads the
    question and the chunk together, so it is far better at deciding relevance.
    We dedupe to unique doc_ids because the answer cites documents, not chunks,
    and six copies of one document would crowd out five other sources.
    """
    t0 = time.perf_counter()
    hits = state.get("retrieved") or []
    if not hits:
        return {"reranked": [], "top_score": float("-inf"), "timings_ms": _timed(state, "rerank", t0)}

    scores = get_reranker().score(state["question"], [h.text for h in hits])
    scored = sorted(
        (Hit(h.doc_id, h.chunk_index, h.source_type, h.title, h.text, float(s))
         for h, s in zip(hits, scores)),
        key=lambda h: h.score,
        reverse=True,
    )

    best_per_doc: dict[str, Hit] = {}
    for h in scored:
        if h.doc_id not in best_per_doc:
            best_per_doc[h.doc_id] = h
    top = list(best_per_doc.values())[: state.get("rerank_k") or settings.rerank_top_k]

    return {
        "reranked": top,
        "top_score": top[0].score if top else float("-inf"),
        "timings_ms": _timed(state, "rerank", t0),
    }


def gate(state: GraphState) -> Literal["generate", "refuse"]:
    """Conditional edge: is the best evidence good enough to answer at all?"""
    threshold = state.get("threshold")
    threshold = settings.rerank_score_threshold if threshold is None else threshold
    return "generate" if state.get("top_score", float("-inf")) >= threshold else "refuse"


def refuse(state: GraphState) -> dict[str, Any]:
    """Deterministic 'not found' answer — no LLM call, so it cannot hallucinate."""
    return {"answer": REFUSAL_MESSAGE, "refused": True, "cited_doc_ids": []}


def generate(state: GraphState) -> dict[str, Any]:
    """Ask the local Ollama model, grounded strictly in the reranked context."""
    t0 = time.perf_counter()
    from openai import OpenAI

    hits = state.get("reranked") or []
    client = OpenAI(
        base_url=settings.ollama_base_url,
        api_key=settings.ollama_api_key,
        timeout=settings.llm_timeout_s,
    )
    response = client.chat.completions.create(
        model=settings.ollama_model,
        temperature=settings.llm_temperature,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_TEMPLATE.format(
                context=build_context(hits), question=state["question"]
            )},
        ],
    )
    answer = (response.choices[0].message.content or "").strip()

    # Which of the supplied documents did the model actually cite?
    cited = [h.doc_id for h in hits if h.doc_id in answer]
    return {
        "answer": answer,
        "refused": False,
        "cited_doc_ids": cited,
        "timings_ms": _timed(state, "generate", t0),
    }


# ---------------------------------------------------------------- graph ----

def build_graph():
    g = StateGraph(GraphState)
    g.add_node("retrieve", retrieve)
    g.add_node("rerank", rerank)
    g.add_node("generate", generate)
    g.add_node("refuse", refuse)

    g.set_entry_point("retrieve")
    g.add_edge("retrieve", "rerank")
    g.add_conditional_edges("rerank", gate, {"generate": "generate", "refuse": "refuse"})
    g.add_edge("generate", END)
    g.add_edge("refuse", END)
    return g.compile()


_graph = None


def get_graph():
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph


def answer_question(
    question: str,
    source_types: list[str] | None = None,
    top_k: int | None = None,
    rerank_k: int | None = None,
    threshold: float | None = None,
) -> GraphState:
    """Convenience wrapper used by the CLI test, the eval and the API."""
    t0 = time.perf_counter()
    state: GraphState = get_graph().invoke({
        "question": question,
        "source_types": source_types,
        "top_k": top_k or settings.retrieve_top_k,
        "rerank_k": rerank_k or settings.rerank_top_k,
        "threshold": settings.rerank_score_threshold if threshold is None else threshold,
    })
    timings = dict(state.get("timings_ms") or {})
    timings["total"] = round((time.perf_counter() - t0) * 1000, 1)
    state["timings_ms"] = timings
    return state
