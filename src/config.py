"""Single source of truth for configuration, read from .env.

Why one module: every sprint (indexing, graph, eval, API) needs the same model
names and thresholds. Importing them from one place means changing .env changes
the whole app, with no values hard-coded in five files.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _f(key: str, default: str) -> float:
    return float(os.getenv(key, default))


def _i(key: str, default: str) -> int:
    return int(os.getenv(key, default))


@dataclass(frozen=True)
class Settings:
    # ---- Qdrant ----
    qdrant_url: str = os.getenv("QDRANT_URL", "http://localhost:6333")
    qdrant_collection: str = os.getenv("QDRANT_COLLECTION", "enterprise_rag")
    # Fallback when no Qdrant server is reachable: qdrant-client's embedded local
    # mode, which writes to this directory. Same API, no Docker required.
    #
    # NOTE this deliberately defaults OUTSIDE the project. This project sits under
    # ~/Documents, which macOS syncs to iCloud ("Desktop & Documents Folders").
    # iCloud then tries to upload the multi-MB store on every write, and the
    # indexer blocks on the filesystem for minutes at a time. Keeping the store in
    # ~/.cache avoids that, and keeps a binary blob out of your iCloud quota.
    qdrant_local_path: Path = Path(
        os.getenv("QDRANT_LOCAL_PATH", str(Path.home() / ".cache" / "enterprise-search-rag" / "qdrant_local"))
    ).expanduser()
    prefer_local: bool = os.getenv("QDRANT_PREFER_LOCAL", "false").lower() == "true"

    # ---- Models ----
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    sparse_model: str = os.getenv("SPARSE_MODEL", "Qdrant/bm25")
    reranker_model: str = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L6-v2")

    # ---- Local LLM (Ollama, OpenAI-compatible API) ----
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
    ollama_api_key: str = os.getenv("OLLAMA_API_KEY", "ollama")
    # The eval judge is a separate setting so the ANSWER model can be swapped
    # (e.g. to compare gemma3:4b vs qwen2.5:7b) while every candidate is graded
    # by the same judge. Defaults to the answer model, which keeps old behaviour.
    judge_model: str = os.getenv("JUDGE_MODEL") or os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
    llm_temperature: float = _f("LLM_TEMPERATURE", "0.0")
    llm_timeout_s: float = _f("LLM_TIMEOUT_S", "180")

    # ---- Observability ----
    phoenix_endpoint: str = os.getenv("PHOENIX_COLLECTOR_ENDPOINT", "http://localhost:6006")
    phoenix_project: str = os.getenv("PHOENIX_PROJECT_NAME", "enterprise-search-rag")

    # ---- Chunking / retrieval ----
    chunk_tokens: int = _i("CHUNK_TOKENS", "500")
    chunk_overlap_ratio: float = _f("CHUNK_OVERLAP_RATIO", "0.15")
    # First-stage retrieval feeding the reranker: "hybrid" (dense + BM25, RRF) or
    # "bm25" (keyword only). On the 10K tier, BM25 + bge-reranker-base matched the
    # hybrid variants within noise and skips the dense leg, so it was selected
    # (data/runs/enterprise_rag_10k/report.md).
    retrieval_mode: str = os.getenv("RETRIEVAL_MODE", "hybrid")
    retrieve_top_k: int = _i("RETRIEVE_TOP_K", "30")
    rerank_top_k: int = _i("RERANK_TOP_K", "6")
    # Below this top reranker score the graph refuses instead of answering.
    # Cross-encoder logits are unbounded and their useful range is corpus-specific,
    # so do NOT guess this: run scripts/calibrate_threshold.py (or, from cached
    # scores, scripts/calibrate_threshold_cached.py). It is specific to the
    # reranker AND the corpus - it never transfers when either changes.
    rerank_score_threshold: float = _f("RERANK_SCORE_THRESHOLD", "-2.5")

    # ---- Dev sample ----
    dev_docs_path: Path = PROJECT_ROOT / os.getenv("DEV_DOCS_PATH", "data/dev_docs.jsonl")
    dev_questions_path: Path = PROJECT_ROOT / os.getenv("DEV_QUESTIONS_PATH", "data/dev_questions.jsonl")

    # Names of the two vectors stored per point; referenced by indexer and search.
    dense_vector_name: str = "dense"
    sparse_vector_name: str = "bm25"


settings = Settings()
