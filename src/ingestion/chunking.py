"""Turn raw documents into retrieval-ready chunks.

Rules (from the sprint brief):
  * a short document (< CHUNK_TOKENS) stays a single chunk — splitting it would
    only scatter its meaning across points;
  * a long document is cut into ~CHUNK_TOKENS windows with 15% overlap, so a
    fact sitting on a boundary still appears whole in one of the windows;
  * every chunk is prefixed with "[source_type | title]" so the embedding (and
    the reranker, and the LLM) knows where the text came from. A Slack thread
    and a Confluence runbook mean different things even with identical wording.

Token counts use the embedding model's own tokenizer, because "500 tokens" only
means something relative to the model that has to fit them in its 512-token
window. The prefix counts against that budget so nothing is silently truncated.

Chunk text is always an exact SLICE OF THE ORIGINAL STRING, taken via the
tokenizer's character offsets. Decoding token ids back to text would be lossy:
bge-small is an *uncased* model, so a round-trip lowercases everything and
respaces punctuation ("Sean Gallagher" -> "sean gallagher", "dp-132-usw" ->
"dp - 132 - usw"). The reranker and the LLM read this text, and enterprise
answers hinge on exact identifiers, so the original characters must survive.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from transformers import AutoTokenizer

from src.config import settings


@lru_cache(maxsize=4)
def get_tokenizer(model_name: str):
    """Cached: loading a tokenizer costs ~1s and we call this per document."""
    return AutoTokenizer.from_pretrained(model_name)


def make_prefix(source_type: str, title: str) -> str:
    return f"[{source_type} | {title}]"


@dataclass
class Chunk:
    doc_id: str
    chunk_index: int
    source_type: str
    title: str
    text: str  # prefix + body, i.e. exactly what gets embedded


def _slice(content: str, offsets: list[tuple[int, int]], start: int, end: int) -> str:
    """Original-text substring covered by tokens [start:end)."""
    window = offsets[start:end]
    if not window:
        return ""
    return content[window[0][0] : window[-1][1]].strip()


def _n_tokens(tok, text: str) -> int:
    return len(tok.encode(text, add_special_tokens=False))


def chunk_document(
    doc: dict,
    chunk_tokens: int | None = None,
    overlap_ratio: float | None = None,
    model_name: str | None = None,
) -> list[Chunk]:
    """Split one document dict (doc_id/source_type/title/content) into chunks."""
    chunk_tokens = chunk_tokens or settings.chunk_tokens
    overlap_ratio = settings.chunk_overlap_ratio if overlap_ratio is None else overlap_ratio
    tok = get_tokenizer(model_name or settings.embedding_model)

    source_type = doc.get("source_type") or "unknown"
    title = (doc.get("title") or "").strip() or "Untitled"
    prefix = make_prefix(source_type, title)
    content = (doc.get("content") or "").strip()
    if not content:
        return []

    # Reserve room for the prefix (+2 for the model's [CLS]/[SEP]) so a chunk
    # never overflows the encoder and loses its tail.
    body_budget = max(64, chunk_tokens - _n_tokens(tok, prefix) - 2)

    enc = tok(content, add_special_tokens=False, return_offsets_mapping=True)
    offsets: list[tuple[int, int]] = [tuple(o) for o in enc["offset_mapping"]]
    n = len(offsets)
    if n == 0:
        return []

    def emit(start: int, end: int, index: int) -> Chunk | None:
        """Build one chunk, shrinking the window if the real string overflows.

        Why shrink: the budget is counted in body tokens, but the stored text is
        "prefix\\nbody" and re-encoding that whole string can cost a token or two
        more than the parts did. We measure the actual string rather than guess
        a safety margin.
        """
        e = end
        while e > start:
            body = _slice(content, offsets, start, e)
            if not body:
                return None
            text = f"{prefix}\n{body}"
            if _n_tokens(tok, text) <= chunk_tokens:
                return Chunk(doc["doc_id"], index, source_type, title, text)
            e -= 8
        return None

    # Short document -> exactly one chunk.
    if n <= body_budget:
        c = emit(0, n, 0)
        return [c] if c else []

    # Long document -> sliding window with `overlap_ratio` overlap.
    stride = max(1, body_budget - int(body_budget * overlap_ratio))
    chunks: list[Chunk] = []
    for start in range(0, n, stride):
        c = emit(start, min(start + body_budget, n), len(chunks))
        if c:
            chunks.append(c)
        if start + body_budget >= n:
            break  # last window already covered the tail
    return chunks


def chunk_documents(docs: list[dict], **kw) -> list[Chunk]:
    out: list[Chunk] = []
    for d in docs:
        out.extend(chunk_document(d, **kw))
    return out
