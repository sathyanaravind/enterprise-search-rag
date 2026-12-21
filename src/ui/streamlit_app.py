"""Streamlit front end for the RAG API.

    scripts/run_streamlit.sh            # starts the API if needed, then this app
    # or, with the API already running on :8000:
    streamlit run src/ui/streamlit_app.py

Why a separate client: the app holds no models and no index. It only calls the
FastAPI endpoints (/health, /v1/samples, /v1/search), so it starts in a second
and shows exactly what any other API client would get.
"""

from __future__ import annotations

import os
import time

import httpx
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")
TIMEOUT_S = 300  # a local 4B model can take ~1 min per answer on a laptop
SOURCE_TYPES = ["confluence", "jira", "slack", "gmail", "google_drive",
                "github", "linear", "hubspot", "fireflies"]

st.set_page_config(page_title="Enterprise Search RAG", page_icon="🔎", layout="wide")


# ------------------------------------------------------------- API calls ----

@st.cache_data(ttl=30, show_spinner=False)
def get_health() -> dict | None:
    try:
        return httpx.get(f"{API_URL}/health", timeout=10).json()
    except httpx.HTTPError:
        return None


@st.cache_data(show_spinner=False)
def get_samples() -> list[dict]:
    return httpx.get(f"{API_URL}/v1/samples", timeout=10).json()


def search(question: str, source_types: list[str], threshold: float | None) -> dict:
    """POST /v1/search; returns the response plus the round-trip time seen by this client."""
    body = {"question": question, "source_types": source_types or None, "threshold": threshold}
    t0 = time.perf_counter()
    r = httpx.post(f"{API_URL}/v1/search", json=body, timeout=TIMEOUT_S)
    r.raise_for_status()
    out = r.json()
    out["client_s"] = time.perf_counter() - t0
    return out


# ------------------------------------------------------------- rendering ----

def render_result(res: dict, expected: set[str] | None = None) -> None:
    """Answer, sources and timings. `expected` = gold doc ids, when known."""
    if res["refused"]:
        st.warning("**Refused by the gate** - the best reranker score "
                   f"({res['top_rerank_score']}) is below the threshold, so no LLM was called.")
    st.markdown(res["answer"])

    t = res["timings_ms"]
    cols = st.columns(4)
    for col, key, label in zip(cols, ("retrieve", "rerank", "generate", "request_total"),
                               ("Search", "Rerank", "Generate", "Total (server)")):
        col.metric(label, f"{t[key] / 1000:.1f} s" if key in t else "-")

    cited = set(res["cited_doc_ids"])
    st.markdown(f"**Sources** - the {len(res['documents'])} documents the model was shown"
                + (" (✅ = a gold document for this question)" if expected is not None else ""))
    for d in res["documents"]:
        tags = []
        if expected is not None and d["doc_id"] in expected:
            tags.append("✅ gold")
        if d["doc_id"] in cited:
            tags.append("📎 cited")
        label = f"{d['title'] or d['doc_id']}  ·  {d['source_type']}  ·  score {d['rerank_score']:+.2f}"
        with st.expander(label + ("  —  " + ", ".join(tags) if tags else "")):
            st.caption(d["doc_id"])
            st.write(d["snippet"] + " …")


def checks(sample: dict, res: dict) -> dict:
    """Rule-based checks against the benchmark's gold data (no LLM judge)."""
    expected = set(sample["expected_doc_ids"])
    shown = {d["doc_id"] for d in res["documents"]}
    unanswerable = sample["question_type"] == "info_not_found"
    if unanswerable:
        # Only the gate's refusal is detected here; the LLM may still say "not found"
        # in its own words, so an unrefused answer is flagged for reading, not failed.
        refusal = "✅ refused" if res["refused"] else "⚠️ answered - read it: the data has no answer"
    else:
        refusal = "❌ wrongly refused" if res["refused"] else "✅ answered"
    return {
        "type": sample["question_type"],
        "refusal check": refusal,
        "gold doc found": "-" if unanswerable else ("✅" if expected & shown else "❌"),
        "gold doc cited": "-" if unanswerable else ("✅" if expected & set(res["cited_doc_ids"]) else "❌"),
        "time (s)": round(res["client_s"], 1),
    }


# --------------------------------------------------------------- sidebar ----

health = get_health()
with st.sidebar:
    st.header("System")
    if health is None:
        st.error(f"API not reachable at {API_URL}.\n\nStart it with `scripts/serve.sh`.")
        st.stop()
    m = health["models"]
    st.success(f"API up · {health['qdrant']['points']:,} chunks")
    st.markdown(
        f"- **Search:** `{health.get('retrieval_mode', '?')}`\n"
        f"- **Reranker:** `{m['reranker']}`\n"
        f"- **LLM:** `{m['llm']}`\n"
        f"- **Refusal threshold:** `{health.get('refusal_threshold')}`\n"
        f"- **Collection:** `{health['qdrant']['collection']}`"
    )
    st.header("Options")
    sources = st.multiselect("Only search these sources", SOURCE_TYPES,
                             help="Empty = search everything.")
    override = st.checkbox("Override refusal threshold")
    threshold = (st.number_input("Threshold", value=float(health.get("refusal_threshold") or 0.0), step=0.5)
                 if override else None)
    st.caption("Answers take ~30-60 s on a laptop: the local LLM writes the whole answer before replying.")


# ------------------------------------------------------------------ main ----

st.title("🔎 Enterprise Search RAG")
st.caption("Local, open-source RAG over EnterpriseRAG-Bench: Slack, Gmail, Jira, Confluence, "
           "GitHub, Linear, HubSpot, Google Drive and Fireflies.")

ask_tab, sample_tab = st.tabs(["Ask a question", "Test with 5 sample questions"])

with ask_tab:
    with st.form("ask"):
        question = st.text_area("Question", placeholder="e.g. What caused the spike in 502 errors "
                                "on the embeddings endpoint in March?")
        go = st.form_submit_button("Search", type="primary")
    if go and question.strip():
        with st.spinner("Searching, reranking and writing the answer …"):
            try:
                st.session_state["ask_result"] = search(question.strip(), sources, threshold)
            except httpx.HTTPError as exc:
                st.error(f"Request failed: {exc}")
    if "ask_result" in st.session_state:
        render_result(st.session_state["ask_result"])

with sample_tab:
    samples = get_samples()
    st.markdown(
        "Five questions from the **held-out test set**, one per question type, picked by a fixed "
        "rule (lowest question id of each type), not hand-picked. The last one has **no answer "
        "in the data**, so the right behaviour is to say so. Checks below are rule-based against "
        "the benchmark's gold documents."
    )
    results: dict = st.session_state.setdefault("sample_results", {})

    c1, c2 = st.columns([3, 1])
    labels = [f"{i + 1}. [{s['question_type']}] {s['question']}" for i, s in enumerate(samples)]
    pick = c1.selectbox("Sample question", range(len(samples)), format_func=lambda i: labels[i])
    run_one = c2.button("Run this one", width="stretch")
    run_all = c2.button("Run all 5", type="primary", width="stretch")

    todo = list(range(len(samples))) if run_all else [pick] if run_one else []
    if todo:
        bar = st.progress(0.0, text="Starting …")
        for n, i in enumerate(todo):
            bar.progress(n / len(todo), text=f"Question {i + 1} of {len(samples)} …")
            try:
                results[samples[i]["question_id"]] = search(samples[i]["question"], sources, threshold)
            except httpx.HTTPError as exc:
                st.error(f"Question {i + 1} failed: {exc}")
        bar.progress(1.0, text="Done")

    done = [s for s in samples if s["question_id"] in results]
    if done:
        st.subheader("Summary")
        st.dataframe([{"#": samples.index(s) + 1, **checks(s, results[s["question_id"]])} for s in done],
                     hide_index=True, width="stretch")
        for s in done:
            res = results[s["question_id"]]
            with st.container(border=True):
                st.markdown(f"**{samples.index(s) + 1}. [{s['question_type']}]** {s['question']}")
                left, right = st.columns(2)
                with left:
                    st.markdown("**System answer**")
                    render_result(res, expected=set(s["expected_doc_ids"]))
                with right:
                    st.markdown("**Gold answer (from the benchmark)**")
                    st.info(s["gold_answer"])
