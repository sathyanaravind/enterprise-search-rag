# Open-Source Enterprise Search RAG

A fully local, open-source RAG (retrieval-augmented generation) system for enterprise search. It runs over
[`onyx-dot-app/EnterpriseRAG-Bench`](https://huggingface.co/datasets/onyx-dot-app/EnterpriseRAG-Bench),
a benchmark of about 512k company documents from Slack, Gmail, Jira, Confluence, GitHub,
Linear, HubSpot, Google Drive and Fireflies, plus 500 questions with gold answers.

There are no API keys and no hosted services. Retrieval, reranking, generation, the vector
database and tracing all run on one laptop (MacBook Air M3, 16 GB, no fan).

```
question -> BM25 top 30 chunks -> rerank (bge-reranker-base) -> gate -> answer with citations (gemma3:4b via Ollama)
                                                                  \-> refuse
```

## Results

All numbers come from a **10,000-document corpus** with 36,134 chunks. It holds every gold
document for the 500 questions plus random distractors; see [Limitations](#limitations).

### End to end: 60 held-out test questions, `gemma3:4b`, graded by `llama3`

| Metric | Baseline (dense only, no gate) | v1: hybrid + MiniLM | **v2: BM25 + bge-reranker-base** |
|---|---|---|---|
| Right document in the top 6 (Recall@6) | 77.0% | 88.2% | **91.2%** |
| Answer score (judge: correctness × completeness) | 0.664 | **0.778** | 0.748 |
| Answers citing a correct (gold) document | 66.7% | 79.2% | **81.2%** |
| Answers citing a document never shown to it | 1.7% | **0.0%** | 1.8% |
| Wrongly refused an answerable question | **0.0%** | 5.8% | 5.8% |
| Correctly refused an unanswerable question (n=8) | 12.5% | **37.5%** | 12.5% |

- **v2 is the current system.** It was chosen on retrieval, which has 470 questions and
  significant results. On answers, v1 and v2 are tied: the v2 − v1 answer score is −0.035,
  95% CI [−0.151, +0.081], on the 52 answerable questions.
- **Refusals:** v1 refused 3 of the 8 unanswerable questions and v2 refused 1. With 8
  questions, the difference is 2 questions, which may be chance.
- Citation checks are rule-based (regex on document ids), not judged by an LLM.
- Sources: [`generation_eval.md`](data/runs/enterprise_rag_10k/generation_eval.md) (v2) and
  [`generation_eval_hybrid_minilm.md`](data/runs/enterprise_rag_10k/generation_eval_hybrid_minilm.md) (v1).

### Retrieval: 10 configurations, no LLM involved

| Config | R@6 | R@10 | nDCG@10 |
|---|---|---|---|
| Dense only (`bge-small`) | 68.5 | 72.3 | 62.1 |
| BM25 only | 87.0 | 90.1 | 83.4 |
| Hybrid, RRF k=2 (Qdrant's built-in) | 86.1 | 89.9 | 81.7 |
| Hybrid, RRF k=60 | 82.9 | 89.3 | 78.8 |
| BM25 + MiniLM reranker | 85.1 | 89.7 | 82.1 |
| Hybrid k=2 + MiniLM reranker (v1) | 86.0 | 91.5 | 82.1 |
| Hybrid k=60 + MiniLM reranker | 86.1 | 91.2 | 81.8 |
| **BM25 + bge-reranker-base (v2, selected)** | **89.1** | 91.6 | 84.6 |
| Hybrid k=2 + bge-reranker-base | 90.1 | **93.2** | 86.0 |
| Hybrid k=60 + bge-reranker-base | **90.4** | 92.4 | **86.1** |

- Scores are pooled over all 470 questions with gold documents, chosen by repeated 2-fold
  cross-validation.
- **Selection rule, fixed in advance:** take the best out-of-fold R@6, but prefer a cheaper
  config if its CI against the best includes zero. Hybrid k=60 + bge was best. BM25 + bge is
  within noise of it (−1.3, CI [−2.9, +0.2]) and skips the dense search, so it was selected.
- **Against v1:** +3.0 R@6, CI [+0.5, +5.7]. **Against BM25 alone:** +2.0, CI [−0.2, +4.3].
- Full tables and per-type results:
  [`report.md`](data/runs/enterprise_rag_10k/report.md).

### Model selection: 3 local LLMs on 12 questions, same retrieved context (v1 retrieval)

| | `gemma3:4b` | `phi4-mini` | `qwen2.5:7b` |
|---|---|---|---|
| Answer score | **0.842** | 0.707 | 0.833 |
| Wrong refusals | **10%** | 30% | 20% |
| Cites a correct document | 88.9% | 57.1% | **100%** |
| Median time per answer | 38 s | **24 s** | 68 s |

The rule was fixed before the run: safety first, then answer score (scores within 0.05 count
as tied), then speed. **`gemma3:4b` was chosen**: it tied with `qwen2.5:7b` and ran about 1.8×
faster. Twelve questions can only rule out clearly worse models. Source:
[`bakeoff_comparison.md`](data/runs/enterprise_rag_10k/bakeoff_comparison.md).

## What I found

1. **Keyword search beats embeddings on this data.** BM25 reaches 87.0 R@6, against 68.5 for
   dense search. On "semantic" questions the dense model's R@10 is 45.1, against 79.4 for
   BM25. For 44 test questions, no gold document appears anywhere in dense search's top 100
   chunks; for BM25 that happens 9 times. When I read the misses, dense search returned
   documents on the right topic that were the wrong document: in a corpus from one company
   everything looks alike. The questions pile up specific details (service names, regions,
   dates), and BM25 adds up those exact matches. See
   [`dense_failures.md`](data/runs/enterprise_rag_10k/dense_failures.md).

2. **The reranker was the bottleneck, not first-stage search.** The right document is in the
   30 retrieved chunks about 95% of the time, yet with MiniLM only 86% made the top 6. A
   bigger cross-encoder (`bge-reranker-base`, 278M vs 22M parameters) closed part of that gap,
   reaching 89–90%. With MiniLM, reranking BM25 results made them worse (85.1 vs 87.0).

3. **Better retrieval did not mean better answers.** v2 finds the right document more often,
   but its answer score tied with v1's. Of the 9 answers that got clearly worse, 8 had the right
   document in context both times; the ninth was a new wrong refusal. The remaining errors are
   in generation (a 4B model) and in judge variance, not in retrieval.

4. **Refusing well is the hard part.** The gate refuses when the reranker's best score is below
   a threshold calibrated on the dev split. The threshold has to be recalibrated for each
   reranker, because each scores on its own scale:

   | Setup | Cutoff | Dev: unanswerable refused | Dev: answerable wrongly refused | Test: unanswerable refused |
   |---|---|---|---|---|
   | v1 (MiniLM) | −1.457 | 33% (n=12) | 9.1% | 3 of 8 |
   | v2 (bge) | −0.845 | 42% (n=12) | 4.5% | 1 of 8 |

   Unanswerable and answerable questions have overlapping scores, so neither reranker
   separates them well. This matches public work on this benchmark: the top reranker score is
   a weak signal for whether an answer exists.

5. **Qdrant's built-in RRF uses k=2, not the usual 60.** This is hard-coded in
   `qdrant_client/hybrid/fusion.py`. I tested both offline; neither changed the conclusion.

6. **The evaluation itself needed care.**
   - **Separate grading:** generating and judging in one pass made Ollama swap models on every
     question on 16 GB, which corrupted the timings. The final pipeline caches retrieval, runs
     the answer model alone, and grades everything in a separate pass.
   - **No self-grading:** the judge (`llama3`, from Meta) is a different model family from
     every candidate.
   - **Scores must match:** loaded with default settings, `bge-reranker-base` gets a sigmoid
     on its output, which would have silently moved every score off the calibrated scale. The
     live app now loads rerankers through the same code as the eval. A check confirmed live and
     cached scores match exactly.

## Method

- **Corpus tiers.** [`build_tiers.py`](src/ingestion/build_tiers.py) takes all 722 gold
  documents for the 500 questions and adds uniformly sampled distractors. The 10K, 25K and
  50K tiers are nested.
- **Frozen split.** 100 dev questions are used for sampling, threshold calibration and tuning.
  400 test questions are held out. See [`split_manifest.json`](data/splits/split_manifest.json).
- **Pre-registered decisions.** The experiment plan, what was skipped and why (based on a
  public full-corpus study of this benchmark), and one amendment are recorded in
  [`docs/experiments.md`](docs/experiments.md).
- **Cached retrieval.** Both search legs are queried once per question, and reranker scores
  are cached per (question, chunk). Every fusion and reranking variant is then computed
  offline, and the refusal threshold can be calibrated for any config without rerunning
  anything ([`calibrate_threshold_cached.py`](scripts/calibrate_threshold_cached.py)).
- **Generation eval set.** 60 test questions: all 8 `info_not_found` questions (the whole test
  split has only 8), with the rest stratified by question type. See
  [`make_gen_eval_set.py`](scripts/make_gen_eval_set.py).
- **Generation settings.** Temperature 0. Ollama `num_ctx` is 4096 and prompts are about
  3,200 tokens, so nothing is truncated. A warm-up call runs before timing starts.
- **Metrics.** Document-level Recall@6 (the LLM reads 6 documents), Recall@10, nDCG@10. The
  judge scores correctness and completeness. Refusals are graded only on `info_not_found`,
  because `high_level` questions also have no gold documents but can be answered.

## Limitations

- **The corpus is easier than reality.** In the 10K tier, gold documents are about 51× denser
  than in the full 512k corpus, so absolute recall is optimistic. Comparisons between
  configurations are the point.
- **Small samples.** Refusal accuracy rests on 8 questions, the model bake-off on 12, and the
  answer scores on 60, so differences of a few points there are within noise.
- **Test-split retrieval numbers are not fully blind.** An early report printed them, which is
  why retrieval was chosen by cross-validation (see the amendment in `docs/experiments.md`).
- **Slow on a laptop.** Through the API, one request at a time, on 20 dev questions:
  P50 27 s, P95 51 s. Answers are not streamed, so the user waits the full time.

  | Stage | Mean time |
  |---|---|
  | BM25 retrieval | 1.2 s |
  | Reranking (bge-reranker-base) | 1.5 s |
  | Generation (`gemma3:4b`) | 28.4 s |
  | Whole request when refused (the model is skipped) | ~3 s (fastest request: 3.08 s) |

  The first request after startup took 35 s, including loading the model. In the eval runs,
  generation took a median of 40–65 s per answer, and the same setup varied that much
  between sessions, so treat these as ranges, not constants. See
  [`latency.txt`](data/runs/enterprise_rag_10k/latency.txt).
- **Truncation.** Both rerankers read at most 512 tokens per (question, chunk) pair. Chunks
  are cut at about 500 tokens, so the end of some long chunks is never scored.
- **An LLM judge is an approximation.** It was not checked against human grades.
- **Docker is untested.** The `Dockerfile` and the compose `api` service are written but were
  never built: Docker isn't installed on the development machine.
- **Only `bge-small` was tested as the embedding model.**
  - An earlier `bge-base` comparison searched only part of the corpus, so it was withdrawn;
    see [`embedding_comparison.md`](data/embedding_comparison.md).
  - `Qwen3-Embedding-0.6B` would take about 5.5 h to embed this corpus (measured), and a
    public full-corpus study found it still loses to BM25, so it was not run.
- **`Qwen3-Reranker-0.6B` was only partly run.** On 157 questions of the 25K tier it beat
  MiniLM (+3.5 R@6, CI [+0.5, +6.9]) but tied BM25. At 22.7 s per question it is too slow for
  this laptop.

## Stack

| Layer | Choice |
|---|---|
| Workflow | LangGraph: retrieve → rerank → gate → generate or refuse |
| Vector DB | Qdrant (embedded local mode or Docker), holding `Qdrant/bm25` sparse and `bge-small` dense vectors |
| First-stage search | BM25 top 30 chunks (`RETRIEVAL_MODE=bm25`; `hybrid` = dense + BM25 with RRF) |
| Reranker | `BAAI/bge-reranker-base`, fp16, raw logits; one chunk per document, keep 6 |
| LLM | `gemma3:4b` via Ollama's OpenAI-compatible API; judge `llama3` |
| API | FastAPI: `POST /v1/search`, `GET /v1/samples`, `GET /health` |
| UI | Streamlit client of the API (ask anything, or run 5 benchmark questions with rule-based checks); a minimal HTML page at `/` too |
| Tracing | Arize Phoenix (OpenTelemetry / OpenInference) |

## Run it

```bash
uv venv --python 3.11
uv pip install -r requirements.txt
cp .env.example .env          # already holds the final v2 configuration

ollama serve &
ollama pull gemma3:4b
ollama pull llama3            # only needed to grade answers
```

The final configuration in `.env.example`:

```bash
QDRANT_PREFER_LOCAL=true
QDRANT_COLLECTION=enterprise_rag_10k
QDRANT_LOCAL_PATH=~/.cache/enterprise-search-rag/qdrant_10k
RETRIEVAL_MODE=bm25
RERANKER_MODEL=BAAI/bge-reranker-base
RERANK_SCORE_THRESHOLD=-0.845
OLLAMA_MODEL=gemma3:4b
JUDGE_MODEL=llama3
```

### Quick start on the 2K dev sample

```bash
python -m src.ingestion.sample_data               # 100 questions, 2,043 docs
QDRANT_COLLECTION=enterprise_rag QDRANT_LOCAL_PATH=~/.cache/enterprise-search-rag/qdrant_local \
  python -m src.ingestion.index_qdrant --recreate
```

The −0.845 threshold was calibrated for the 10K tier. Recalibrate it before relying on
refusals on any other corpus.

### Reproduce the 10K results

```bash
# Index (about 36k chunks)
python -m src.ingestion.index_qdrant --docs data/tiers/tier_10k.jsonl --recreate --batch-size 256

# Retrieval experiments (about 5 min, plus about 40 min for bge-reranker-base)
python -m src.eval.retrieval_eval candidates
python -m src.eval.retrieval_eval rerank --reranker minilm
python -m src.eval.retrieval_eval rerank --reranker bge-base
python -m src.eval.retrieval_eval report --out data/runs/enterprise_rag_10k/report.md
python scripts/analyze_dense_failures.py

# Refusal threshold for the selected config, calibrated on dev from cached scores (seconds)
python scripts/calibrate_threshold_cached.py --config bm25+bge-base

# Generation: model bake-off (v1 retrieval), then the v2 eval
python scripts/make_gen_eval_set.py --n 60
scripts/run_model_bakeoff.sh                      # 3 models x 12 questions
scripts/run_switch_eval.sh                        # v2 answers + llama3 grading (~1 h here)
```

`run_switch_eval.sh` reuses the graded baseline answers from the v1 run
(`MODEL=gemma3:4b SKIP_LATENCY=1 scripts/run_final_eval.sh`), after checking that the
baseline's retrieved documents are unchanged.

### Serve it

```bash
scripts/run_streamlit.sh             # starts the API (if needed) + Streamlit UI
open http://localhost:8501
```

The Streamlit app has two tabs:

- **Ask a question:** an answer with citations, the 6 source documents with their
  reranker scores, and per-stage timings. Optional filters by source type and a
  refusal-threshold override.
- **Test with 5 sample questions:** five held-out questions, one per type, picked by a fixed
  rule (lowest id per type), including one with no answer in the data. **Run all 5** shows
  whether the gold document was found and cited, the refusal check, and the gold answer next
  to the system's. In the last run, 4 of 4 answerable questions found and cited their gold
  document. The unanswerable one was not refused: the model answered it anyway, which is
  the weak spot described above.

API only:

```bash
scripts/serve.sh                     # checks Ollama, then starts uvicorn on 127.0.0.1:8000
curl -s -X POST localhost:8000/v1/search -H 'content-type: application/json' \
  --data '{"question":"What is the emergency rollback procedure for a Serving Runtime release?"}'
python scripts/latency_test.py --n 20 --concurrency 1
```

Traces appear in Phoenix at <http://localhost:6006> if it is running
(`scripts/run_phoenix.sh` or `docker compose up -d phoenix`).

## Layout

```
src/
  config.py                 all settings, read from .env
  ingestion/                dev sample, corpus tiers, chunking, Qdrant indexing
  retrieval/
    store.py                Qdrant client; bm25 / hybrid / dense search
    rerankers.py            MiniLM, bge-reranker-base, Qwen3 behind one score() interface
    embedders.py            cached dense / sparse models; the live reranker
  graph/                    LangGraph workflow and prompts
  eval/
    retrieval_eval.py       retrieval experiments, bootstrap CIs, CV selection
    cached_eval.py          cache retrieval once, then answer with any model
    run_eval.py             metrics + Markdown tables (incl. rule-based citation checks)
    judge.py                LLM judge (correctness x completeness)
  api/                      FastAPI app, Phoenix tracing, static search page
  ui/streamlit_app.py       Streamlit front end (an HTTP client of the API)
scripts/                    calibration, bake-off, evals, grading, latency, smoke tests
data/runs/enterprise_rag_10k/   reports and per-question outputs behind every number above
docs/experiments.md         pre-registered experiment plan and amendment
```

## Implementation notes

**Chunks are exact slices of the original text.** The first version rebuilt chunk text by
decoding token ids. `bge-small` is uncased, so `Sean Gallagher` came back as `sean gallagher`
and `dp-132-usw` as `dp - 132 - usw`. Enterprise answers hinge on exact identifiers, so
chunking now cuts the original string using the tokenizer's character offsets. Each chunk is
about 500 tokens with 15% overlap, prefixed `[source_type | title]`.

**Filters go inside the prefetch branches.** With a fusion query, Qdrant does not apply an
outer filter to the prefetched candidates.

**The baseline also gets credit for refusing.** Dense-only has no gate, but it uses the same
prompt, which lets the model say it doesn't know. The eval detects those refusals, so the
comparison is not rigged in favour of the gated pipeline.

**Qdrant local mode has a file lock.** Only one process can open the store at a time, and
every collection in the folder is loaded into RAM. The eval closes the client after caching
retrieval, which frees that memory for the LLM.

**Keep the local Qdrant store out of iCloud.** Early indexing runs stalled for 10+ minutes at
a time while the store was inside `~/Documents` with iCloud Desktop & Documents sync on. They
ran normally after moving the store to `~/.cache`. iCloud is the likely cause but was not
proven, so the default path is outside synced folders just in case.
