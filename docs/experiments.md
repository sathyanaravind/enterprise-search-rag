# Experiment plan — minimised from prior evidence

Goal: pick the best **retrieval** configuration first, then run generation
experiments on that configuration only.

## Prior evidence used to cut experiments

The strongest prior is a public full-corpus study on this exact benchmark
([abhilashHQ/OrgBrain, docs/benchmark.md](https://github.com/abhilashHQ/OrgBrain/blob/main/docs/benchmark.md)):
all 511,962 documents, 1.54M chunks, a 150-question dev split and a 350-question
held-out test split with bootstrap CIs. Its dev Recall@10 results:

| Config | Recall@10 |
|---|---|
| Dense only (Qwen3-Embedding-0.6B) | 48.4 |
| BM25 only | 63.6 |
| Hybrid, RRF k=60 | 67.6 |
| + Qwen3-Reranker-0.6B | 74.5 |

Two smaller studies ([ritwikareddykancharla](https://github.com/ritwikareddykancharla/enterprise-search-rag-bench),
260 docs / 60 q; [asteran32](https://github.com/asteran32/hybrid_rag), 27 q) agree that
BM25 beats dense on this corpus, and disagree on whether a *small CPU* reranker helps.

## Decisions

| Experiment | Decision | Why |
|---|---|---|
| Dense vs BM25 vs hybrid | **RUN** | Core ablation; cheap (no LLM). |
| RRF k | **RUN k=2 vs k=60** (offline, free) | Qdrant's built-in RRF hard-codes **k=2** (`qdrant_client/hybrid/fusion.py`). The prior swept k in {10,20,60,100}; 60 was best. Our production hybrid is not running the recommended config. |
| Reranking on/off | **RUN** | Prior: +7 Recall@10, the largest single retrieval gain. |
| Reranker model | **RUN MiniLM-L6 vs Qwen3-Reranker-0.6B** | MiniLM is what we have; Qwen3-Reranker-0.6B is the model behind the +7 on this dataset. One strong candidate only. |
| Embedding model | **CONDITIONAL** | Prior: even Qwen3-0.6B dense is the weakest leg (48.4). A better embedder can only help by putting more evidence into the rerank pool, so test it only if *pool recall* — not reranking — is the bottleneck. |
| Rerank depth | SKIP | Prior: depth 20 vs 50 vs 100 within noise. Keep 30 chunks. |
| Weighted fusion | SKIP | Mixed evidence; RRF k=60 is the default the prior validated. |
| Chunking | SKIP | Prior: gains of at most ~2.5 pts on 60 q, within noise. |
| Context size (5 vs 20 docs) | SKIP (generation) | Prior: no gain. |
| Source router / filters | SKIP | Prior: +3.1 on dev **did not replicate** on test (+0.6). |
| Whole-doc embeddings | SKIP | Prior: 67.1 vs 67.6. |
| Agentic retrieval | SKIP | Prior: worse (70.8 vs 79.7). |
| int8 quantisation | SKIP as experiment | Prior: no recall loss (67.6 vs 67.6); just use it at full scale. |
| Reranker-score answerability gate | **Re-examine in generation phase** | Prior: reranker top score has **AUROC 0.56** as a correctness signal — near chance. Our gate is built on exactly that signal. |

## Protocol

- **Corpus:** 25K-document tier = all 722 evidence docs for the 500 questions +
  24,278 uniform random distractors. Tiers are nested prefixes of one shuffled
  distractor list (10K ⊂ 25K ⊂ 50K), built by `src/ingestion/build_tiers.py`,
  manifest in `data/tiers/manifest.json`. Evidence density is 2.9%, ~20× the real
  corpus, so absolute numbers are optimistic; comparisons between configs are the point.
- **Split:** `data/splits/split_manifest.json`. *Dev* = the 100 questions already used
  for sampling, threshold calibration and the first eval. *Test* = the other 400,
  untouched. **Configs are selected on dev; test is reported once, after selection.**
- **Metrics:** document-level Recall@6 (what the LLM sees), Recall@10, nDCG@10, and
  rerank-pool recall (the ceiling no reranker can exceed). Questions with no
  expected documents (`info_not_found`, `high_level`) are excluded from retrieval metrics.
- **Uncertainty:** paired bootstrap 95% CI on each config's difference from the baseline.

## Amendment (2026-12-19), recorded before any Qwen3-Reranker results were seen

**What happened.** The first report printed test-split numbers for every config,
so the test split is no longer unseen for retrieval. Dev and test also disagreed:
on dev (86 q) plain `hybrid_k2` won and MiniLM reranking *hurt* (−8.4 R@10, CI
excludes 0); on test (384 q) MiniLM *helped* (+3.6, CI excludes 0). Dev's CIs are
~±6 points wide, too small to separate these configs.

**New selection protocol (retrieval only).** Retrieval has no fitted parameters,
only a choice among six to eight configs, so selection is done by **repeated,
type-stratified 2-fold cross-validation over all 470 questions that have gold
documents**: choose on one half, score on the other, swap; 50 random repetitions.
This is a fixed, mechanical procedure, so having looked at the data cannot bias it.

- **Primary metric: Recall@6** — the generator reads the top 6 documents
  (`RERANK_TOP_K=6`), so documents ranked 7–10 never reach it. R@10 and nDCG@10
  are reported for comparison with prior work.
- **Decision rule:** take the config with the highest out-of-fold R@6. If a
  *cheaper* config's paired 95% CI against it includes zero (on all 470), prefer the
  cheaper one. Cost order: `bm25` < `dense` < `hybrid_*` < `+minilm` < `+qwen3`.
- The held-out budget is kept for **generation**, where it matters most: the gate
  threshold and the 8 unseen `info_not_found` questions.
