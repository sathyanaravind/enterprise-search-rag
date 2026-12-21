## RAG evaluation (10 questions) - corrected metrics

> **Provenance.** These are the *same ten questions and the same stored model answers*
> as [`eval_results.md`](eval_results.md), re-scored after two evaluation bugs were
> fixed. Retrieval and generation were not re-run, so the retrieval and latency rows
> are identical by construction; only the judge and refusal rows could move.
> Superseded by the next full run.

| Metric | `dense_only` | `hybrid_rerank` |
|---|---|---|
| **Document Recall@6** | 77.8% | 88.9% |
| **Invalid Extra Docs** (mean/question, lower is better) | 5.00 | 4.90 |
| **Refusal Accuracy** (`info_not_found`, n=1) | 100.0% | 0.0% |
| False Refusal Rate (answerable, lower is better) | 11.1% | 22.2% |
| Answer Correctness (judge) | 0.650 | 0.560 |
| Answer Completeness (judge) | 0.657 | 0.630 |
| **Overall** (correctness x completeness) | 0.558 | 0.491 |
| P50 latency / question | 40.08s | 15.93s |

_Questions: 10 (of which 1 `info_not_found`, 9 with expected documents). Embeddings `BAAI/bge-small-en-v1.5`, reranker `cross-encoder/ms-marco-MiniLM-L6-v2`, LLM + judge `qwen2.5:7b`._

### What the two fixes changed

| Metric | before | after | why |
|---|---|---|---|
| `hybrid_rerank` refusal accuracy | 100.0% | **0.0%** | The one `info_not_found` question (`qst_0484`) scored -1.59, above the -2.5 gate, so the model answered it with inferred GL codes. It was only counted as a refusal because `"not specified in"` appeared in a hedge 700 characters into a 1,110-character answer. |
| `hybrid_rerank` overall | 0.599 | **0.491** | `qst_0249` is answerable; the gate wrongly refused it, and the judge awarded that refusal 1.0/1.0 because the shared prompt's "refusing an unanswerable question is correct" rule was applied to an answerable one. It now scores 0.0/0.0. |
| `dense_only` overall | 0.559 | 0.558 | Essentially unchanged - neither bug favoured the baseline. |

### The conclusion this reverses

The published table showed `hybrid_rerank` winning on answer quality (0.599 vs 0.559)
with perfect refusal behaviour. Corrected, it **loses** on answer quality
(0.491 vs 0.558) and refuses nothing it should. What survives is the retrieval and
latency win, which neither bug touched:

- Document Recall@6: 77.8% -> 88.9%
- P50 latency: 40.08s -> 15.93s

The `dense_only` total moving by only 0.001 while `hybrid_rerank` moved by 0.108 is
the useful signal: the per-question judge wobble of +/-0.1 seen on `qst_0383`,
`qst_0307` and `qst_0351` is noise that averages out, whereas the `qst_0249`
correction is systematic.

**n = 10, so treat every number here as directional.** Recall differs by exactly one
question, and refusal accuracy rests on a single `info_not_found` question.

_Regenerate the metrics from stored answers with the corrected judge, or run fresh:_

```bash
python -m src.eval.run_eval --mode both --limit 10 \
  --out data/eval_results.md --details data/eval_details.jsonl
python scripts/test_refusal_detection.py
```
