## RAG evaluation (10 questions)

| Metric | `dense_only` | `hybrid_rerank` |
|---|---|---|
| **Document Recall@6** | 77.8% | 88.9% |
| **Invalid Extra Docs** (mean/question, lower is better) | 5.00 | 4.90 |
| **Refusal Accuracy** (`info_not_found`, n=1) | 100.0% | 100.0% |
| False Refusal Rate (answerable, lower is better) | 11.1% | 22.2% |
| Answer Correctness (judge) | 0.660 | 0.660 |
| Answer Completeness (judge) | 0.647 | 0.787 |
| **Overall** (correctness x completeness) | 0.559 | 0.599 |
| P50 latency / question | 40.08s | 15.93s |

_Questions: 10 (of which 1 `info_not_found`, 9 with expected documents). Embeddings `BAAI/bge-small-en-v1.5`, reranker `cross-encoder/ms-marco-MiniLM-L6-v2`, LLM + judge `qwen2.5:7b`._
