## Embedding model comparison - 25K tier: WITHDRAWN

An earlier version of this file reported `bge-base` beating `bge-small` by +2.4 R@10
(95% CI [+0.7, +4.2]) on the test split. **That result is invalid.** The comparison
embedded `chunks.jsonl`, which only caches chunks some question retrieved: 45,413 of
the 25K index's 89,547 points. `bge-base` was therefore searching half the corpus, and
that half had been preselected by `bge-small` and BM25.

The "bge-small replica reproduces production exactly" check from the same run was also
weaker than it looked: bge-small's own top-100 results were in that subset by
construction. It does confirm that the stored vectors and the query encoding match a
fresh embedding, but it does not independently confirm the dense-retrieval numbers.

The invalid artifacts are kept, renamed `*.PARTIAL_CORPUS_INVALID.*`, in
`data/runs/enterprise_rag_25k/`. The harness now reads every point from the collection
and refuses to run on a partial corpus. The comparison is being redone on the 10K tier.
