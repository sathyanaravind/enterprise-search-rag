#!/usr/bin/env bash
# Re-run the 60-question generation eval after switching the live pipeline to
# BM25 + bge-reranker-base (settings come from .env).
#
# Only the full_system answers are regenerated. The dense_only baseline does not
# depend on the reranker or RETRIEVAL_MODE, so its 60 already-graded answers are
# reused - after checking that its retrieved documents are unchanged.
set -euo pipefail

main() {
  cd "$(dirname "$0")/.."
  PY=.venv/bin/python
  R=data/runs/enterprise_rag_10k
  OLD="$R/final_gemma3_4b.jsonl"            # hybrid + MiniLM run (kept as is)
  OUT="$R/final_gemma3_4b_bm25_bge.jsonl"
  step() { echo; echo "=== [$(date +%H:%M:%S)] $* ==="; }

  step "1/5 keep the previous run's cache and report"
  [ -f "$R/context_cache_hybrid_minilm.jsonl" ] || cp "$R/context_cache.jsonl" "$R/context_cache_hybrid_minilm.jsonl"
  [ -f "$R/generation_eval_hybrid_minilm.md" ] || cp "$R/generation_eval.md" "$R/generation_eval_hybrid_minilm.md"

  step "2/5 retrieve once with the new pipeline"
  $PY -m src.eval.cached_eval retrieve

  step "3/5 check the dense_only baseline is unchanged, then reuse its graded answers"
  $PY - "$R" "$OLD" "$OUT" <<'EOF'
import json, sys
r, old, out = sys.argv[1:]
def dense(path):
    return {x["question_id"]: [h["doc_id"] for h in x["hits"]]
            for x in map(json.loads, open(path)) if x["mode"] == "dense_only"}
a, b = dense(f"{r}/context_cache_hybrid_minilm.jsonl"), dense(f"{r}/context_cache.jsonl")
if a != b:
    sys.exit(f"dense_only retrieval changed on {sum(a[q] != b.get(q) for q in a)} questions - not reusing")
rows = [x for x in map(json.loads, open(old)) if x["mode"] == "dense_only"]
assert len(rows) == 60 and all("overall" in x for x in rows), "expected 60 graded dense_only rows"
with open(out, "w") as fh:
    for x in rows:
        fh.write(json.dumps(x, ensure_ascii=False) + "\n")
print(f"dense_only identical on {len(a)} questions; reused {len(rows)} graded answers")
EOF

  step "4/5 answer full_system with gemma3:4b"
  $PY -m src.eval.cached_eval answer --modes full_system --out "$OUT"
  ollama stop gemma3:4b >/dev/null 2>&1 || true

  step "5/5 grade with llama3"
  $PY scripts/judge_details.py "$OUT" --by-mode --out "$R/generation_eval.md"
  ollama stop llama3 >/dev/null 2>&1 || true
  step "done"
}

main "$@"
