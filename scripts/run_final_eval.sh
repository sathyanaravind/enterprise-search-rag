#!/usr/bin/env bash
# Final 10K generation eval + latency, for the LLM chosen by scripts/run_model_bakeoff.sh.
#   MODEL=phi4-mini scripts/run_final_eval.sh
#
# Steps
#  1. answer all 60 held-out test questions in both modes (dense_only baseline vs
#     full_system) from the cached retrieval - the LLM has the laptop to itself
#  2. grade everything with llama3 (a different model family from the answerer)
#  3. start the real API and measure end-to-end latency, one request at a time
set -euo pipefail

main() {
  cd "$(dirname "$0")/.."
  : "${MODEL:?set MODEL, e.g. MODEL=phi4-mini}"
  export QDRANT_COLLECTION=enterprise_rag_10k
  export QDRANT_LOCAL_PATH="$HOME/.cache/enterprise-search-rag/qdrant_10k"
  PY=.venv/bin/python
  R="data/runs/$QDRANT_COLLECTION"
  OUT="$R/final_${MODEL//:/_}.jsonl"
  THRESH=$($PY -c "import json;print(json.load(open('$R/threshold_calibration.json'))['best']['threshold'])")
  step() { echo; echo "=== [$(date +%H:%M:%S)] $* ==="; }

  # The bakeoff already answered 12 of these 60 questions (hybrid mode) with the same
  # cache, model and prompt; cached_eval skips rows already in OUT, so reuse them.
  BAKE="$R/bakeoff_${MODEL//:/_}.jsonl"
  if [ ! -f "$OUT" ] && [ -f "$BAKE" ]; then cp "$BAKE" "$OUT"; fi

  step "1/3 answers: $MODEL, 60 questions x 2 modes"
  OLLAMA_MODEL=$MODEL $PY -m src.eval.cached_eval answer --out "$OUT"
  ollama stop "$MODEL" >/dev/null 2>&1 || true

  step "2/3 judge with llama3"
  JUDGE_MODEL=llama3 $PY scripts/judge_details.py "$OUT" --by-mode --out "$R/generation_eval.md"
  ollama stop llama3 >/dev/null 2>&1 || true

  if [ "${SKIP_LATENCY:-0}" = 1 ]; then
    step "done (latency skipped: SKIP_LATENCY=1)"
    return 0
  fi

  step "3/3 latency through the real API (threshold $THRESH)"
  RERANK_SCORE_THRESHOLD=$THRESH OLLAMA_MODEL=$MODEL \
    $PY -m uvicorn src.api.main:app --port 8000 > "$R/api.log" 2>&1 &
  API=$!
  trap 'kill $API 2>/dev/null || true' EXIT
  until curl -s -o /dev/null localhost:8000/health; do sleep 3; done
  curl -s localhost:8000/health > "$R/health.json"
  $PY scripts/latency_test.py --n 20 --concurrency 1 | tee "$R/latency.txt"

  step "done"
  ls -la "$R"
}

main "$@"
