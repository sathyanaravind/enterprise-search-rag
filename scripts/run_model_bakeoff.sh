#!/usr/bin/env bash
# Which local LLM should answer? Same 12 questions, same cached chunks, same judge;
# only the answer model changes.
#   scripts/run_model_bakeoff.sh
#
# Fairness rules, and why:
#  - Retrieval is cached once (src/eval/cached_eval.py retrieve), so every model sees
#    identical chunks and the embedder/reranker/index are NOT in memory during answering.
#  - One model in memory at a time; the judge runs in a separate final pass. On 16 GB,
#    loading two models made Ollama swap them on every question (20-50 s each).
#  - A cooldown between models: this is a fanless MacBook Air, so a model that runs
#    after another can be throttled and look slower than it is.
#  - The judge (llama3, Meta) is a different family from every candidate, so no
#    model grades its own answers.
#  - Each model is warmed up before timing starts (inside cached_eval).
set -euo pipefail

main() {
  cd "$(dirname "$0")/.."
  export QDRANT_COLLECTION=enterprise_rag_10k
  PY=.venv/bin/python
  R="data/runs/$QDRANT_COLLECTION"
  MODELS=(gemma3:4b phi4-mini qwen2.5:7b)
  COOLDOWN_S=${COOLDOWN_S:-240}
  JUDGE=${JUDGE:-llama3}
  FILES=()

  for i in "${!MODELS[@]}"; do
    M=${MODELS[$i]}
    for X in "${MODELS[@]}" "$JUDGE"; do ollama stop "$X" >/dev/null 2>&1 || true; done
    if [ "$i" -gt 0 ]; then
      echo "=== [$(date +%H:%M:%S)] cooldown ${COOLDOWN_S}s ==="
      sleep "$COOLDOWN_S"
    fi
    echo "=== [$(date +%H:%M:%S)] answers: $M ==="
    OUT="$R/bakeoff_${M//:/_}.jsonl"
    OLLAMA_MODEL=$M $PY -m src.eval.cached_eval answer \
      --questions data/splits/bakeoff12.jsonl --modes full_system --out "$OUT"
    FILES+=("$OUT")
  done

  for X in "${MODELS[@]}"; do ollama stop "$X" >/dev/null 2>&1 || true; done
  echo "=== [$(date +%H:%M:%S)] judging all answers with $JUDGE ==="
  JUDGE_MODEL=$JUDGE $PY scripts/judge_details.py "${FILES[@]}" --out "$R/bakeoff_comparison.md"
  echo "=== [$(date +%H:%M:%S)] done ==="
}

main "$@"
