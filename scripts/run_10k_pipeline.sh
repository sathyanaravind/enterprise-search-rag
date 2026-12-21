#!/usr/bin/env bash
# Reproduce every 10K-tier result in the README, end to end.
#   scripts/run_10k_pipeline.sh            # ~4-5 h on an Apple-silicon laptop, unattended
#   SKIP_INDEX=1 scripts/run_10k_pipeline.sh   # reuse an existing enterprise_rag_10k index
#
# Order matters: Qdrant's embedded mode allows ONE process at a time, so every
# step that opens the database runs in sequence. The bge-base embedding run only
# needs the database for a few seconds, so it releases the lock and runs
# alongside the generation eval.
set -euo pipefail

# Everything lives in main(), called on the last line. Bash reads a script from
# disk as it runs, so editing this file mid-run used to shift byte offsets and
# make bash resume at the wrong line (it once re-ran step 1 with --recreate and
# dropped a finished index). A function is parsed in full before it runs.
main() {
  cd "$(dirname "$0")/.."
  export QDRANT_COLLECTION=enterprise_rag_10k
  # A storage folder holding ONLY this tier. Qdrant's embedded mode loads every
  # collection in its folder into RAM on open. Sharing a folder with the 25K and 2K
  # collections, the indexer reached an 8.9 GB footprint on a 16 GB laptop (most of
  # it PyTorch's MPS cache from embedding, ~3 GB the extra collections) and the run
  # went into swap: batches slowed from ~6 s to ~200 s. A dedicated folder drops the
  # extra ~3 GB, which was enough to stop the swapping.
  export QDRANT_LOCAL_PATH="${QDRANT_LOCAL_PATH:-$HOME/.cache/enterprise-search-rag/qdrant_10k}"
  mkdir -p "$QDRANT_LOCAL_PATH"
  # Keep Spotlight from indexing a database that is rewritten constantly.
  touch "$QDRANT_LOCAL_PATH/.metadata_never_index"
  PY=.venv/bin/python
  RUN="data/runs/$QDRANT_COLLECTION"
  mkdir -p "$RUN"
  step() { echo; echo "=== [$(date +%H:%M:%S)] $* ==="; }

  if [ "${SKIP_INDEX:-0}" != 1 ]; then
    step "1/8 index the 10K tier"
    $PY -m src.ingestion.index_qdrant --docs data/tiers/tier_10k.jsonl --recreate --batch-size 256
  fi

  step "2/8 retrieval candidates (BM25 + dense legs, 500 questions)"
  $PY -m src.eval.retrieval_eval candidates

  step "3/8 MiniLM rerank scores"
  $PY -m src.eval.retrieval_eval rerank --reranker minilm

  step "4/8 retrieval report"
  $PY -m src.eval.retrieval_eval report --out "$RUN/report.md"

  step "5/8 calibrate the refusal threshold on dev (this corpus)"
  $PY scripts/calibrate_threshold.py --limit 100 --out "$RUN/threshold_calibration.json"
  THRESH=$($PY -c "import json;print(json.load(open('$RUN/threshold_calibration.json'))['best']['threshold'])")
  echo "calibrated RERANK_SCORE_THRESHOLD=$THRESH"

  step "6/8 embedding comparison: bge-base over the FULL corpus (background)"
  $PY -c "from src.eval.embedding_compare import load_chunks, collection_size; print(len(load_chunks()), 'chunks /', collection_size(), 'points')"
  $PY -u -m src.eval.embedding_compare embed --model bge-base > "$RUN/embed_bge-base.log" 2>&1 &
  EMB=$!
  until grep -q "lock released\|exists; skipping\|Error\|refusing" "$RUN/embed_bge-base.log" 2>/dev/null; do sleep 5; done
  tail -1 "$RUN/embed_bge-base.log"

  step "7/8 generation eval on held-out test questions (dense_only vs hybrid_rerank)"
  $PY scripts/make_gen_eval_set.py --n 60
  RERANK_SCORE_THRESHOLD=$THRESH $PY -m src.eval.run_eval --mode both --limit 0 \
    --questions data/splits/gen_eval_test.jsonl \
    --out "$RUN/generation_eval.md" --details "$RUN/generation_details.jsonl"

  step "waiting for bge-base embedding, then comparison report"
  wait $EMB
  $PY -m src.eval.embedding_compare report --out "$RUN/embedding_comparison.md"

  step "8/8 latency, one request at a time (no queueing behind the single local LLM)"
  RERANK_SCORE_THRESHOLD=$THRESH $PY -m uvicorn src.api.main:app --port 8000 > "$RUN/api.log" 2>&1 &
  API=$!
  until curl -s -o /dev/null localhost:8000/health; do sleep 3; done
  $PY scripts/latency_test.py --n 20 --concurrency 1 | tee "$RUN/latency.txt"
  kill $API

  step "done - results in $RUN/"
  ls -la "$RUN"
}

main "$@"
