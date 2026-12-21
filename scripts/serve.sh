#!/usr/bin/env bash
# Start the RAG API + web UI on this machine (no Docker needed).
#   scripts/serve.sh            # then open http://localhost:8000
#
# Needs: the 10K index (scripts/run_10k_pipeline.sh step 1) and Ollama running
# with the model named in .env (OLLAMA_MODEL). Settings come from .env; anything
# exported before running this script overrides them.
set -euo pipefail
cd "$(dirname "$0")/.."

if ! curl -s -o /dev/null http://localhost:11434/api/version; then
  echo "Ollama is not running. Start it with:  ollama serve" >&2
  exit 1
fi

echo "Starting on http://localhost:${PORT:-8000}  (first start loads models, ~30 s)"
exec .venv/bin/python -m uvicorn src.api.main:app --host 127.0.0.1 --port "${PORT:-8000}"
