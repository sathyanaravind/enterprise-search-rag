#!/usr/bin/env bash
# Start the FastAPI backend (if it is not already running) and the Streamlit UI.
#   scripts/run_streamlit.sh          # then open http://localhost:8501
#
# Settings come from .env. Needs Ollama running with OLLAMA_MODEL pulled.
# Ctrl+C stops the UI, and the API too if this script started it.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
API_PORT="${API_PORT:-8000}"
export API_URL="http://localhost:$API_PORT"

if ! curl -s -o /dev/null http://localhost:11434/api/version; then
  echo "Ollama is not running. Start it with:  ollama serve" >&2
  exit 1
fi

if curl -s -o /dev/null "$API_URL/health"; then
  echo "API already running at $API_URL"
else
  echo "Starting API on $API_URL (loads models, ~20 s) ..."
  $PY -m uvicorn src.api.main:app --host 127.0.0.1 --port "$API_PORT" > /tmp/enterprise-rag-api.log 2>&1 &
  API_PID=$!
  trap 'kill $API_PID 2>/dev/null || true' EXIT
  until curl -s -o /dev/null "$API_URL/health"; do
    kill -0 $API_PID 2>/dev/null || { echo "API failed to start; see /tmp/enterprise-rag-api.log" >&2; exit 1; }
    sleep 2
  done
fi

echo "UI: http://localhost:${UI_PORT:-8501}"
$PY -m streamlit run src/ui/streamlit_app.py --server.port "${UI_PORT:-8501}" \
  --server.headless true --browser.gatherUsageStats false
