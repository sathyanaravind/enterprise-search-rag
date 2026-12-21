#!/usr/bin/env bash
# Run the Arize Phoenix server WITHOUT Docker, in its own virtualenv.
#
# Why a separate venv: the Phoenix server cannot be installed alongside this app.
# Older releases pin a strawberry-graphql that breaks against the pydantic 2.x
# FastAPI requires; newer releases ship an arize-phoenix-evals that no longer
# provides the `phoenix.evals.models` module the server itself imports. Isolating
# it sidesteps both, and the app only ever talks to it over OTLP/HTTP anyway.
#
# Prefer `docker compose up -d` when Docker is available.
set -euo pipefail

VENV="${PHOENIX_VENV:-$HOME/.cache/enterprise-search-rag/phoenix-venv}"
export PHOENIX_WORKING_DIR="${PHOENIX_WORKING_DIR:-$HOME/.cache/enterprise-search-rag/phoenix}"
mkdir -p "$PHOENIX_WORKING_DIR"

if [ ! -x "$VENV/bin/phoenix" ]; then
  echo "Creating Phoenix venv at $VENV ..."
  uv venv --python 3.11 "$VENV"
  VIRTUAL_ENV="$VENV" uv pip install --python "$VENV/bin/python" "arize-phoenix==8.26.1" pytz  # pytz is an undeclared dependency of the server
fi

echo "Phoenix UI -> http://localhost:6006   (traces: \$PHOENIX_COLLECTOR_ENDPOINT/v1/traces)"
exec "$VENV/bin/python" -m phoenix.server.main serve
