# API image: FastAPI + LangGraph pipeline + embedder/reranker (CPU).
# The LLM is NOT in this image: it runs in Ollama on the host (GPU access on a Mac
# is not available inside Docker), reached via host.docker.internal.
#
#   docker compose up -d --build        # see docker-compose.yml, service "api"
#
# NOTE: written for the project but not yet built on the dev machine (no Docker
# installed there). The tested way to run is scripts/serve.sh.
FROM python:3.11-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    HF_HOME=/models/hf FASTEMBED_CACHE_PATH=/models/fastembed

# CPU-only torch first: the default wheel bundles CUDA and is several GB larger.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# Serving deps only - notebooks and the HF `datasets` loader are dev/ingestion tools.
COPY requirements.txt .
RUN grep -vE "^(jupyterlab|ipykernel|ipywidgets|datasets)" requirements.txt > req-serve.txt \
 && pip install --no-cache-dir -r req-serve.txt

COPY src/ src/

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
