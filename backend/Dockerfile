# Research RAG backend — FastAPI + LangGraph agent + cross-encoder reranker.
#
# Built in the cloud by `az acr build` (see deploy/azure/), or locally:
#   docker build -t research-rag-api backend/
#   docker run --env-file backend/.env -p 8000:8000 research-rag-api
#
# Configuration comes ONLY from environment variables (Container Apps secrets
# in Azure). No .env file is copied into the image — see .dockerignore.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app:/app/src \
    HF_HOME=/opt/hf-cache

WORKDIR /app

# CPU-only PyTorch first: the default wheel bundles CUDA and is ~4x larger.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install -r requirements.txt

# Bake the models into the image so a new replica doesn't download them on start.
# The cross-encoder is always used (ENABLE_RERANKER); bge-small only with EMBEDDING_PROVIDER=local.
ARG RERANKER_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2
ARG LOCAL_EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
RUN python -c "from sentence_transformers import CrossEncoder, SentenceTransformer; \
CrossEncoder('${RERANKER_MODEL}'); SentenceTransformer('${LOCAL_EMBEDDING_MODEL}')"

COPY config ./config
COPY src ./src
COPY scripts ./scripts
# The manifest written by ingestion: paper titles/authors shown in citations and /corpus.
COPY data/arxiv_manifest.json ./data/arxiv_manifest.json

RUN useradd --create-home --uid 1000 app && mkdir -p /app/data/state && chown -R app /app /opt/hf-cache
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)" || exit 1

CMD ["uvicorn", "research_rag.api.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
