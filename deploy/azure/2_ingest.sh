#!/usr/bin/env bash
# Step 2 — index papers into the Azure Qdrant, running on THIS machine.
#
# Why locally: ingestion is a one-off batch job that needs the downloaded corpus.
# It talks to Qdrant over HTTPS (with the API key from step 1) and to OpenRouter
# for embeddings — exactly what the deployed API will use for queries, so the
# vectors match.
#
# Usage: ./2_ingest.sh            # INGEST_PAPERS from config.sh
#        ./2_ingest.sh 10         # a different number of papers
source "$(dirname "$0")/common.sh"
[[ -n "${QDRANT_URL:-}" ]] || die "No Qdrant yet — run ./1_infra.sh first"
require_env_key OPENROUTER_API_KEY

N="${1:-$INGEST_PAPERS}"
cd "$REPO_ROOT/backend"

step "Python environment (backend/.venv)"
if [[ ! -x .venv/bin/python ]]; then
  python3 -m venv .venv || die "python3-venv missing. Install: sudo apt install -y python3-venv"
fi
# CPU-only torch keeps the download small (the default wheel bundles CUDA).
.venv/bin/pip install -q torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -q -r requirements-ingest.txt
ok "dependencies installed"

step "Downloading $N papers of the Open RAG Benchmark corpus (skips files already present)"
.venv/bin/python scripts/download_corpus.py --limit "$N"

EMBED_PROVIDER="$(env_get EMBEDDING_PROVIDER)"
if [[ "${EMBED_PROVIDER:-openrouter}" == "openrouter" && "$N" -gt 40 ]]; then
  warn "$N papers ≈ $N OpenRouter requests; the free cap is 50/day for embeddings AND chat fallback together"
fi

step "Indexing into $QDRANT_URL"
# Environment variables override backend/.env, so only the Qdrant target changes.
QDRANT_URL="$QDRANT_URL" QDRANT_API_KEY="$QDRANT_API_KEY" REDIS_CACHE_ENABLED=false \
  .venv/bin/python scripts/run_ingestion.py --force --limit "$N"

COLLECTION="$(env_get QDRANT_COLLECTION_NAME)"; COLLECTION="${COLLECTION:-arxiv_papers}"
COUNT="$(curl -fsS -H "api-key: $QDRANT_API_KEY" "$QDRANT_URL/collections/$COLLECTION" \
  | python3 -c 'import json,sys; print(json.load(sys.stdin)["result"]["points_count"])' || echo '?')"
ok "collection now holds $COUNT chunks"

cat <<MSG

Step 2 done. backend/data/arxiv_manifest.json was updated with the indexed papers;
step 3 bakes it into the API image so citations show paper titles.
Next: ./3_backend.sh
MSG
