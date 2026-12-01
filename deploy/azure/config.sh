# ---------------------------------------------------------------------------
# Settings for the Azure scripts in this folder. Edit, then run the steps:
#   ./1_infra.sh  ->  ./2_ingest.sh  ->  ./3_backend.sh  ->  ./4_frontend.sh
# and ./teardown.sh when you're done (deletes EVERYTHING in the resource group).
#
# API keys are NOT set here: they are read from backend/.env (GROQ_API_KEY,
# OPENROUTER_API_KEY), so there is exactly one place to put secrets.
# ---------------------------------------------------------------------------

RESOURCE_GROUP="rg-research-rag"
LOCATION="eastus"                  # Groq/OpenRouter are US-hosted, so a US region keeps LLM latency low
ENVIRONMENT="cae-research-rag"     # Container Apps environment (shared network + logs for all apps)

QDRANT_APP="qdrant"
BACKEND_APP="research-rag-api"
FRONTEND_APP="research-rag-web"

# Sizes (Container Apps consumption plan; valid pairs are 0.25/0.5Gi steps up to 4 vCPU/8Gi)
BACKEND_CPU="2.0";  BACKEND_MEMORY="4Gi"    # torch + cross-encoder need the memory
QDRANT_CPU="0.5";   QDRANT_MEMORY="1Gi"    # plenty for a handful of papers
FRONTEND_CPU="0.25"; FRONTEND_MEMORY="0.5Gi"

# Papers to index. OpenRouter free embeddings allow 50 requests/day in total
# (~1 per paper while indexing, ~1 per question afterwards), so keep this modest.
# With EMBEDDING_PROVIDER=local in backend/.env there is no limit.
INGEST_PAPERS=2
