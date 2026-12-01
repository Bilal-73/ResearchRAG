#!/usr/bin/env bash
# Step 3 — build the API image IN AZURE and run it as a container app.
#
#   az acr build   uploads backend/ to the registry, which runs the Dockerfile there
#                  (no Docker needed on your machine).
#   containerapp   runs the image with secrets injected as environment variables.
#
# Re-run this after any backend code or .env change: it builds a new image tag
# and Container Apps rolls out a new revision.
source "$(dirname "$0")/common.sh"
require_az
[[ -n "${ACR_NAME:-}" && -n "${QDRANT_URL:-}" ]] || die "Run ./1_infra.sh first"
require_env_key GROQ_API_KEY
require_env_key OPENROUTER_API_KEY

TAG="$(date +%Y%m%d-%H%M%S)"
IMAGE="$ACR_NAME.azurecr.io/research-rag-api:$TAG"

step "Building $IMAGE in Azure (first build ~5-10 min: torch + models)"
az acr build -r "$ACR_NAME" -t "research-rag-api:$TAG" "$REPO_ROOT/backend" --only-show-errors
ok "image pushed"

# A key the API demands on every request (header X-API-Key). The frontend gets the same one.
if [[ -z "${APP_API_KEY:-}" ]]; then
  save_state APP_API_KEY "$(openssl rand -hex 20)"
fi

SECRETS=(
  "groq-key=$(env_get GROQ_API_KEY)"
  "openrouter-key=$(env_get OPENROUTER_API_KEY)"
  "qdrant-key=$QDRANT_API_KEY"
  "api-keys=$APP_API_KEY"
)
ENV_VARS=(
  "GROQ_API_KEY=secretref:groq-key"
  "OPENROUTER_API_KEY=secretref:openrouter-key"
  "QDRANT_API_KEY=secretref:qdrant-key"
  "API_KEYS=secretref:api-keys"
  "QDRANT_URL=$QDRANT_URL"
  "REDIS_CACHE_ENABLED=false"          # no Redis in Azure; the code skips caching cleanly
  "TRUST_FORWARDED_FOR=true"           # Container Apps' ingress proxy sets X-Forwarded-For
  "CORS_ORIGINS=${FRONTEND_URL:-*}"    # narrowed to the frontend's URL by step 4
  "LOG_LEVEL=INFO"
)
# Non-secret model settings: copy them from backend/.env so Azure matches what you ingested with.
for key in LLM_PROVIDER EMBEDDING_PROVIDER LOCAL_EMBEDDING_MODEL GROQ_CHAT_MODEL GROQ_FAST_MODEL \
           GROQ_REASONING_EFFORT LLM_REASONING_TOKEN_HEADROOM OPENROUTER_EMBEDDING_MODEL \
           OPENROUTER_CHAT_MODEL OPENROUTER_FALLBACK_MODEL LLM_FALLBACK_ENABLED QDRANT_COLLECTION_NAME \
           LLM_MAX_CONCURRENCY GLOBAL_RATE_LIMIT_PER_MINUTE RATE_LIMIT_PER_MINUTE RATE_LIMIT_PER_HOUR \
           ENABLE_HYDE ENABLE_PLANNER ENABLE_CONTEXT_GRADING ENABLE_GROUNDEDNESS_CHECK ENABLE_INFERENCE_SCORING; do
  value="$(env_get "$key")"
  [[ -n "$value" ]] && ENV_VARS+=("$key=$value")
done

ACR_USER="$(az acr credential show -n "$ACR_NAME" --query username -o tsv)"
ACR_PASS="$(az acr credential show -n "$ACR_NAME" --query 'passwords[0].value' -o tsv)"

if ! az containerapp show -n "$BACKEND_APP" -g "$RESOURCE_GROUP" -o none 2>/dev/null; then
  step "Creating container app $BACKEND_APP ($BACKEND_CPU vCPU / $BACKEND_MEMORY, always 1 replica)"
  # 1 replica: conversation memory is in-process (CHECKPOINT_BACKEND=memory).
  az containerapp create -n "$BACKEND_APP" -g "$RESOURCE_GROUP" --environment "$ENVIRONMENT" \
    --image "$IMAGE" \
    --registry-server "$ACR_NAME.azurecr.io" --registry-username "$ACR_USER" --registry-password "$ACR_PASS" \
    --ingress external --target-port 8000 \
    --cpu "$BACKEND_CPU" --memory "$BACKEND_MEMORY" \
    --min-replicas 1 --max-replicas 1 \
    --secrets "${SECRETS[@]}" \
    --env-vars "${ENV_VARS[@]}" \
    -o none
else
  step "Updating container app $BACKEND_APP to the new image"
  az containerapp secret set -n "$BACKEND_APP" -g "$RESOURCE_GROUP" --secrets "${SECRETS[@]}" -o none
  az containerapp update -n "$BACKEND_APP" -g "$RESOURCE_GROUP" \
    --image "$IMAGE" --set-env-vars "${ENV_VARS[@]}" -o none
fi

save_state API_URL "https://$(fqdn_of "$BACKEND_APP")"
ok "API at $API_URL"

step "Waiting for the API to load (cross-encoder + agent; ~1 min)"
for _ in $(seq 1 40); do
  if curl -fsS "$API_URL/health" -o /tmp/research-rag-health.json 2>/dev/null; then break; fi
  sleep 6
done
if [[ -s /tmp/research-rag-health.json ]]; then
  python3 -m json.tool /tmp/research-rag-health.json | head -40
  ok "healthy"
else
  warn "Not healthy yet. Look at the logs:"
  echo "    az containerapp logs show -n $BACKEND_APP -g $RESOURCE_GROUP --tail 100"
fi

cat <<MSG

Step 3 done.
  API docs: $API_URL/docs        (click Authorize, paste the key below)
  API key : $APP_API_KEY
Next: ./4_frontend.sh
MSG
