#!/usr/bin/env bash
# Step 4 — build the React UI in Azure with the API's URL compiled in, serve it
# from nginx as a small container app, then let only that origin call the API (CORS).
source "$(dirname "$0")/common.sh"
require_az
[[ -n "${API_URL:-}" && -n "${APP_API_KEY:-}" ]] || die "Run ./3_backend.sh first"

TAG="$(date +%Y%m%d-%H%M%S)"
IMAGE="$ACR_NAME.azurecr.io/research-rag-web:$TAG"

step "Building $IMAGE in Azure (Vite bakes VITE_API_BASE_URL=$API_URL into the bundle)"
az acr build -r "$ACR_NAME" -t "research-rag-web:$TAG" "$REPO_ROOT/frontend" \
  --build-arg "VITE_API_BASE_URL=$API_URL" --build-arg "VITE_API_KEY=$APP_API_KEY" --only-show-errors
ok "image pushed"

ACR_USER="$(az acr credential show -n "$ACR_NAME" --query username -o tsv)"
ACR_PASS="$(az acr credential show -n "$ACR_NAME" --query 'passwords[0].value' -o tsv)"

if ! az containerapp show -n "$FRONTEND_APP" -g "$RESOURCE_GROUP" -o none 2>/dev/null; then
  step "Creating container app $FRONTEND_APP ($FRONTEND_CPU vCPU / $FRONTEND_MEMORY)"
  az containerapp create -n "$FRONTEND_APP" -g "$RESOURCE_GROUP" --environment "$ENVIRONMENT" \
    --image "$IMAGE" \
    --registry-server "$ACR_NAME.azurecr.io" --registry-username "$ACR_USER" --registry-password "$ACR_PASS" \
    --ingress external --target-port 80 \
    --cpu "$FRONTEND_CPU" --memory "$FRONTEND_MEMORY" \
    --min-replicas 1 --max-replicas 1 \
    -o none
else
  step "Updating container app $FRONTEND_APP to the new image"
  az containerapp update -n "$FRONTEND_APP" -g "$RESOURCE_GROUP" --image "$IMAGE" -o none
fi
save_state FRONTEND_URL "https://$(fqdn_of "$FRONTEND_APP")"
ok "UI at $FRONTEND_URL"

step "Restricting the API's CORS to $FRONTEND_URL"
az containerapp update -n "$BACKEND_APP" -g "$RESOURCE_GROUP" \
  --set-env-vars "CORS_ORIGINS=$FRONTEND_URL" -o none
ok "CORS updated (the API restarts with a new revision; give it ~1 min)"

cat <<MSG

All deployed.
  Open the app: $FRONTEND_URL
  API docs    : $API_URL/docs
  Status      : ./status.sh
When you're finished: ./teardown.sh   (stops all billing)
MSG
