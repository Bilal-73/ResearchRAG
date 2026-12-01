#!/usr/bin/env bash
# Step 1 — the shared Azure pieces:
#   resource group  ->  container registry  ->  Container Apps environment  ->  Qdrant
#
# Everything lives in ONE resource group, so ./teardown.sh can delete it all at once.
source "$(dirname "$0")/common.sh"
require_az

SUB_NAME="$(az account show --query name -o tsv)"
step "Using subscription: $SUB_NAME  (change with: az account set -s <id>)"

step "Registering resource providers (one-time per subscription, can take a minute)"
for ns in Microsoft.App Microsoft.OperationalInsights Microsoft.ContainerRegistry; do
  az provider register --namespace "$ns" --wait --only-show-errors
done
ok "providers registered"

step "Resource group $RESOURCE_GROUP in $LOCATION"
az group create -n "$RESOURCE_GROUP" -l "$LOCATION" -o none
ok "resource group ready"

# Registry names are global across Azure and alphanumeric only, so add a random suffix once.
if [[ -z "${ACR_NAME:-}" ]]; then
  save_state ACR_NAME "researchrag$(tr -dc 'a-z0-9' </dev/urandom | head -c 6)"
fi
step "Container registry $ACR_NAME (Basic tier) — stores the images that az acr build makes"
if ! az acr show -n "$ACR_NAME" -g "$RESOURCE_GROUP" -o none 2>/dev/null; then
  # admin user = simple username/password pull for Container Apps. (In production you'd use a managed identity.)
  az acr create -n "$ACR_NAME" -g "$RESOURCE_GROUP" -l "$LOCATION" --sku Basic --admin-enabled true -o none
fi
ok "$ACR_NAME.azurecr.io"

step "Container Apps environment $ENVIRONMENT (creates a Log Analytics workspace for logs)"
if ! az containerapp env show -n "$ENVIRONMENT" -g "$RESOURCE_GROUP" -o none 2>/dev/null; then
  az containerapp env create -n "$ENVIRONMENT" -g "$RESOURCE_GROUP" -l "$LOCATION" -o none
fi
ok "environment ready"

if [[ -z "${QDRANT_API_KEY:-}" ]]; then
  save_state QDRANT_API_KEY "$(openssl rand -hex 24)"
fi
step "Qdrant vector database as a container app ($QDRANT_CPU vCPU / $QDRANT_MEMORY)"
warn "Storage is inside the container: if it restarts, the index is empty again -> re-run ./2_ingest.sh"
if ! az containerapp show -n "$QDRANT_APP" -g "$RESOURCE_GROUP" -o none 2>/dev/null; then
  az containerapp create -n "$QDRANT_APP" -g "$RESOURCE_GROUP" --environment "$ENVIRONMENT" \
    --image docker.io/qdrant/qdrant:latest \
    --ingress external --target-port 6333 --transport http \
    --cpu "$QDRANT_CPU" --memory "$QDRANT_MEMORY" \
    --min-replicas 1 --max-replicas 1 \
    --secrets "qdrant-key=$QDRANT_API_KEY" \
    --env-vars "QDRANT__SERVICE__API_KEY=secretref:qdrant-key" \
    -o none
fi
save_state QDRANT_URL "https://$(fqdn_of "$QDRANT_APP"):443"
ok "Qdrant at $QDRANT_URL"

step "Checking Qdrant answers (with its API key)"
for _ in $(seq 1 30); do
  if curl -fsS -H "api-key: $QDRANT_API_KEY" "$QDRANT_URL/collections" >/dev/null 2>&1; then
    ok "Qdrant is up"; break
  fi
  sleep 5
done

cat <<MSG

Step 1 done. Qdrant URL and key are saved in deploy/azure/.state
Next: ./2_ingest.sh   (indexes papers from THIS machine into Azure Qdrant)
MSG
