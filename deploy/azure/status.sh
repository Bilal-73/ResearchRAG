#!/usr/bin/env bash
# What's running, where, and is it healthy.
source "$(dirname "$0")/common.sh"
require_az

step "Container apps in $RESOURCE_GROUP"
az containerapp list -g "$RESOURCE_GROUP" \
  --query "[].{name:name, url:properties.configuration.ingress.fqdn, cpu:properties.template.containers[0].resources.cpu, memory:properties.template.containers[0].resources.memory, state:properties.runningStatus}" \
  -o table

if [[ -n "${API_URL:-}" ]]; then
  step "API health ($API_URL/health)"
  curl -sS "$API_URL/health" | python3 -m json.tool | head -40 || warn "API not reachable"
fi
if [[ -n "${QDRANT_URL:-}" ]]; then
  step "Qdrant collections"
  curl -sS -H "api-key: $QDRANT_API_KEY" "$QDRANT_URL/collections" | python3 -m json.tool || warn "Qdrant not reachable"
fi

cat <<MSG

Logs (live):  az containerapp logs show -n $BACKEND_APP -g $RESOURCE_GROUP --follow
Spend so far: Azure portal -> Cost Management -> Cost analysis (updates every few hours)
MSG
