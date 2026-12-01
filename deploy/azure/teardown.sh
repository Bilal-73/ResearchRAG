#!/usr/bin/env bash
# Delete EVERYTHING this project created in Azure — the whole resource group —
# so nothing keeps billing. Your code, backend/.env and the local corpus are untouched.
source "$(dirname "$0")/common.sh"
require_az

if ! az group exists -n "$RESOURCE_GROUP" | grep -q true; then
  ok "Resource group $RESOURCE_GROUP does not exist — nothing to delete"; exit 0
fi

step "This deletes resource group '$RESOURCE_GROUP' and every resource in it:"
az resource list -g "$RESOURCE_GROUP" --query "[].{name:name, type:type}" -o table
read -r -p "Type the resource group name to confirm: " answer
[[ "$answer" == "$RESOURCE_GROUP" ]] || die "Cancelled"

az group delete -n "$RESOURCE_GROUP" --yes --no-wait
rm -f "$STATE_FILE"
ok "Deletion started (takes a few minutes). Check: az group exists -n $RESOURCE_GROUP"
