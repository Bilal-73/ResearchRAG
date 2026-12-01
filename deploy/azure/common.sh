# Shared helpers for the deploy scripts. Sourced, not run.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
BACKEND_ENV="$REPO_ROOT/backend/.env"
STATE_FILE="$SCRIPT_DIR/.state"      # generated names, URLs and keys (git-ignored)

# shellcheck source=config.sh
source "$SCRIPT_DIR/config.sh"
[[ -f "$STATE_FILE" ]] && source "$STATE_FILE"

step() { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }
ok()   { printf '\033[1;32m    ✓ %s\033[0m\n' "$*"; }
warn() { printf '\033[1;33m    ! %s\033[0m\n' "$*"; }
die()  { printf '\033[1;31m    ✗ %s\033[0m\n' "$*" >&2; exit 1; }

# Remember a value for the later steps (KEY=value lines in .state).
save_state() {
  local key="$1" value="$2"
  touch "$STATE_FILE"; chmod 600 "$STATE_FILE"
  grep -v "^${key}=" "$STATE_FILE" > "$STATE_FILE.tmp" || true
  printf '%s=%q\n' "$key" "$value" >> "$STATE_FILE.tmp"
  mv "$STATE_FILE.tmp" "$STATE_FILE"
  printf -v "$key" '%s' "$value"
}

# Read KEY from backend/.env (ignores comments and inline "# ..." notes).
env_get() {
  [[ -f "$BACKEND_ENV" ]] || { echo ""; return; }
  { grep -E "^$1=" "$BACKEND_ENV" || true; } | tail -n1 | cut -d= -f2- \
    | sed -E 's/[[:space:]]+#.*$//; s/^[[:space:]]+//; s/[[:space:]]+$//; s/^"(.*)"$/\1/'
}

require_env_key() {
  local value; value="$(env_get "$1")"
  [[ -n "$value" && "$value" != \<* ]] || die "$1 is missing in backend/.env (cp backend/.env.example backend/.env and fill it in)"
}

require_az() {
  command -v az >/dev/null || die "Azure CLI not found. Install: curl -sL https://aka.ms/InstallAzureCLIDeb | sudo bash"
  az account show >/dev/null 2>&1 || die "Not logged in. Run: az login"
  az extension add --name containerapp --upgrade --only-show-errors >/dev/null
}

fqdn_of() {
  az containerapp show -g "$RESOURCE_GROUP" -n "$1" --query properties.configuration.ingress.fqdn -o tsv
}
