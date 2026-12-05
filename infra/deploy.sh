#!/usr/bin/env bash
# Create or update RepoPilot in Azure (resource group, Postgres, Container Apps).
#
# Secrets are generated on this machine and kept in $SECRETS (mode 600); they are never
# printed. The Groq API key is read with hidden input and stored in the same file.
#
#   az login
#   IMAGE=ghcr.io/<owner>/repopilot:latest infra/deploy.sh
set -euo pipefail

RG="${RG:-repopilot-rg}"
LOCATION="${LOCATION:-canadacentral}"
IMAGE="${IMAGE:?set IMAGE, e.g. ghcr.io/<owner>/repopilot:latest}"
SECRETS="${SECRETS:-$HOME/.repopilot/production.env}"
DAILY_BUDGET_USD="${DAILY_BUDGET_USD:-1.0}"
HERE="$(cd "$(dirname "$0")" && pwd)"

az account show >/dev/null 2>&1 || { echo "Not signed in: run 'az login' first." >&2; exit 1; }
SUBSCRIPTION="$(az account show --query name -o tsv)"

cat <<EOF
About to create or update, in subscription "$SUBSCRIPTION":
  resource group   $RG ($LOCATION)
  PostgreSQL       Flexible Server, Burstable B1ms, 32 GB    ~US\$13-15/month
  Container Apps   1 app, 1 vCPU / 2 GiB, scales to zero     mostly within the free grant
  Log Analytics    30-day retention                         a few cents/month at this volume
  image            $IMAGE
  daily LLM budget for the public demo: US\$$DAILY_BUDGET_USD
EOF
read -rp "Continue? [y/N] " answer
[[ "$answer" =~ ^[Yy]$ ]] || { echo "Cancelled."; exit 1; }

mkdir -p "$(dirname "$SECRETS")"
chmod 700 "$(dirname "$SECRETS")"
umask 077
if [[ ! -f "$SECRETS" ]]; then
  # Hex and alphanumerics only: safe inside the Postgres connection URL and JSON.
  {
    echo "POSTGRES_PASSWORD=$(openssl rand -hex 24)"
    echo "ADMIN_TOKEN=$(openssl rand -base64 48 | tr -dc 'A-Za-z0-9' | head -c 40)"
  } >"$SECRETS"
  echo "Generated new secrets in $SECRETS"
fi
# shellcheck disable=SC1090
source "$SECRETS"

if [[ -z "${GROQ_API_KEY:-}" ]]; then
  read -rsp "Groq API key (hidden; press Enter to deploy without LLM features): " GROQ_API_KEY
  echo
  [[ -n "$GROQ_API_KEY" ]] && echo "GROQ_API_KEY=$GROQ_API_KEY" >>"$SECRETS"
fi

# Pass secrets through a private temp file, not the command line (visible in `ps`).
PARAMS="$(mktemp)"
trap 'rm -f "$PARAMS"' EXIT
cat >"$PARAMS" <<EOF
{
  "\$schema": "https://schema.management.azure.com/schemas/2019-04-01/deploymentParameters.json#",
  "contentVersion": "1.0.0.0",
  "parameters": {
    "image": {"value": "$IMAGE"},
    "postgresPassword": {"value": "$POSTGRES_PASSWORD"},
    "adminToken": {"value": "$ADMIN_TOKEN"},
    "groqApiKey": {"value": "${GROQ_API_KEY:-}"},
    "dailyBudgetUsd": {"value": "$DAILY_BUDGET_USD"}
  }
}
EOF

az group create --name "$RG" --location "$LOCATION" --output none
echo "Deploying (Postgres takes about 5-10 minutes the first time)..."
az deployment group create \
  --resource-group "$RG" \
  --name repopilot \
  --template-file "$HERE/main.bicep" \
  --parameters "@$PARAMS" \
  --query "properties.outputs.{url: url.value, app: containerAppName.value}" \
  --output table

echo
echo "Done. Sign in on the site with the ADMIN_TOKEN stored in $SECRETS."
