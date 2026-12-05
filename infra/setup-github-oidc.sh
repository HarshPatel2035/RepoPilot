#!/usr/bin/env bash
# Let GitHub Actions deploy RepoPilot without storing any Azure password (OIDC).
#
# Creates an Entra ID app registration that trusts only this repo's "production" environment,
# gives it Contributor on the container app alone (not the subscription), and stores the
# non-secret IDs as GitHub repository variables.
#
#   az login && gh auth status
#   infra/setup-github-oidc.sh
set -euo pipefail

RG="${RG:-repopilot-rg}"
APP_NAME="${APP_NAME:-repopilot-app}"
REPO="${REPO:-$(gh repo view --json nameWithOwner -q .nameWithOwner)}"
IDENTITY_NAME="repopilot-github-deploy"

SUBSCRIPTION_ID="$(az account show --query id -o tsv)"
TENANT_ID="$(az account show --query tenantId -o tsv)"
SCOPE="$(az containerapp show -g "$RG" -n "$APP_NAME" --query id -o tsv)"

cat <<EOF
About to:
  create Entra app registration  $IDENTITY_NAME (no password or certificate)
  trust GitHub OIDC tokens from   repo:$REPO, environment "production" only
  grant Contributor on            $APP_NAME (this container app only)
  set GitHub variables on         $REPO and create its "production" environment
EOF
read -rp "Continue? [y/N] " answer
[[ "$answer" =~ ^[Yy]$ ]] || { echo "Cancelled."; exit 1; }

CLIENT_ID="$(az ad app list --display-name "$IDENTITY_NAME" --query '[0].appId' -o tsv)"
if [[ -z "$CLIENT_ID" ]]; then
  CLIENT_ID="$(az ad app create --display-name "$IDENTITY_NAME" --query appId -o tsv)"
fi
az ad sp show --id "$CLIENT_ID" >/dev/null 2>&1 || az ad sp create --id "$CLIENT_ID" --output none

if ! az ad app federated-credential list --id "$CLIENT_ID" --query "[].name" -o tsv | grep -qx github-production; then
  az ad app federated-credential create --id "$CLIENT_ID" --parameters "{
    \"name\": \"github-production\",
    \"issuer\": \"https://token.actions.githubusercontent.com\",
    \"subject\": \"repo:$REPO:environment:production\",
    \"audiences\": [\"api://AzureADTokenExchange\"]
  }" --output none
fi

az role assignment create --assignee "$CLIENT_ID" --role Contributor --scope "$SCOPE" --output none

gh api --method PUT "repos/$REPO/environments/production" --silent
gh variable set AZURE_CLIENT_ID --repo "$REPO" --body "$CLIENT_ID"
gh variable set AZURE_TENANT_ID --repo "$REPO" --body "$TENANT_ID"
gh variable set AZURE_SUBSCRIPTION_ID --repo "$REPO" --body "$SUBSCRIPTION_ID"
gh variable set AZURE_RESOURCE_GROUP --repo "$REPO" --body "$RG"
gh variable set AZURE_CONTAINERAPP --repo "$REPO" --body "$APP_NAME"

echo "Done. The next push to main that passes CI deploys automatically."
