// RepoPilot on Azure: Container Apps (scale to zero) + PostgreSQL Flexible Server with pgvector.
// Deploy with infra/deploy.sh, which generates the secrets locally and never prints them.

@description('Azure region for every resource.')
param location string = resourceGroup().location

@description('Short prefix for resource names.')
@minLength(3)
@maxLength(12)
param namePrefix string = 'repopilot'

@description('Container image to run, e.g. ghcr.io/owner/repopilot:latest (public package).')
param image string

@description('PostgreSQL admin password (URL-safe characters only).')
@secure()
param postgresPassword string

@description('Admin token for signing in to RepoPilot.')
@secure()
param adminToken string

@description('Groq API key; empty disables the LLM features until it is set.')
@secure()
param groqApiKey string = ''

@description('Most the public demo may spend on the LLM per UTC day, in USD.')
param dailyBudgetUsd string = '1.0'

var suffix = uniqueString(resourceGroup().id)
var postgresUser = 'repopilot'
var databaseName = 'repopilot'

resource logs 'Microsoft.OperationalInsights/workspaces@2023-09-01' = {
  name: '${namePrefix}-logs-${suffix}'
  location: location
  properties: {
    sku: { name: 'PerGB2018' }
    retentionInDays: 30
  }
}

resource postgres 'Microsoft.DBforPostgreSQL/flexibleServers@2024-08-01' = {
  name: '${namePrefix}-db-${suffix}'
  location: location
  sku: {
    name: 'Standard_B1ms' // Burstable, the cheapest tier: about US$13-15/month
    tier: 'Burstable'
  }
  properties: {
    version: '17'
    administratorLogin: postgresUser
    administratorLoginPassword: postgresPassword
    storage: { storageSizeGB: 32 }
    backup: { backupRetentionDays: 7, geoRedundantBackup: 'Disabled' }
    highAvailability: { mode: 'Disabled' }
    network: { publicNetworkAccess: 'Enabled' }
  }
}

// pgvector must be allow-listed before CREATE EXTENSION vector works.
resource allowPgvector 'Microsoft.DBforPostgreSQL/flexibleServers/configurations@2024-08-01' = {
  parent: postgres
  name: 'azure.extensions'
  properties: { value: 'VECTOR', source: 'user-override' }
}

resource database 'Microsoft.DBforPostgreSQL/flexibleServers/databases@2024-08-01' = {
  parent: postgres
  name: databaseName
  dependsOn: [allowPgvector]
}

// shortcut: "allow Azure services" (0.0.0.0) lets any Azure-hosted client try to connect (TLS
// and the password still apply); move to VNet integration before handling sensitive data.
resource allowAzureServices 'Microsoft.DBforPostgreSQL/flexibleServers/firewallRules@2024-08-01' = {
  parent: postgres
  name: 'AllowAzureServices'
  properties: { startIpAddress: '0.0.0.0', endIpAddress: '0.0.0.0' }
  dependsOn: [database]
}

resource environment 'Microsoft.App/managedEnvironments@2024-03-01' = {
  name: '${namePrefix}-env-${suffix}'
  location: location
  properties: {
    appLogsConfiguration: {
      destination: 'log-analytics'
      logAnalyticsConfiguration: {
        customerId: logs.properties.customerId
        sharedKey: logs.listKeys().primarySharedKey
      }
    }
  }
}

resource app 'Microsoft.App/containerApps@2024-03-01' = {
  name: '${namePrefix}-app'
  location: location
  properties: {
    managedEnvironmentId: environment.id
    configuration: {
      ingress: {
        external: true
        targetPort: 8000
        transport: 'auto'
        allowInsecure: false // HTTP is redirected to HTTPS
      }
      secrets: [
        {
          name: 'database-url'
          value: 'postgresql://${postgresUser}:${postgresPassword}@${postgres.properties.fullyQualifiedDomainName}:5432/${databaseName}?sslmode=require'
        }
        { name: 'admin-token', value: adminToken }
        { name: 'groq-api-key', value: groqApiKey }
      ]
    }
    template: {
      containers: [
        {
          name: 'api'
          image: image
          resources: { cpu: json('1.0'), memory: '2Gi' }
          env: [
            { name: 'DATABASE_URL', secretRef: 'database-url' }
            { name: 'ADMIN_TOKEN', secretRef: 'admin-token' }
            { name: 'GROQ_API_KEY', secretRef: 'groq-api-key' }
            { name: 'REQUIRE_AUTH', value: 'true' } // refuse to start without ADMIN_TOKEN
            { name: 'COOKIE_SECURE', value: 'true' }
            { name: 'TRUST_PROXY', value: 'true' } // the ingress appends X-Forwarded-For
            { name: 'DAILY_BUDGET_USD', value: dailyBudgetUsd }
          ]
          probes: [
            {
              type: 'Readiness'
              httpGet: { path: '/health', port: 8000 }
              periodSeconds: 10
            }
            {
              type: 'Liveness'
              tcpSocket: { port: 8000 } // not /health: a DB blip should not restart the app
              periodSeconds: 30
            }
          ]
        }
      ]
      scale: {
        minReplicas: 0 // scale to zero when idle: near-free, ~10 s cold start
        maxReplicas: 1 // in-process rate limiter and background indexing assume one replica
      }
    }
  }
  dependsOn: [allowAzureServices]
}

output url string = 'https://${app.properties.configuration.ingress.fqdn}'
output containerAppName string = app.name
output postgresServer string = postgres.name
