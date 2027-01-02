import type { McpServerSummary } from '@/types/hermes'

import { capabilityScoped, hermesApi, type ProfileScope, profileScoped } from './client'

export interface McpToolAnnotations {
  destructiveHint?: boolean
  idempotentHint?: boolean
  openWorldHint?: boolean
  readOnlyHint?: boolean
}

export interface McpTestResult {
  ok: boolean
  error?: string
  /** `schema_chars` (converted registry-schema size, chars) is additive —
   *  older backends omit it and the cost overlay shows no token estimate. */
  tools: { annotations?: McpToolAnnotations; description: string; name: string; schema_chars?: number }[]
  /** Capability counts (absent on older backends / failed probes). */
  prompts?: number
  resources?: number
}

export interface McpOAuthFlow {
  flow_id: string
  server_name: string
  status: 'starting' | 'authorization_required' | 'approved' | 'error'
  authorization_url: string | null
  error: string | null
  tools?: { name: string; description: string }[]
}

/** Return cached live tools when connected (unless `refresh: true`), else connect, list tools, disconnect. */
export function testMcpServer(
  name: string,
  profile?: ProfileScope,
  options?: { refresh?: boolean }
): Promise<McpTestResult> {
  const query = options?.refresh ? '?refresh=true' : ''

  return window.hermesDesktop.api<McpTestResult>({
    ...capabilityScoped(profile),
    path: `/api/mcp/servers/${encodeURIComponent(name)}/test${query}`,
    method: 'POST',
    timeoutMs: 60_000
  })
}

export interface McpServerToolsFilterPayload {
  exclude?: string[]
  include?: string[]
}

/** Persist enabled/disabled state for both config and plugin MCP servers. */
export function saveMcpServerEnabled(
  name: string,
  enabled: boolean,
  profile?: ProfileScope
): Promise<{ enabled: boolean; name: string; ok: boolean }> {
  return window.hermesDesktop.api<{ enabled: boolean; name: string; ok: boolean }>({
    ...capabilityScoped(profile),
    path: `/api/mcp/servers/${encodeURIComponent(name)}/enabled`,
    method: 'PUT',
    body: { enabled }
  })
}

/** Persist per-server include/exclude tool filters for both config and plugin MCP servers. */
export function saveMcpServerTools(
  name: string,
  filter: McpServerToolsFilterPayload,
  profile?: ProfileScope
): Promise<{ name: string; ok: boolean; tools: McpServerToolsFilterPayload | null }> {
  return window.hermesDesktop.api<{ name: string; ok: boolean; tools: McpServerToolsFilterPayload | null }>({
    ...capabilityScoped(profile),
    path: `/api/mcp/servers/${encodeURIComponent(name)}/tools`,
    method: 'PUT',
    body: filter
  })
}

/** Whether the server has a stored sign-in. After a failed new one, that is the one still in use. A gateway
 *  without this route deleted it before the new sign-in started, so its refusal means no. */
export async function hasStoredMcpSignIn(name: string, profile?: ProfileScope): Promise<boolean> {
  try {
    const result = await window.hermesDesktop.api<{ stored?: boolean }>({
      ...capabilityScoped(profile),
      path: `/api/mcp/servers/${encodeURIComponent(name)}/auth`
    })

    return result.stored === true
  } catch {
    return false
  }
}

export function signOutMcpServer(name: string, profile?: ProfileScope): Promise<{ ok: boolean }> {
  return window.hermesDesktop.api<{ ok: boolean }>({
    ...capabilityScoped(profile),
    path: `/api/mcp/servers/${encodeURIComponent(name)}/sign-out`,
    method: 'POST'
  })
}

export function deleteMcpServer(name: string, profile?: ProfileScope): Promise<{ ok: boolean }> {
  return window.hermesDesktop.api<{ ok: boolean }>({
    ...capabilityScoped(profile),
    path: `/api/mcp/servers/${encodeURIComponent(name)}`,
    method: 'DELETE'
  })
}

/** Replace the whole `mcp_servers` map (the mcp.json editor's save). Unlike
 *  `saveHermesConfig`, this REPLACES rather than deep-merges, so deletes,
 *  re-enables (dropping `enabled: false`), and removed nested fields persist. */
export function saveMcpServers(
  servers: Record<string, Record<string, unknown>>,
  profile?: ProfileScope
): Promise<{ ok: boolean }> {
  return window.hermesDesktop.api<{ ok: boolean }>({
    ...capabilityScoped(profile),
    path: '/api/mcp/servers',
    method: 'PUT',
    body: { servers }
  })
}

/** Capture the source before the first await. Every OAuth RPC, including
 *  cleanup after a foreground switch, belongs to this (connection, profile).
 *  Import the store lazily: it consumes the API barrel during initialization. */
export function mcpOAuthRpc(scope?: ProfileScope) {
  const { connectionId = null, profile = 'default' } = capabilityScoped(scope)

  return async <T>(action: 'start' | 'poll' | 'callback' | 'cancel', params: Record<string, unknown>): Promise<T> => {
    const { requestGatewayForAgent } = await import('@/store/gateway')

    // A remote socket can serve several homes even when routing does not inject a profile.
    return requestGatewayForAgent<T>(
      connectionId,
      profile,
      `mcp.servers.oauth.${action}`,
      { ...params, profile },
      60_000
    )
  }
}

// ---------------------------------------------------------------------------
// MCP servers — structured list / test / enable toggle / catalog (parity with
// `hermes mcp` and the dashboard MCP page). Raw JSON editing stays in
// config.yaml via saveHermesConfig.
// ---------------------------------------------------------------------------

export function listMcpServers(): Promise<{ servers: McpServerSummary[] }> {
  return hermesApi<{ servers: McpServerSummary[] }>({
    ...profileScoped(),
    path: '/api/mcp/servers'
  })
}

export function setMcpServerEnabled(name: string, enabled: boolean): Promise<{ ok: boolean }> {
  return hermesApi<{ ok: boolean }>({
    ...profileScoped(),
    path: `/api/mcp/servers/${encodeURIComponent(name)}/enabled`,
    method: 'PUT',
    body: { enabled }
  })
}
