import type { ReloadMcpResult } from '@hermes/shared'

import type { ProfileScope } from '@/hermes'
import { translateNow } from '@/i18n'
import { hasRegistryTopology } from '@/store/connection-registry-state'
import { activeGatewayConnectionId } from '@/store/gateway'
import { notify } from '@/store/notifications'
import { $activeGatewayProfile, normalizeProfileKey } from '@/store/profile'
import { ambientRequestFor } from '@/store/session-gone-latch'
import { ambientGatewayOwnsEverySession } from '@/store/session-owner-resolution'
import { knownOwnerForSession, requestForOwnedSession } from '@/store/session-states'
import { refreshToolMediaOwners } from '@/store/tool-media-owners'

/**
 * What `reload.mcp` did for the chat that asked. The gateway decides and commits; Desktop only reads its
 * answer, so a successful RPC envelope alone never means the chat got the change.
 */
export interface McpReloadOutcome {
  /** A turn was running or queued: the chat keeps its servers until the turn finishes and MCP reloads
   *  again, or until it is reopened. */
  deferred: boolean
  /** Configured servers that did not connect, beside whatever did apply. */
  unavailable: string[]
  /** The MCP servers the chat's committed policy runs; null from a gateway that does not report them. */
  sessionServers: null | string[]
}

function targetForScope(scope: ProfileScope, connection: null | string, profile: string) {
  if (scope && typeof scope === 'object') {
    return { connection: scope.connectionId?.trim() || 'local', profile: normalizeProfileKey(scope.profile) }
  }

  return { connection, profile: normalizeProfileKey(scope ?? profile) }
}

function targetForOwner(owner: ReturnType<typeof knownOwnerForSession>, connection: null | string, profile: string) {
  if (owner && typeof owner === 'object') {
    return { connection: owner.connectionId.trim(), profile: normalizeProfileKey(owner.targetProfile ?? owner.profile) }
  }

  return { connection, profile: normalizeProfileKey(owner ?? profile) }
}

/** A saved MCP edit may reload only the chat whose backend/profile owns that edit. */
export function canReloadMcpForScope(scope: ProfileScope, sessionId: null | string | undefined): boolean {
  const registryTopology = hasRegistryTopology()
  const currentConnection = activeGatewayConnectionId() ?? (registryTopology ? null : 'local')
  const currentProfile = normalizeProfileKey($activeGatewayProfile.get())
  const owner = knownOwnerForSession(sessionId)

  if (sessionId && !owner && !ambientGatewayOwnsEverySession()) {
    return false
  }
  // A bare profile cannot establish which registry connection owns a chat.
  if (typeof owner === 'string' && registryTopology) {
    return false
  }

  const target = targetForScope(scope, currentConnection, currentProfile)
  const actual = targetForOwner(owner, currentConnection, currentProfile)

  return Boolean(target.connection && actual.connection && target.connection === actual.connection && target.profile === actual.profile)
}

export async function reloadMcpForScope(
  gateway: Parameters<typeof ambientRequestFor>[0],
  scope: ProfileScope,
  sessionId: null | string | undefined
): Promise<McpReloadOutcome | null> {
  if (!canReloadMcpForScope(scope, sessionId)) {
    return null
  }

  return reloadMcp(gateway, sessionId)
}

export async function reloadMcp(
  gateway: Parameters<typeof ambientRequestFor>[0],
  sessionId: null | string | undefined
): Promise<McpReloadOutcome> {
  // The chat's MCP set lives on its owner; the ambient socket refuses (or
  // reloads the wrong profile for) another profile's session.
  const result = await requestForOwnedSession<ReloadMcpResult>(sessionId, ambientRequestFor(gateway), 'reload.mcp', {
    confirm: true,
    session_id: sessionId ?? undefined
  })

  // Reconnected servers can register tools a package's renderer was waiting on.
  refreshToolMediaOwners()

  return {
    deferred: result?.session === 'busy',
    sessionServers: result?.session_servers ?? null,
    unavailable: result?.unavailable ?? []
  }
}

/** Tell the user what did not take effect: a deferred chat, and servers (other than `skip`) that did not
 *  connect. */
export function announceMcpReload(outcome: McpReloadOutcome, skip: readonly string[] = []): void {
  if (outcome.deferred) {
    notify({ id: 'mcp-reload-deferred', kind: 'info', message: translateNow('promptNotices.mcpReloadDeferred') })
  }

  const unavailable = outcome.unavailable.filter(name => !skip.includes(name))

  if (unavailable.length > 0) {
    notify({
      id: 'mcp-reload-unavailable',
      kind: 'warning',
      message: translateNow('promptNotices.mcpReloadUnavailable', unavailable.join(', ')),
      title: translateNow('settings.mcp.reloadFailed')
    })
  }
}
