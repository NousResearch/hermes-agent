/** How adding, opening and removing the local agent moves Light's primary connection. */
import { evictConnectionCaches } from '../connection-caches'
import { modeIsRemoteLike } from '../connection-config'
import { applyConnectionConfigAtomically } from '../connection-config-apply'
import { backendScopePrefix, type ConnectionRegistry, LOCAL_CONNECTION_ID } from '../connection-registry'
import { withoutGlobalRoute } from '../connection-registry-remove'
import { availableConnections, type DesktopRemoteRoute, keepLightPrimary } from '../desktop-remote-route'
import type { ConnectionsChange } from '../gateway-connections-store'
import { rehomePrimaryConnection } from '../primary-connection-rehome'

export interface LocalAgentRouting {
  readRegistry: () => ConnectionRegistry
  writeRegistry: (registry: ConnectionRegistry, base?: ConnectionRegistry) => unknown
  readConfig: () => Record<string, any>
  writeConfig: (config: Record<string, any>) => void
  /** The remote the primary boots on, or null for this computer. */
  route: (registry: ConnectionRegistry) => DesktopRemoteRoute | null
  assertCanChange: () => void
  announce: (change: ConnectionsChange) => void
  resumeSetup: () => boolean
  clearFailure: () => void
  /** Whether the live primary is remote. Null when none is connected. */
  primaryIsRemote: () => boolean | null
  teardownPrimary: (options?: { soft: boolean }) => Promise<unknown>
  resetPrimary: () => Promise<unknown>
  applyPrimary: (registry: ConnectionRegistry) => void
  pool: Map<string, { remote?: boolean; remoteBaseUrl?: null | string }>
}

function dialed({ route }: LocalAgentRouting, registry: ConnectionRegistry): DesktopRemoteRoute | null {
  try {
    return route(registry)
  } catch {
    // An incomplete route is the boot's to report.
    return null
  }
}

/** Never empty: until the user opens the agent as primary, any remote they have or add stays in front. */
export function currentRemote(io: LocalAgentRouting): string {
  const view = availableConnections(io.readRegistry())

  return dialed(io, view)?.connectionId || view.primary || LOCAL_CONNECTION_ID
}

export function announceAdded({ announce }: LocalAgentRouting): void {
  announce({ connectionId: LOCAL_CONNECTION_ID, reason: 'saved' })
}

export async function openAsPrimary(
  io: LocalAgentRouting,
  withoutFallback: (change: () => Promise<void>) => Promise<void>
): Promise<void> {
  io.assertCanChange()
  await withoutFallback(() => makePrimary(io))
}

async function makePrimary(io: LocalAgentRouting): Promise<void> {
  const config = io.readConfig()
  const registry = io.readRegistry()
  const next = { ...registry, primary: LOCAL_CONNECTION_ID, lastUsed: LOCAL_CONNECTION_ID }

  if (io.resumeSetup()) {
    io.writeRegistry(next, registry)
    announceAdded(io)

    return
  }

  await applyConnectionConfigAtomically({
    previousConfig: config,
    previousRegistry: registry,
    // The saved route outranks the list's primary. Its gateway stays in the list.
    nextConfig: modeIsRemoteLike(config?.mode) || config?.mode === 'ssh' ? withoutGlobalRoute(config) : config,
    nextRegistry: next,
    writeConfig: io.writeConfig,
    writeRegistry: io.writeRegistry,
    apply: async () => {
      await rehomePrimaryConnection({
        mode: 'local',
        clearLocalBootstrapFailure: io.clearFailure,
        resumeFirstRunRemote: () => false,
        teardownPrimaryBackend: async options => {
          await io.teardownPrimary(options)
          io.clearFailure()
        },
        notifyConnectionApplied: () => io.applyPrimary(next)
      })
    }
  })
  announceAdded(io)
}

/** Call once the agent no longer counts as added. Windows on it move to a saved remote, or to setup. */
export async function leaveRemoved(io: LocalAgentRouting, fallback: string): Promise<void> {
  let wasLocal = true

  try {
    const registry = io.readRegistry()
    const view = availableConnections(registry)
    const route = dialed(io, registry)
    wasLocal = !(io.primaryIsRemote() ?? (Boolean(fallback && view.connections.length) || Boolean(route)))
    const saved = (id: string) => view.connections.find(connection => connection.id === id)?.id
    const next = saved(fallback) || saved(view.lastUsed) || view.connections[0]?.id

    if (next && !view.primary && !route) {
      if (fallback) {
        // Light never chose local here, so that choice is full Desktop's. Stay on the remote for this run.
        keepLightPrimary({ ...registry, primary: next }, registry)
      } else {
        // Light made local the primary itself. Without this the next launch opens setup.
        io.writeRegistry({ ...registry, primary: next, lastUsed: next }, registry)
      }
    }
  } finally {
    const prefix = backendScopePrefix(LOCAL_CONNECTION_ID)

    for (const [key, entry] of io.pool) {
      if (key.startsWith(prefix) || (!key.startsWith('conn:') && !entry.remote && !entry.remoteBaseUrl)) {
        io.pool.delete(key)
      }
    }

    evictConnectionCaches(LOCAL_CONNECTION_ID)

    try {
      if (wasLocal) {
        await io.resetPrimary()
      }
    } finally {
      io.announce({ connectionId: LOCAL_CONNECTION_ID, reason: 'removed' })
    }
  }
}
