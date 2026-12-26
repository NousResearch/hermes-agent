import { modeIsRemoteLike, normalizeRemoteBaseUrl, normalizeSshConfig } from './connection-config'
import { applyConnectionConfigAtomically } from './connection-config-apply'
import {
  type ConnectionRegistry,
  LOCAL_CONNECTION_ID,
  normalizeConnectionInput,
  reconcileRegistryDrift,
  removeConnection,
  uniqueLabel,
  upsertConnection
} from './connection-registry'
import { availableConnections } from './desktop-remote-route'
import { isLightVariant } from './install-stamp'

interface ConnectionRemovalWriters {
  writeConfig: (config: Record<string, any>) => void
  writeRegistry: (registry: ConnectionRegistry) => void
}

/** connection.json with its app-global route reset to local (per-profile overrides kept). */
export const withoutGlobalRoute = (config: Record<string, any>) => ({ ...config, mode: 'local', remote: {} })

/** user@host:port::remoteProfile of an SSH route, or null when it names no host. */
function sshRouteKey(route: Record<string, any>): null | string {
  const ssh = normalizeSshConfig({ ...route, mode: 'ssh' })

  return ssh
    ? `${(ssh.user || '').trim().toLowerCase()}@${ssh.host.trim().toLowerCase()}:${ssh.port || 22}::${ssh.remoteProfile || ''}`
    : null
}

const urlKey = (url: unknown): string => {
  try {
    return normalizeRemoteBaseUrl(url)
  } catch {
    return ''
  }
}

/**
 * True when connection.json's app-global route names a gateway the saved list no
 * longer holds (same URL; same SSH user, host, port and remote profile). The list
 * is the authority once it exists: such a route was removed (here or by the
 * Webapp), so it must be dropped, never re-added.
 */
export function globalRouteRemoved(registry: ConnectionRegistry, config: Record<string, any>): boolean {
  const remote = config?.remote && typeof config.remote === 'object' ? config.remote : {}

  if (config?.mode === 'ssh') {
    const key = sshRouteKey(remote)

    return Boolean(key) && !registry.connections.some(c => c.kind === 'ssh' && sshRouteKey(c) === key)
  }

  const url = modeIsRemoteLike(config?.mode) ? urlKey(remote.url) : ''

  return (
    Boolean(url) &&
    !registry.connections.some(c => (c.kind === 'remote' || c.kind === 'cloud') && urlKey(c.url) === url)
  )
}

/**
 * The list with connection.json's app-global route registered (Settings save / apply).
 *
 * An explicit save/apply is the user naming a route, so an SSH route joins the list
 * unless an entry with the same user, host, port AND remote profile exists. The
 * migration repair (reconcileRegistryDrift) instead realigns a same-host entry, which
 * here would overwrite another saved profile on that host.
 *
 * A route new to the list becomes primary either way (what the read-time repair did
 * for an unregistered route before this list was the authority). `select` is Apply:
 * the window is routed to the list's primary, so a route that matches an existing
 * entry must become primary too, or Apply coder -> writer -> coder stays on writer.
 * Save omits it: Save is persistence-only and leaves a registered route's primary as is.
 */
export function registerGlobalRoute(
  registry: ConnectionRegistry,
  config: Record<string, any>,
  { select = false }: { select?: boolean } = {}
): ConnectionRegistry {
  if (config?.mode !== 'ssh') {
    return reconcileRegistryDrift(registry, config).registry
  }

  const route = config.remote && typeof config.remote === 'object' ? config.remote : {}
  const key = sshRouteKey(route)

  if (!key) {
    return registry
  }

  const ssh = normalizeSshConfig({ ...route, mode: 'ssh' })!
  const { mode: _mode, ...sshFields } = ssh
  const existing = registry.connections.find(c => c.kind === 'ssh' && sshRouteKey(c) === key)

  if (existing) {
    // Same gateway (user, host, port, profile): carry a corrected key or Hermes path onto it.
    const aligned = { ...existing }
    delete aligned.keyPath
    delete aligned.remoteHermesPath
    const { host: _host, user: _user, port: _port, remoteProfile: _profile, ...paths } = sshFields
    Object.assign(aligned, paths)
    // Changing the discovery path invalidates the old probe verdict.
    if (
      aligned.agentToolsOnly === true &&
      ((existing.keyPath || '') !== (aligned.keyPath || '') ||
        (existing.remoteHermesPath || '') !== (aligned.remoteHermesPath || ''))
    ) {
      delete aligned.agentToolsOnly
    }
    const next = upsertConnection(registry, aligned)

    return select && !(aligned.kind === 'ssh' && aligned.agentToolsOnly === true)
      ? { ...next, primary: aligned.id, lastUsed: aligned.id }
      : next
  }

  const label = uniqueLabel(
    ssh.remoteProfile ? `${ssh.host} (${ssh.remoteProfile})` : ssh.host,
    registry.connections.map(c => c.label)
  )

  try {
    const entry = normalizeConnectionInput({ kind: 'ssh', label, ...sshFields }, registry)

    return { ...upsertConnection(registry, entry), primary: entry.id, lastUsed: entry.id }
  } catch {
    // Not a route we can register; the apply keeps failing the way it already does.
    return registry
  }
}

interface GlobalRouteIo {
  readConfig: () => Record<string, any>
  writeConfig: (config: Record<string, any>) => void
  profiles?: {
    connectionRemoved: (connectionId: string) => void
    getDefault: () => { connectionId: null | string } | null
  }
  log?: (message: string) => void
}

/**
 * Reset connection.json's app-global route (and, on Light, a saved default
 * profile route) when the saved list no longer holds it. Without this a
 * removed gateway keeps winning the primary boot route over the list's primary.
 */
export function forgetRemovedGlobalRoute(registry: ConnectionRegistry, io: GlobalRouteIo): boolean {
  let cleared = false
  const config = io.readConfig()

  if (globalRouteRemoved(registry, config)) {
    io.writeConfig(withoutGlobalRoute(config))
    io.log?.('[connections] connection.json named a gateway no longer in the saved list; its route was reset to local')
    cleared = true
  }

  const profiles = isLightVariant() ? io.profiles : undefined
  const defaultId = profiles?.getDefault()?.connectionId

  if (
    profiles &&
    defaultId &&
    defaultId !== LOCAL_CONNECTION_ID &&
    !registry.connections.some(c => c.id === defaultId)
  ) {
    profiles.connectionRemoved(defaultId)
    io.log?.(`[profile] cleared default gateway "${defaultId}": it is no longer in the saved list`)
    cleared = true
  }

  return cleared
}

function registryAfterRemoval(registry: ConnectionRegistry, id: string): ConnectionRegistry {
  const next = removeConnection(registry, id)

  if (next === registry || !isLightVariant() || availableConnections(registry).primary !== id) {
    return next
  }

  // Light cannot use the shared store's local fallback. Persist the replacement
  // in the same write so the window and the next launch see the same agent.
  const remaining = availableConnections(next)
  const fallback = remaining.lastUsed || remaining.connections[0]?.id

  if (!fallback) {
    return next
  }

  // A last-used launch can have a local primary belonging to full Desktop.
  return { ...next, primary: registry.primary === id ? fallback : next.primary, lastUsed: fallback }
}

/** Persist the saved-connection removal before tearing down its live resources. */
export async function removeSavedConnection(
  id: string,
  registry: ConnectionRegistry,
  config: Record<string, any>,
  writers: ConnectionRemovalWriters
): Promise<ConnectionRegistry> {
  const nextRegistry = registryAfterRemoval(registry, id)

  // Use the reader's identity policy: clear only a global legacy route that
  // this deletion would cause it to re-import. An unrelated removal, a route
  // still represented by another entry, and pre-existing drift stay untouched.
  if (!globalRouteRemoved(registry, config) && globalRouteRemoved(nextRegistry, config)) {
    await applyConnectionConfigAtomically({
      previousConfig: config,
      previousRegistry: registry,
      nextConfig: withoutGlobalRoute(config),
      nextRegistry,
      ...writers,
      apply: async () => undefined
    })
  } else {
    writers.writeRegistry(nextRegistry)
  }

  return nextRegistry
}
