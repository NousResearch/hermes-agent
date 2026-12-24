import { isAgentToolsOnlyConnection } from '../../shared/src/connection-role'

import {
  connectionScopeKey,
  modeIsRemoteLike,
  normalizeSshConfig,
  normAuthMode,
  profileRemoteOverride,
  profileSshOverride
} from './connection-config'
import { backendScopeKey, type ConnectionKind, type ConnectionRegistry, LOCAL_CONNECTION_ID, sameSshTarget } from './connection-registry'
import { matchingConnectionId, type StoredRoute } from './connection-route-identity'
import { assertLocalBackendAllowed, isLightVariant } from './install-stamp'

/** Light's primary for this run, when the shared list has none that Light can use. */
let standIn = ''

// The shared store always contains This device. It is not a dialable source
// on Light. Leave an unregistered primary (e.g. an env URL) unqualified;
// inventing a local id for it would route requests to the wrong machine.
export function availableConnections(registry: ConnectionRegistry): ConnectionRegistry {
  if (!isLightVariant()) {
    return registry
  }

  const connections = registry.connections.filter(connection => connection.kind !== 'local')
  // Tool-only rows remain visible in Settings, but cannot become Light's gateway.
  const gateways = connections.filter(connection => !isAgentToolsOnlyConnection(connection))
  const lastUsed = registry.lastUsed === LOCAL_CONNECTION_ID || connections.some(
    connection => connection.id === registry.lastUsed && isAgentToolsOnlyConnection(connection)
  ) ? '' : registry.lastUsed
  const primary = registry.primary === LOCAL_CONNECTION_ID || connections.some(
    connection => connection.id === registry.primary && isAgentToolsOnlyConnection(connection)
  ) ? '' : registry.primary

  const kept = gateways.some(connection => connection.id === standIn) ? standIn : ''

  // A saved last-used remote must not sit behind a first-run setup waiter.
  return {
    ...registry,
    connections,
    primary: primary || (registry.launchMode === 'last-used' ? lastUsed : '') || kept,
    lastUsed
  }
}

/** A gateway was removed, or full Desktop made its own agent primary, while Light runs. That is no fresh
 *  install: until Light restarts, stay with its primary while that is saved, else with another saved gateway.
 *  True when Light's primary is gone, so what was dialed for it is of no use. */
export function keepLightPrimary(before: ConnectionRegistry, after: ConnectionRegistry): boolean {
  const was = availableConnections(before).primary

  if (!isLightVariant() || !was) {
    return false
  }

  standIn = ''
  const { connections, primary } = availableConnections(after)
  const gateways = connections.filter(connection => !isAgentToolsOnlyConnection(connection))
  const kept = gateways.find(connection => connection.id === was)

  if (!primary) {
    standIn = (kept ?? gateways[0])?.id ?? ''
  }

  return !kept
}

export function assertConnectionAllowed(connectionId: unknown): void {
  if (String(connectionId ?? '').trim() === LOCAL_CONNECTION_ID) {
    assertLocalBackendAllowed()
  }
}

// Test, Save and Apply share the same fallback for unrecognized modes. Enforce
// the artifact policy before a local fallback can overwrite a working remote.
export function requestedConnectionMode(mode: unknown): ConnectionKind {
  if (mode === 'ssh' || mode === 'cloud' || mode === 'remote') {
    return mode
  }

  assertLocalBackendAllowed()

  return 'local'
}

// A bare profile and This device share a legacy pool key. Reject the latter
// BEFORE joining a pending dial: the former can resolve to a remote.
export function backendDialKey(connectionId: null | string | undefined, profile: null | string | undefined): string {
  assertConnectionAllowed(connectionId)

  return backendScopeKey(connectionId, profile)
}

type RouteSource = 'env' | 'profile' | 'registry' | 'settings'

interface SshRouteConfig {
  host: string
  keyPath?: string
  mode: 'ssh'
  port?: number
  remoteHermesPath?: string
  remoteProfile?: string
  user?: string
}

/**
 * A legacy profile/global SSH route targets a tool-only saved host when its
 * discovery target (host/user/port/remoteHermesPath) matches, independent of
 * profile names and key paths. An explicit remoteHermesPath only matches an
 * annotated row that carries the same path (annotations never have one).
 */
function targetsToolOnlyDiscoveryHost(registry: ConnectionRegistry, ssh: SshRouteConfig): boolean {
  return (registry.connections || []).some(
    connection => isAgentToolsOnlyConnection(connection) && sameSshTarget(connection, ssh)
  )
}

export type DesktopRemoteRoute =
  | {
      authMode: 'oauth' | 'token'
      connectionId?: string
      headers?: Record<string, unknown>
      kind: 'cloud' | 'remote'
      /** A desktop plugin's launcher on this computer serves this profile route. */
      launcher?: { plugin: string }
      org?: string
      source: RouteSource
      token?: unknown
      url: string
    }
  | {
      connectionId?: string
      kind: 'ssh'
      /** Registry routes: per-owner reuse tokens (see RegistryConnection). */
      ownerTokens?: Record<string, unknown>
      source: Exclude<RouteSource, 'env'>
      ssh: SshRouteConfig
      token?: unknown
    }

export interface DesktopRemoteRouteInput {
  config: Record<string, any>
  env?: { token?: null | string; url?: null | string }
  profile?: null | string
  registry: ConnectionRegistry
}

function withConnectionId<T extends object>(route: T, connectionId?: string): T & { connectionId?: string } {
  return connectionId ? { ...route, connectionId } : route
}

/**
 * Pool key used by v1 settings/profile SSH (`sshConnections`).
 *
 * Bootstrap stores the tunnel under sshScopeKey(profile or null).
 * resolveDesktopRemoteRoute may also stamp a registry connectionId when
 * the host matches a v2 row. That id is identity, not the pool key.
 * Looking up backendScopeKey(connectionId, profile) misses the live tunnel.
 */
export function v1SshTerminalPoolKey(route: { source: string }, profile?: null | string): string {
  if (route.source === 'profile') {
    return connectionScopeKey(profile) || ''
  }

  return ''
}

/** The route of a per-profile URL or cloud entry. A plugin's launcher route is never a registered source. */
function profileOverrideRoute(
  registry: ConnectionRegistry,
  profileConfig: null | Record<string, any>,
  override: NonNullable<ReturnType<typeof profileRemoteOverride>>
): DesktopRemoteRoute {
  const kind = profileConfig?.mode === 'cloud' ? 'cloud' : 'remote'
  const authMode = override.authMode === 'oauth' ? 'oauth' : 'token'
  const route = { ...profileConfig, kind } as StoredRoute

  return withConnectionId(
    {
      authMode,
      headers: override.headers,
      kind,
      ...(override.launcher ? { launcher: override.launcher } : {}),
      org: kind === 'cloud' ? String(profileConfig?.org || '').trim() || undefined : undefined,
      source: 'profile' as const,
      token: override.token,
      url: override.url
    },
    override.launcher ? undefined : matchingConnectionId(registry, route, 'unique')
  )
}

export class IncompleteRemoteOverrideError extends Error {}

/**
 * Select one remote route with the existing precedence and freeze any exact
 * registry identity before I/O. A null result means the profile resolves
 * locally. Invalid dial data remains the dialler's error, except the existing
 * env-pair validation which belongs to selection.
 */
export function resolveDesktopRemoteRoute({
  config,
  env = {},
  profile,
  registry
}: DesktopRemoteRouteInput): DesktopRemoteRoute | null {
  const profileKey = connectionScopeKey(profile)
  const profileConfig = profileKey ? config.profiles?.[profileKey] : null
  const sshOverride = profileSshOverride(config, profile)

  if (sshOverride) {
    const route = { ...sshOverride, kind: 'ssh' as const }

    if (targetsToolOnlyDiscoveryHost(registry, sshOverride)) {
      return null
    }

    const matchedId = matchingConnectionId(registry, route, 'unique')

    return withConnectionId(
      {
        kind: 'ssh' as const,
        source: 'profile' as const,
        ssh: sshOverride,
        token: profileConfig?.token
      },
      matchedId
    )
  }

  const override = profileRemoteOverride(config, profile)

  if (override) {
    return profileOverrideRoute(registry, profileConfig, override)
  }

  const envUrl = String(env.url || '').trim()

  if (envUrl) {
    const envToken = String(env.token || '').trim()

    if (!envToken) {
      throw new IncompleteRemoteOverrideError(
        'HERMES_DESKTOP_REMOTE_URL is set but HERMES_DESKTOP_REMOTE_TOKEN is not. ' +
          'Both must be provided to connect to a remote Hermes backend.'
      )
    }

    return { authMode: 'token', kind: 'remote', source: 'env', token: envToken, url: envUrl }
  }

  if (config.mode === 'ssh') {
    const ssh = normalizeSshConfig({ mode: 'ssh', ...(config.remote || {}) })

    if (!ssh) {
      throw new Error('SSH remote mode is selected but no host is configured.')
    }

    if (targetsToolOnlyDiscoveryHost(registry, ssh)) {
      return null
    }

    const route = { ...ssh, kind: 'ssh' as const }
    const primaryMatch = matchingConnectionId(registry, route, 'primary')

    return withConnectionId(
      { kind: 'ssh' as const, source: 'settings' as const, ssh, token: config.remote?.token },
      primaryMatch
    )
  }

  if (!modeIsRemoteLike(config.mode)) {
    // Registry-primary fallback (#91564/#90316): "Make primary" on a
    // registered remote/cloud/ssh gateway only rewrites connections.json —
    // the v1 config.mode stays 'local'. Without this rung the primary boot
    // resolves local and spawns a loopback `hermes serve` the desktop never
    // uses (it dials the registry primary separately): duplicated MCP sets,
    // port squat, and a respawn on every poll. A 'local' registry primary
    // still resolves null, so genuinely-local desktops are untouched.
    return resolveRegistryPrimaryRoute(registry)
  }

  const kind: 'cloud' | 'remote' = config.mode === 'cloud' ? 'cloud' : 'remote'
  const authMode = normAuthMode(config.remote?.authMode)
  const route = { ...config.remote, kind } as StoredRoute

  return withConnectionId(
    {
      authMode,
      headers: config.remote?.headers,
      kind,
      org: kind === 'cloud' ? String(config.remote?.org || '').trim() || undefined : undefined,
      source: 'settings' as const,
      token: config.remote?.token,
      url: String(config.remote?.url || '')
    },
    matchingConnectionId(registry, route, 'primary')
  )
}

/**
 * Lowest-precedence rung: the v2 registry PRIMARY's own transport. Returns
 * null unless the primary names a remote/cloud/ssh entry — i.e. only when the
 * user explicitly made a non-local registered gateway their primary.
 */
function resolveRegistryPrimaryRoute(registry: ConnectionRegistry): DesktopRemoteRoute | null {
  const primaryId = String(registry?.primary || '').trim()

  if (!primaryId) {
    return null
  }

  const entry = (registry.connections || []).find(connection => connection.id === primaryId)

  if (!entry || isAgentToolsOnlyConnection(entry)) {
    return null
  }

  if (entry.kind === 'ssh') {
    const ssh = normalizeSshConfig({ ...entry, mode: 'ssh' })

    if (!ssh) {
      return null
    }

    return {
      connectionId: entry.id,
      kind: 'ssh',
      ownerTokens: entry.ownerTokens,
      source: 'registry',
      ssh,
      token: entry.token
    }
  }

  if (entry.kind !== 'remote' && entry.kind !== 'cloud') {
    return null
  }

  const url = String(entry.url || '').trim()

  if (!url) {
    return null
  }

  return {
    authMode: normAuthMode(entry.authMode),
    connectionId: entry.id,
    headers: entry.headers,
    kind: entry.kind,
    org: entry.kind === 'cloud' ? String(entry.org || '').trim() || undefined : undefined,
    source: 'registry',
    token: entry.token,
    url
  }
}

/**
 * Boot target when the user asked to launch the registry primary. Returns null
 * for last-used mode and for a local primary — those keep the local spawn.
 * Ignores legacy connection.json mode, which must not override this choice.
 */
export function registryPrimaryBootRoute(registry: ConnectionRegistry): DesktopRemoteRoute | null {
  if (registry?.launchMode !== 'primary') {
    return null
  }

  return resolveRegistryPrimaryRoute(registry)
}
