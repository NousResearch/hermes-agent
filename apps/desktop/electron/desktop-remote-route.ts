import {
  connectionScopeKey,
  modeIsRemoteLike,
  normalizeSshConfig,
  normAuthMode,
  profileRemoteOverride,
  profileSshOverride
} from './connection-config'
import type { ConnectionRegistry } from './connection-registry'
import { matchingConnectionId, type StoredRoute } from './connection-route-identity'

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

    return withConnectionId(
      {
        kind: 'ssh' as const,
        source: 'profile' as const,
        ssh: sshOverride,
        token: profileConfig?.token
      },
      matchingConnectionId(registry, route, 'unique')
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
      throw new Error(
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

    const route = { ...ssh, kind: 'ssh' as const }

    return withConnectionId(
      { kind: 'ssh' as const, source: 'settings' as const, ssh, token: config.remote?.token },
      matchingConnectionId(registry, route, 'primary')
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

  if (!entry) {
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

/** Reachability probe for a remote entry's status endpoint. */
export type RemoteReachableProbe = (url: string) => Promise<boolean>

export interface PreferredPrimary {
  /** Set when the primary was unreachable and `lastUsed` took over this boot. */
  fallbackFrom?: { id: string; label: string }
  registry: ConnectionRegistry
}

/**
 * Boot on a reachable target: when the user's primary is a remote gateway that does not
 * answer, dial the connection that last worked instead of sitting on "connecting" until
 * the UI gives up. Only the primary-launch mode is affected — a local primary still
 * spawns locally, and nothing here is written back to the registry (the user's primary
 * stays what they chose; this is a per-boot routing decision).
 */
export async function preferReachablePrimary(
  registry: ConnectionRegistry,
  probe: RemoteReachableProbe
): Promise<PreferredPrimary> {
  if (!registry || registry.launchMode !== 'primary') {
    return { registry }
  }

  const entries = Array.isArray(registry.connections) ? registry.connections : []
  const primary = entries.find(entry => entry.id === registry.primary)
  const primaryUrl = primary && (primary.kind === 'remote' || primary.kind === 'cloud') ? String(primary.url || '') : ''

  if (!primary || !primaryUrl) {
    return { registry }
  }

  let reachable = false
  try {
    reachable = await probe(primaryUrl)
  } catch {
    reachable = false
  }
  if (reachable) {
    return { registry }
  }

  const lastUsed = entries.find(
    entry => entry.id === registry.lastUsed && entry.id !== primary.id && (entry.kind === 'remote' || entry.kind === 'cloud') && entry.url
  )

  if (!lastUsed || !(await probe(String(lastUsed.url)))) {
    return { registry }
  }

  return {
    fallbackFrom: { id: primary.id, label: String(primary.label || primary.id) },
    registry: { ...registry, primary: lastUsed.id }
  }
}
