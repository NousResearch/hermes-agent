import { isAuthRejectionError } from './backend-health'
import type { GatewayEndpoint } from './gateway-endpoint'
import { isLightVariant } from './install-stamp'

interface ResolvedPrimaryRemote {
  authMode?: 'native' | 'oauth' | 'token'
  baseUrl: string
  connectionId?: string
  /** An SSH connection attached to the host's own gateway (ssh-gateway-attach.ts): its REST and
   *  socket grants are minted per request, so the descriptor must keep the endpoint. */
  gatewayEndpoint?: GatewayEndpoint
  headers?: Record<string, string>
  /** A desktop plugin's launcher on this computer serves this profile's backend. */
  launcher?: { plugin: string }
  remoteHermesVersion?: string
  remoteHost?: string
  remoteKind?: 'cloud' | 'ssh' | 'url'
  source?: string
  ssh?: {
    effectiveConfigFingerprint?: string
    host?: string
    keyPath?: string
    port?: number
    remoteHermesPath?: string
    remoteProfile?: string
    user?: string
  }
  token: unknown
  wsUrl: string
}

/**
 * Build the renderer-facing primary remote descriptor without dropping route
 * identity. Tests cross this same seam, so adding a field to the resolved
 * remote cannot silently disappear during primary startup.
 */
export function createPrimaryRemoteConnection<State extends object>(
  remote: ResolvedPrimaryRemote,
  logs: string[],
  windowState: State
) {
  return {
    baseUrl: remote.baseUrl,
    mode: 'remote' as const,
    source: remote.source,
    authMode: remote.authMode || 'token',
    remoteHost: remote.remoteHost,
    remoteKind: remote.remoteKind,
    remoteHermesVersion: remote.remoteHermesVersion,
    ...(remote.connectionId ? { connectionId: remote.connectionId } : {}),
    ...(remote.launcher ? { launcher: remote.launcher } : {}),
    ...(remote.ssh ? { ssh: remote.ssh } : {}),
    ...(remote.gatewayEndpoint ? { gatewayEndpoint: remote.gatewayEndpoint } : {}),
    // fetchJsonForBackend reads descriptor.headers for every REST call; the
    // WebSocket header store is keyed by exact URL and cannot stand in for it.
    headers: remote.headers,
    token: remote.token,
    wsUrl: remote.wsUrl,
    logs,
    ...windowState
  }
}

interface PrimaryRemoteStartupOptions<State extends object> {
  profile: string
  restoreRememberedProfile: () => boolean
  /** The profile this connection itself last ran, mirrored from the renderer. */
  connectionProfile?: (connectionId: string | undefined) => null | string | undefined
  signal?: AbortSignal
  assertCurrentAttempt: () => void
  advanceBootProgress: (phase: string, message: string, progress: number) => Promise<void>
  waitForRemote: (remote: ResolvedPrimaryRemote) => Promise<void>
  /** Skip the serial `/api/health` readiness probe on initial direct static-token URL dials where the WebSocket answers directly. */
  skipReadinessProbe?: boolean
  readProfiles: (remote: ResolvedPrimaryRemote) => Promise<unknown>
  /** `/api/status`, for the gateway's served set; absent or failed reads as unknown. */
  readStatus?: (remote: ResolvedPrimaryRemote) => Promise<unknown>
  onProfileRestored: (profile: string) => void
  updateBootProgress: (update: {
    phase: string
    message: string
    progress: number
    running: boolean
    error: null
  }) => void
  logs: () => string[]
  windowState: () => State
}

/**
 * The served profile a primary should boot as when the inherited one is not
 * served: null keeps `active`. Same ladder and served predicate as the
 * renderer's startupProfileForConnection, so main and the window land on one
 * profile.
 */
export function servedStartupProfile(
  active: string,
  remembered: null | string | undefined,
  profiles: Array<{ name: string }>,
  served: null | ReadonlySet<string> = null
): null | string {
  const names = profiles.map(profile => profile.name).filter(name => served === null || served.has(name))
  const servable = new Set(names)

  if (servable.has(active)) {
    return null
  }

  if (remembered && servable.has(remembered)) {
    return remembered
  }

  return servable.has('default') ? 'default' : (names[0] ?? null)
}

/**
 * The profiles this gateway serves, from `/api/status`: `/api/profiles` lists
 * every INSTALLED profile, parked and standalone ones included, while a
 * gateway-hosted listener refuses those with `profile_mismatch`.
 * `gateway_shared_with` is the multiplexer's served set, its launch profile
 * included. [] (a single-profile gateway, serving only the profile it was
 * launched as) and null (no gateway running, an older backend, a failed read)
 * are unknown, and every installed profile counts as served, as before the set
 * was read.
 */
export function servedProfileSet(status: unknown): null | Set<string> {
  const shared = (status as { gateway_shared_with?: unknown } | null)?.gateway_shared_with

  if (!Array.isArray(shared)) {
    return null
  }

  const names = shared.filter((name): name is string => typeof name === 'string' && Boolean(name.trim()))

  // [] is a single-profile gateway serving only the profile it was launched as,
  // which the list does not name: unknown here, not `default`.
  return names.length ? new Set(names) : null
}

/** A complete profile listing, or null: a failed or partial read proves nothing. */
function installedProfiles(listing: unknown): Array<{ name: string }> | null {
  const profiles = (listing as { profiles?: unknown } | null)?.profiles

  if (!Array.isArray(profiles) || profiles.length === 0) {
    return null
  }

  return profiles.every(profile => typeof profile?.name === 'string' && profile.name.trim())
    ? (profiles as Array<{ name: string }>)
    : null
}

/** Resolve a stale last-used profile against the gateway we actually connected to. */
export async function connectPrimaryRemote<State extends object>(
  remote: ResolvedPrimaryRemote,
  options: PrimaryRemoteStartupOptions<State>
) {
  options.signal?.throwIfAborted()
  options.assertCurrentAttempt()
  await options.advanceBootProgress('backend.remote', `Connecting to remote Hermes backend at ${remote.baseUrl}`, 24)

  if (!options.skipReadinessProbe) {
    await options.waitForRemote(remote)
  }

  options.signal?.throwIfAborted()
  options.assertCurrentAttempt()

  let restoredProfile: string | undefined

  // Explicit routes and per-profile remote aliases are intent, not stale
  // workspace memory. A failed/unsupported listing is not proof of deletion.
  const restore =
    options.restoreRememberedProfile() &&
    options.profile !== 'default' &&
    ['settings', 'env', 'registry'].includes(remote.source || '') &&
    !remote.ssh?.remoteProfile

  // Health and status may both be public. On Light, surface rejection of a
  // saved bearer before the renderer can enter its first-run loading state.
  const verifyToken = isLightVariant() && (remote.authMode ?? 'token') === 'token' && Boolean(remote.token)

  if (restore || verifyToken) {
    const [listing, status] = await Promise.all([
      options.readProfiles(remote).catch(error => {
        if (verifyToken && isAuthRejectionError(error)) {
          throw Object.assign(new Error('The remote Hermes gateway rejected access. Check the session token and permissions.'), {
            isReauthRequired: true
          })
        }

        return null
      }),
      restore ? options.readStatus?.(remote).catch(() => null) : null
    ])

    options.signal?.throwIfAborted()
    options.assertCurrentAttempt()
    const profiles = restore ? installedProfiles(listing) : null

    const target =
      profiles &&
      servedStartupProfile(
        options.profile,
        options.connectionProfile?.(remote.connectionId),
        profiles,
        servedProfileSet(status)
      )

    if (target && options.restoreRememberedProfile()) {
      restoredProfile = target
      options.onProfileRestored(restoredProfile)
    }
  }

  options.updateBootProgress({
    phase: 'backend.ready',
    message: 'Remote Hermes backend is ready',
    progress: 94,
    running: true,
    error: null
  })

  return {
    ...createPrimaryRemoteConnection(remote, options.logs(), options.windowState()),
    ...(restoredProfile ? { profile: restoredProfile } : {})
  }
}
