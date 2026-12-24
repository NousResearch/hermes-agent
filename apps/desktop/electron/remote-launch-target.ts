import { resolveDesktopRemoteRoute } from './desktop-remote-route'
import { remoteLaunchIdentityFingerprint, type RemoteLaunchTarget } from './feature-flags'
import type { NativeTokenSet } from './native-oauth'

export interface RemoteLaunchTargetDeps {
  profile: string
  config: unknown
  registry: { connections?: Array<{ id?: string; cloudMachineId?: unknown }> } | null | undefined
  env: { token?: string; url?: string }
  normalizeBaseUrl: (url: string) => string
  loadNativeTokens: (baseUrl: string) => NativeTokenSet | null | undefined
  decryptSecret: (value: unknown) => string | null | undefined
}

function isCloudRegistryEntry(registry: RemoteLaunchTargetDeps['registry'], connectionId: string | null): boolean {
  return Boolean(connectionId && registry?.connections?.some(row => row.id === connectionId && row.cloudMachineId))
}

function buildSshLaunchTarget(
  route: {
    connectionId?: string | null
    ssh?: { host?: string; user?: string; port?: number; keyPath?: string; remoteHermesPath?: string; remoteProfile?: string }
  },
  profile: string
): RemoteLaunchTarget | null {
  const connectionId = route.connectionId || null
  const host = String(route.ssh?.host || '').trim()

  // Legacy non-registry SSH scopes rotate with their loopback tunnel port, so only registry SSH
  // entries have a stable launch-time machine key across relaunches.
  if (!connectionId || !host) {
    return null
  }

  const user = String(route.ssh?.user || '').trim()
  const remoteHost = user ? `${user}@${host}` : host
  const sshPort = route.ssh?.port && route.ssh.port !== 22 ? route.ssh.port : undefined
  const profileKey = String(profile || '').trim() || 'default'
  const effectiveRemoteProfile = String(route.ssh?.remoteProfile || '').trim() || (profileKey === 'default' ? '' : profileKey)

  return {
    authMode: 'ssh',
    baseUrl: '',
    connectionId,
    identityFingerprint: remoteLaunchIdentityFingerprint('ssh', [
      connectionId,
      remoteHost,
      String(sshPort ?? 22),
      String(route.ssh?.keyPath || ''),
      String(route.ssh?.remoteHermesPath || ''),
      effectiveRemoteProfile
    ]),
    profile,
    remoteHost,
    remoteKind: 'ssh',
    ...(sshPort ? { sshPort } : {})
  }
}

/** Return a rotation-stable identity for OAuth/Cloud tokens, or '' when none exists (never hash the rotating accessToken). */
function stableOauthIdentity(tokens: NativeTokenSet | null | undefined): string {
  if (!tokens) {
    return ''
  }

  if (tokens.loginId) {
    return `login:${tokens.loginId}`
  }

  if (tokens.legacyKey) {
    return `legacy:${tokens.legacyKey}`
  }

  if (tokens.machinePassSource && tokens.machinePassSource !== 'portal') {
    const { accountId, machineId } = tokens.machinePassSource

    if (accountId && machineId) {
      return `cloud-machine:${accountId}:${machineId}`
    }
  }

  return ''
}

function buildOauthLaunchTarget(
  route: { connectionId?: string | null; org?: string | null },
  baseUrl: string,
  remoteKind: 'cloud' | 'url',
  isCloud: boolean,
  profile: string,
  loadNativeTokens: RemoteLaunchTargetDeps['loadNativeTokens']
): RemoteLaunchTarget | null {
  const tokens = loadNativeTokens(baseUrl)
  const loginKey = stableOauthIdentity(tokens)

  if (!tokens || !loginKey) {
    return null
  }

  return {
    authMode: 'oauth',
    baseUrl,
    connectionId: route.connectionId || null,
    identityFingerprint: remoteLaunchIdentityFingerprint('oauth', [
      baseUrl,
      loginKey,
      tokens.provider || '',
      tokens.userId || '',
      route.org || ''
    ]),
    ...(isCloud ? { isCloud: true } : {}),
    profile,
    remoteKind
  }
}

/** Resolve a secret-free launch descriptor for a remote primary, failing closed to `null` on missing credentials or invalid routes. */
export function resolveRemoteLaunchTarget(deps: RemoteLaunchTargetDeps): RemoteLaunchTarget | null {
  try {
    const route = resolveDesktopRemoteRoute({
      config: deps.config as Parameters<typeof resolveDesktopRemoteRoute>[0]['config'],
      env: deps.env,
      profile: deps.profile,
      registry: deps.registry as Parameters<typeof resolveDesktopRemoteRoute>[0]['registry']
    })

    if (!route) {
      return null
    }

    if (route.kind === 'ssh') {
      return buildSshLaunchTarget(route, deps.profile)
    }

    const baseUrl = deps.normalizeBaseUrl(route.url)
    const connectionId = route.connectionId || null
    const remoteKind = route.kind === 'cloud' ? 'cloud' : 'url'
    const isCloud = remoteKind === 'cloud' || isCloudRegistryEntry(deps.registry, connectionId)

    if (route.authMode === 'oauth') {
      return buildOauthLaunchTarget(route, baseUrl, remoteKind, isCloud, deps.profile, deps.loadNativeTokens)
    }

    const token =
      route.source === 'env' ? (typeof route.token === 'string' ? route.token : null) : deps.decryptSecret(route.token)

    if (!token) {
      return null
    }

    return {
      authMode: 'token',
      baseUrl,
      connectionId,
      identityFingerprint: remoteLaunchIdentityFingerprint('token', [baseUrl, token]),
      ...(isCloud ? { isCloud: true } : {}),
      profile: deps.profile,
      remoteKind
    }
  } catch {
    return null
  }
}



let initialRemoteReadinessSkipUsed = false

/** Allow skipping the serial `/api/health` probe once per launch for direct static-token URL remotes whose WebSocket answers directly. */
export function takeInitialRemoteReadinessSkip(
  remote: { authMode?: string | null; token?: string | null; remoteKind?: string | null; ssh?: unknown; baseUrl: string },
  isCloudUrl: (url: string) => boolean
): boolean {
  if (initialRemoteReadinessSkipUsed) {
    return false
  }

  initialRemoteReadinessSkipUsed = true

  return Boolean(
    (!remote.authMode || remote.authMode === 'token') &&
      remote.token &&
      remote.remoteKind !== 'ssh' &&
      remote.remoteKind !== 'cloud' &&
      !remote.ssh &&
      !isCloudUrl(remote.baseUrl)
  )
}

/** Boot-time readiness for a remote connection, running one silent Cloud per-agent sign-in retry when the portal session is live. */
export async function waitForRemoteBackendWithCloudCascade<
  TRemote extends { baseUrl: string; token?: string | null; authMode?: string | null; headers?: Record<string, string> }
>(
  remote: TRemote,
  deps: {
    waitForHermes: (
      baseUrl: string,
      token: string | null | undefined,
      signal: AbortSignal | undefined,
      authMode: string | null | undefined,
      headers?: Record<string, string>
    ) => Promise<void>
    shouldCascade: (remote: TRemote, error: unknown) => boolean
    hasLivePortalSession: () => boolean
    signInAgent: (baseUrl: string) => Promise<unknown>
    log: (line: string) => void
    errorMessage: (error: unknown) => string
  },
  signal?: AbortSignal
): Promise<void> {
  try {
    await deps.waitForHermes(remote.baseUrl, remote.token, signal, remote.authMode, remote.headers)
  } catch (error) {
    if (signal?.aborted || !deps.shouldCascade(remote, error) || !deps.hasLivePortalSession()) {
      throw error
    }

    deps.log('[cloud] boot: agent bearer rejected but portal session is live, running silent sign-in')

    try {
      await deps.signInAgent(remote.baseUrl)
    } catch (cascadeError) {
      deps.log(`[cloud] boot: silent sign-in did not complete: ${deps.errorMessage(cascadeError)}`)
      throw error
    }

    await deps.waitForHermes(remote.baseUrl, remote.token, signal, remote.authMode, remote.headers)
  }
}
