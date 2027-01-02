import { appWideRouteOwner } from './connection-route-identity'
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
  decryptHeaders?: (headers: unknown) => Record<string, unknown>
}

const isCloudEntry = (registry: RemoteLaunchTargetDeps['registry'], id: string | null): boolean =>
  Boolean(id && registry?.connections?.some(row => row.id === id && row.cloudMachineId))

function buildSshTarget(
  route: {
    connectionId?: string | null
    ssh?: {
      host?: string
      user?: string
      port?: number
      keyPath?: string
      remoteHermesPath?: string
      remoteProfile?: string
    }
  },
  profile: string
): RemoteLaunchTarget | null {
  const connectionId = route.connectionId?.trim() || null
  const host = String(route.ssh?.host || '').trim()
  if (!connectionId || connectionId === 'local' || !host) {
    return null
  }
  const user = String(route.ssh?.user || '').trim()
  const remoteHost = user ? `${user}@${host}` : host
  const sshPort = route.ssh?.port && route.ssh.port !== 22 ? route.ssh.port : undefined
  const profileKey = profile.trim() || 'default'
  const remoteProfile = String(route.ssh?.remoteProfile || '').trim() || (profileKey === 'default' ? '' : profileKey)
  const parts = [
    connectionId,
    remoteHost,
    String(sshPort ?? 22),
    String(route.ssh?.keyPath || ''),
    String(route.ssh?.remoteHermesPath || ''),
    remoteProfile,
    profileKey
  ]
  return {
    authMode: 'ssh',
    baseUrl: '',
    connectionId,
    identityFingerprint: remoteLaunchIdentityFingerprint('ssh', parts),
    profile: profileKey,
    remoteHost,
    remoteKind: 'ssh',
    ...(remoteProfile ? { remoteProfile } : {}),
    ...(sshPort ? { sshPort } : {})
  }
}

/** Return a rotation-stable OAuth/Cloud identity, or '' when none exists (never hashes a rotating accessToken). */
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
    return accountId && machineId ? `cloud-machine:${accountId}:${machineId}` : ''
  }
  return ''
}

function buildHttpTarget(
  route: {
    kind: string
    url: string
    authMode?: string
    connectionId?: string | null
    org?: string
    remoteProfile?: string
    source?: string
    token?: unknown
  },
  profileKey: string,
  deps: RemoteLaunchTargetDeps
): RemoteLaunchTarget | null {
  const connectionId = route.connectionId?.trim() || null
  const baseUrl = connectionId === 'local' ? '' : deps.normalizeBaseUrl(route.url)
  if (!baseUrl) {
    return null
  }
  const remoteKind = route.kind === 'cloud' ? 'cloud' : 'url'
  const remoteProfile = String(route.remoteProfile || '').trim()
  const extra = {
    ...(remoteKind === 'cloud' || isCloudEntry(deps.registry, connectionId) ? { isCloud: true as const } : {}),
    ...(remoteProfile ? { remoteProfile } : {})
  }
  if (route.authMode === 'oauth') {
    const tokens = deps.loadNativeTokens(baseUrl)
    const loginKey = stableOauthIdentity(tokens)
    if (!tokens || !loginKey) {
      return null
    }
    const parts = [
      connectionId ?? '',
      baseUrl,
      loginKey,
      tokens.provider || '',
      tokens.userId || '',
      route.org || '',
      remoteProfile,
      profileKey
    ]
    return {
      authMode: 'oauth',
      baseUrl,
      connectionId,
      identityFingerprint: remoteLaunchIdentityFingerprint('oauth', parts),
      profile: profileKey,
      remoteKind,
      ...extra
    }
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
    identityFingerprint: remoteLaunchIdentityFingerprint('token', [
      connectionId ?? '',
      baseUrl,
      token,
      remoteProfile,
      profileKey
    ]),
    profile: profileKey,
    remoteKind,
    ...extra
  }
}

/** Resolve a secret-free descriptor for a remote primary, failing closed to `null` when identity is incomplete or rotating. */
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
    const profileKey = String(deps.profile || '').trim() || 'default'
    if (route.kind === 'ssh') {
      return buildSshTarget(route, profileKey)
    }
    // The live connection carries this id too (`withRouteOwner`); a target without it would never match it.
    const connectionId =
      route.connectionId ||
      appWideRouteOwner(deps.registry as Parameters<typeof appWideRouteOwner>[0], route, {
        headers: deps.decryptHeaders ?? (() => ({})),
        token: deps.decryptSecret
      })
    return buildHttpTarget({ ...route, connectionId }, profileKey, deps)
  } catch {
    return null
  }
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
    signInAgent: (url: string) => Promise<unknown>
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
