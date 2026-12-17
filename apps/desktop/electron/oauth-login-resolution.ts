/**
 * Pure resolution of the connection identity and auth shape an `oauth-login`
 * (or `oauth-logout`) IPC call targets. Kept electron-free for unit tests.
 *
 * A registry editor signs a draft in BEFORE it is saved: its draft identity
 * (`label`/`kind` present) mints the same connection id Save will reuse, even
 * when a saved entry shares the URL/authMode. Legacy single-arg callers (boot
 * overlay, Settings) name no draft and resolve the matching saved entry.
 */

import { modeIsRemoteLike, normAuthMode, sameRemoteBaseUrl } from './connection-config'
import { connectionIdForPendingLogin } from './connection-registry'

export interface OauthLoginIdentityOptions {
  authMode?: unknown
  connectionId?: unknown
  kind?: unknown
  label?: unknown
}

export interface OauthLoginResolutionInput {
  baseUrl: string
  config: any
  opts?: OauthLoginIdentityOptions | null
  registry: any
}

export interface ResolvedOauthSessionTarget {
  loginAuthMode: 'oauth' | 'proxy' | 'token'
  loginConnectionId: string
  pendingAuthMode: string
  pendingKind: string
  requestedAuthMode: 'oauth' | 'proxy' | 'token' | null
  savedConnectionId: string | null
}

function requestedAuthModeOf(opts: OauthLoginIdentityOptions | null | undefined): 'oauth' | 'proxy' | 'token' | null {
  const mode = opts?.authMode

  return mode === 'oauth' || mode === 'proxy' || mode === 'token' ? normAuthMode(mode) : null
}

function hasDraftIdentity(opts: OauthLoginIdentityOptions | null | undefined): boolean {
  if (!opts) {
    return false
  }

  return typeof opts.label === 'string' || (typeof opts.kind === 'string' && opts.kind !== '')
}

function resolveConfigRemote(baseUrl: string, config: any, requestedAuthMode: string | null): any {
  if (!modeIsRemoteLike(config?.mode) || !sameRemoteBaseUrl(config?.remote?.url, baseUrl)) {
    return null
  }

  return !requestedAuthMode || normAuthMode(config.remote?.authMode) === requestedAuthMode ? config.remote : null
}

function findSavedForLogin(registry: any, baseUrl: string, preferredAuthMode: string | null): any {
  const connections = Array.isArray(registry?.connections) ? registry.connections : []

  return (
    connections.find(
      (entry: any) =>
        entry &&
        (entry.kind === 'remote' || entry.kind === 'cloud') &&
        sameRemoteBaseUrl(entry.url, baseUrl) &&
        (!preferredAuthMode || normAuthMode(entry.authMode) === preferredAuthMode)
    ) || null
  )
}

function resolveConnectionId(
  explicitId: string | null,
  opts: OauthLoginIdentityOptions | null | undefined,
  draft: boolean,
  savedId: string | null,
  registry: any
): string {
  if (explicitId) {
    return explicitId
  }

  if (!draft) {
    return savedId || ''
  }

  try {
    return connectionIdForPendingLogin({
      connectionId: explicitId,
      label: typeof opts?.label === 'string' ? opts.label : '',
      registry
    })
  } catch {
    return ''
  }
}

function resolveFallbackKind(savedForLogin: any, config: any, configRemote: any): string {
  if (savedForLogin?.kind) {
    return String(savedForLogin.kind)
  }

  if (config?.mode === 'cloud') {
    return 'cloud'
  }

  return configRemote ? 'remote' : ''
}

function explicitKindOf(opts: OauthLoginIdentityOptions | null | undefined): string {
  return typeof opts?.kind === 'string' ? opts.kind : ''
}

function explicitAuthModeOf(opts: OauthLoginIdentityOptions | null | undefined): string {
  return typeof opts?.authMode === 'string' && opts.authMode ? normAuthMode(opts.authMode) : ''
}

function resolveAuthPreference(
  baseUrl: string,
  config: any,
  requestedAuthMode: 'oauth' | 'proxy' | 'token' | null
): { configRemote: any; preferredAuthMode: 'oauth' | 'proxy' | 'token' | null } {
  const configRemote = resolveConfigRemote(baseUrl, config, requestedAuthMode)

  return {
    configRemote,
    preferredAuthMode: requestedAuthMode || (configRemote ? normAuthMode(configRemote.authMode) : null)
  }
}

function resolveLoginIdentity(
  opts: OauthLoginIdentityOptions | null | undefined,
  registry: any,
  savedForLogin: any
): {
  draft: boolean
  explicitAuthMode: string
  explicitKind: string
  loginConnectionId: string
  useConfigShape: boolean
  useSavedShape: boolean
} {
  const explicitId =
    typeof opts?.connectionId === 'string' && opts.connectionId.trim() ? opts.connectionId.trim() : null
  const draft = hasDraftIdentity(opts)
  const savedId = typeof savedForLogin?.id === 'string' && savedForLogin.id ? savedForLogin.id : null
  const loginConnectionId = resolveConnectionId(explicitId, opts, draft, savedId, registry)
  const sameSaved = Boolean(savedForLogin && loginConnectionId && loginConnectionId === savedId)

  return {
    draft,
    explicitAuthMode: explicitAuthModeOf(opts),
    explicitKind: explicitKindOf(opts),
    loginConnectionId,
    useConfigShape: !draft || sameSaved,
    useSavedShape: Boolean(savedForLogin) && (!draft || sameSaved)
  }
}

function resolvePendingKind(explicitKind: string, savedForLogin: any, config: any, configRemote: any): string {
  if (explicitKind) {
    return explicitKind
  }

  return savedForLogin || configRemote ? resolveFallbackKind(savedForLogin, config, configRemote) : ''
}

function resolvePendingAuthMode(
  explicitAuthMode: string,
  useSavedShape: boolean,
  savedForLogin: any,
  configRemote: any
): string {
  if (explicitAuthMode) {
    return explicitAuthMode
  }

  if (useSavedShape && savedForLogin?.authMode) {
    return String(savedForLogin.authMode)
  }

  return configRemote ? normAuthMode(configRemote.authMode) : ''
}

export function resolveOauthLoginTarget(input: OauthLoginResolutionInput): ResolvedOauthSessionTarget {
  const { baseUrl, config, opts, registry } = input
  const requestedAuthMode = requestedAuthModeOf(opts)
  const { configRemote, preferredAuthMode } = resolveAuthPreference(baseUrl, config, requestedAuthMode)
  const savedForLogin = findSavedForLogin(registry, baseUrl, preferredAuthMode)
  const loginAuthMode = preferredAuthMode || normAuthMode(savedForLogin?.authMode)
  const identity = resolveLoginIdentity(opts, registry, savedForLogin)
  const savedShape = identity.useSavedShape || !identity.draft ? savedForLogin : null
  const configShape = identity.useConfigShape || !identity.draft ? configRemote : null

  return {
    loginAuthMode,
    loginConnectionId: identity.loginConnectionId,
    pendingAuthMode: resolvePendingAuthMode(identity.explicitAuthMode, identity.useSavedShape, savedForLogin, configShape),
    pendingKind: resolvePendingKind(identity.explicitKind, savedShape, config, configShape),
    requestedAuthMode,
    savedConnectionId: typeof savedForLogin?.id === 'string' && savedForLogin.id ? savedForLogin.id : null
  }
}

/** The cookie-partition identity matching what login resolved for this sign-in/sign-out. */
export function oauthTargetIdentity(target: ResolvedOauthSessionTarget): {
  connectionId?: string
  pendingAuthMode?: string
  pendingKind?: string
} {
  return {
    ...(target.loginConnectionId ? { connectionId: target.loginConnectionId } : {}),
    ...(target.pendingAuthMode ? { pendingAuthMode: target.pendingAuthMode } : {}),
    ...(target.pendingKind ? { pendingKind: target.pendingKind } : {})
  }
}

/** The IPC result for a closed proxy login window: preserves the draft id, never connected. */
export function proxyLoginCancelledResult(baseUrl: string, target: ResolvedOauthSessionTarget) {
  return {
    baseUrl,
    cancelled: true,
    connected: false,
    ...(target.loginConnectionId ? { connectionId: target.loginConnectionId } : {}),
    ok: false
  }
}
