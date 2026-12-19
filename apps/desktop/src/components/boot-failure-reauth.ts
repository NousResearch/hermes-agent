import type { DesktopAuthProvider, DesktopConnectionConfig, DesktopConnectionKind } from '@/global'
import { deriveRemoteAuthProviderShape } from '@/lib/desktop-remote-auth'
import { shellCopy } from '@/lib/shell-copy'

import { isSshGatewayAttachErrorKind } from '../../../shared/src/ssh-gateway-attach-errors'

// Pure helpers for the boot-failure overlay's remote-reauth branch. Kept out
// of the .tsx so they can be unit-tested without a React/jsdom render (the
// jsx-dev-runtime resolution in this repo's vitest setup is flaky for
// component renders, but these are plain functions).

export interface RemoteReauth {
  url: string
  // True when every advertised provider is username/password — drives the
  // button copy ("Sign in to remote machine" vs "Sign in with <provider>"),
  // mirroring the gateway-settings page. Probe is best-effort.
  isPassword: boolean
  providerLabel: string
  // Auth-proxy sign-in opens the proxy's login page directly; no provider probe applies.
  proxy?: boolean
  // Registry connection identity carried into the proxy login/logout calls so
  // the connection keeps its own cookie partition even when the URL matches
  // more than one saved row.
  connectionId?: null | string
  label?: string
  kind?: DesktopConnectionKind
}

interface SignInCopy {
  identityProvider: string
  remoteGateway: string
  withProvider: (provider: string) => string
}

const DEFAULT_IDENTITY_PROVIDER = 'your identity provider'

const defaultSignInCopy = (): SignInCopy => ({
  identityProvider: DEFAULT_IDENTITY_PROVIDER,
  remoteGateway: shellCopy({ classic: 'Sign in to remote gateway', redesign: 'Sign in to remote machine' }),
  withProvider: provider => `Sign in with ${provider}`
})

// True when the app is pointed at a remote/cloud backend (either resolves to a
// remote URL). Any boot failure in this shape is fixable from Settings →
// Machines (edit URL / token / sign in) — the local Retry/Repair buttons target
// the bundled backend and can't help. Drives the escape-hatch emphasis.
export function isRemoteConfig(config: DesktopConnectionConfig | null | undefined): boolean {
  if (!config) {
    return false
  }

  const ssh = config as DesktopConnectionConfig & { sshHost?: string }

  return (
    ((config.mode === 'remote' || config.mode === 'cloud') && Boolean(config.remoteUrl)) ||
    ((config.mode as string) === 'ssh' && Boolean(ssh.sshHost))
  )
}

// True when a boot error is auth-shaped — the refresh token was rejected or the
// remote couldn't mint a websocket ticket. The Settings indicator can still read
// "connected" (a stale RT cookie exists), so the error text is part of the
// signal; without it a connected-but-expired session drops into the local-only
// recovery buttons for a problem only reauth can fix.
export function isRemoteReauthError(error: string | null | undefined): boolean {
  const text = String(error || '').toLowerCase()

  return (
    text.includes('remote gateway session has expired') ||
    text.includes('gateway sign-in required') ||
    text.includes('auth proxy sign-in required') ||
    text.includes('needs oauth login') ||
    text.includes('app token is invalid') ||
    (text.includes('oauth') && (text.includes('not signed in') || text.includes('sign in')))
  )
}

// Auth-proxy-specific rejection text. Kept out of `isRemoteReauthError`
// except for the exact phrase main emits, so a non-proxy OAuth gateway whose
// error mentions a corporate proxy (407/302 HTML page) keeps its old behavior.
function isProxyReauthRejection(error: string | null | undefined): boolean {
  const text = String(error || '').toLowerCase()

  return text.includes('auth proxy sign-in required') || text.includes('401:')
}

/**
 * After a healthy cold boot, main may still re-emit boot-progress errors when a
 * post-boot startHermes()/ticket mint fails (liveness reset → rebuild, wake
 * recovery, etc.). Only CONFIRMED reauth should take over the full-screen
 * recovery overlay then — transient "could not reach … WebSocket ticket"
 * blips must stay in the reconnect loop so reading/drafting is not locked out
 * for 1–3 minutes while the socket self-heals.
 */
export function shouldApplyPostBootProgressError(error: string | null | undefined): boolean {
  return isRemoteReauthError(error)
}

// The renderer's own gateway-socket failures (`api/dial-readiness.ts`, `api/client.ts`, the WebSocket
// URL mint). By then SSH, the tunnel and the remote backend are up: the dial, its readiness wait, a
// relay's 4513/4514 close (which carries the host gateway's reason) or the mint failed. They name the
// gateway, so no SSH reachability or generic SSH sentence may replace them.
const GATEWAY_SOCKET_FAILURES = [
  'hermes gateway protocol readiness',
  'hermes gateway connection closed',
  'hermes gateway is not connected',
  'hermes gateway request timed out',
  'could not connect to hermes gateway',
  'minting the gateway websocket url'
] as const

function isGatewaySocketFailure(raw: string): boolean {
  const text = raw.toLowerCase()

  return GATEWAY_SOCKET_FAILURES.some(phrase => text.includes(phrase))
}

interface SshFailureCopy {
  sshErrAuth?: string
  sshErrHostKey?: string
  sshErrNotInstalled?: string
  sshErrPlatform?: string
  sshErrTimeout?: string
  sshErrUpdateRequired?: string
  sshErrUnreachable?: string
  sshErrUnknown?: string
}

// First match wins: the more specific SSH causes come before the generic timeout/update/reach shapes.
const SSH_FAILURE_COPY: readonly [readonly string[], keyof SshFailureCopy][] = [
  [['host key'], 'sshErrHostKey'],
  [['auth'], 'sshErrAuth'],
  [['not installed', 'not found'], 'sshErrNotInstalled'],
  [['unsupported'], 'sshErrPlatform'],
  [['timed out', 'timeout'], 'sshErrTimeout'],
  [['update'], 'sshErrUpdateRequired'],
  [['unreachable', 'could not reach'], 'sshErrUnreachable']
]

export function sshFailureMessage(
  config: DesktopConnectionConfig | null | undefined,
  error: string | null | undefined,
  copy: SshFailureCopy
): string {
  const raw = String(error || '')

  if (config?.mode !== 'ssh' || isGatewaySocketFailure(raw)) {
    return raw
  }

  const text = raw.toLowerCase()
  const key = SSH_FAILURE_COPY.find(([phrases]) => phrases.some(phrase => text.includes(phrase)))?.[1] ?? 'sshErrUnknown'

  return copy[key] || raw
}

/**
 * The startup screen's headline for an SSH connection's boot failure. `errorKind` is the kind main
 * reported with the error: an SSH gateway attach failure is the gateway's own reason (and the way
 * out), shown as is, never an SSH key or reachability gloss; so is a gateway-socket failure
 * (`sshFailureMessage` keeps those raw).
 */
export function sshBootFailureHeadline(
  config: DesktopConnectionConfig | null | undefined,
  error: string | null | undefined,
  copy: Parameters<typeof sshFailureMessage>[2],
  errorKind?: null | string
): string {
  return isSshGatewayAttachErrorKind(errorKind) ? String(error || '') : sshFailureMessage(config, error, copy)
}

// True when the boot error is the app's own timeout or unreachable-gateway
// report (the renderer's "Timed out minting…" deadlines, the ticket mint's
// "Could not reach the remote Hermes gateway…"). Signing in again fixes none
// of these, so they keep the remote Retry path.
function isRemoteTransportFailure(error: string | null | undefined): boolean {
  const text = String(error || '').toLowerCase()

  return text.includes('timed out') || text.includes('timeout') || text.includes('could not reach')
}

// A remote, gated (oauth-bucket) gateway is a remote-reauth boot failure when the
// boot error is auth-shaped (connected-but-expired, see isRemoteReauthError), or
// when the session isn't connected and the failure is not a timeout/transport
// fault. Only re-establishing the remote session fixes it; the local
// Retry/Repair buttons can't. 'cloud' counts as remote (it resolves to a remote
// oauth backend), so a lapsed cloud session is the same failure.
export function isRemoteReauthFailure(
  config: DesktopConnectionConfig | null | undefined,
  error?: string | null
): boolean {
  return (
    isRemoteConfig(config) &&
    (config!.remoteAuthMode === 'oauth' || config!.remoteAuthMode === 'proxy') &&
    (isRemoteReauthError(error) ||
      (config!.remoteAuthMode === 'proxy' && isProxyReauthRejection(error)) ||
      (!config!.remoteOauthConnected && !isRemoteTransportFailure(error)))
  )
}

// Derive the password flag + display label from the probed providers. A
// gateway is treated as password-style only when EVERY advertised provider
// supports password (a mixed deployment keeps the generic OAuth copy), so the
// button copy matches the login window the user is about to see.
export function deriveProviderShape(providers: DesktopAuthProvider[] | null | undefined): {
  isPassword: boolean
  providerLabel: string
} {
  return deriveRemoteAuthProviderShape(providers)
}

// Button copy for the remote sign-in action.
export function signInLabel(reauth: RemoteReauth | null, copy: SignInCopy = defaultSignInCopy()): string {
  if (reauth?.isPassword || reauth?.proxy) {
    return copy.remoteGateway
  }

  const provider = reauth?.providerLabel === DEFAULT_IDENTITY_PROVIDER ? copy.identityProvider : reauth?.providerLabel

  return copy.withProvider(provider ?? copy.identityProvider)
}
