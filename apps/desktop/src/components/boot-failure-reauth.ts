import type { DesktopAuthProvider, DesktopConnectionConfig } from '@/global'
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
    text.includes('needs oauth login') ||
    text.includes('app token is invalid') ||
    (text.includes('oauth') && (text.includes('not signed in') || text.includes('sign in')))
  )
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

export function sshFailureMessage(
  config: DesktopConnectionConfig | null | undefined,
  error: string | null | undefined,
  copy: {
    sshErrAuth?: string
    sshErrHostKey?: string
    sshErrNotInstalled?: string
    sshErrPlatform?: string
    sshErrTimeout?: string
    sshErrUpdateRequired?: string
    sshErrUnreachable?: string
    sshErrUnknown?: string
  }
): string {
  const raw = String(error || '')

  if (config?.mode !== 'ssh') {
    return raw
  }

  const text = raw.toLowerCase()

  if (text.includes('host key')) {
    return copy.sshErrHostKey || raw
  }

  if (text.includes('auth')) {
    return copy.sshErrAuth || raw
  }

  if (text.includes('not installed') || text.includes('not found')) {
    return copy.sshErrNotInstalled || raw
  }

  if (text.includes('unsupported')) {
    return copy.sshErrPlatform || raw
  }

  if (text.includes('timed out') || text.includes('timeout')) {
    return copy.sshErrTimeout || raw
  }

  if (text.includes('update')) {
    return copy.sshErrUpdateRequired || raw
  }

  if (text.includes('unreachable') || text.includes('could not reach')) {
    return copy.sshErrUnreachable || raw
  }

  return copy.sshErrUnknown || raw
}

/**
 * The startup screen's headline for an SSH connection's boot failure. `errorKind` is the kind main
 * reported with the error: an SSH gateway attach failure is the gateway's own reason (and the way
 * out), shown as is, never an SSH key or reachability gloss.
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
    config!.remoteAuthMode === 'oauth' &&
    (isRemoteReauthError(error) || (!config!.remoteOauthConnected && !isRemoteTransportFailure(error)))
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
  if (reauth?.isPassword) {
    return copy.remoteGateway
  }

  const provider = reauth?.providerLabel === DEFAULT_IDENTITY_PROVIDER ? copy.identityProvider : reauth?.providerLabel

  return copy.withProvider(provider ?? copy.identityProvider)
}
