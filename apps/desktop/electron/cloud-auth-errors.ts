import {
  type CloudSignInIpcFacts,
  type CloudSignInIpcSentinel,
  cloudSignInIpcSentinel,
  type HermesIpcResult,
  ipcGatewayReauth,
  ipcNotFound,
  ipcOk
} from '../../shared/src/cloud-signin-ipc'

import { isExpectedApiNotFound } from './api-expected-404'
import { isReauthRequiredError } from './backend-health'
import { TransferDestinationMismatch } from './transfer-destination'

/**
 * The two Hermes Cloud auth verdicts every cloud surface must agree on:
 *
 *   - needsCloudLogin: there is no usable desktop session with the portal;
 *     the user has to sign in again in the browser.
 *   - cloudAgentAccessLost: the portal session is fine, but it will not mint
 *     a token for THIS agent (§5 invalid_target / a persisting invalid_grant)
 *     — the user lost access; retrying cannot help.
 *
 * Both are tagged Errors so discovery, per-agent sign-in and the background
 * re-exchange classify them the same way (and never loop on them).
 */

// The user-facing copy is shell-worded (shell-wording.ts: Gateway vs Machines);
// these leading sentences are shared by both shells, so they discriminate the
// verdict across the IPC boundary whichever wording main built.
const CLOUD_NOT_SIGNED_IN_LEAD = 'You are not signed in to Hermes Cloud.'
const CLOUD_SESSION_EXPIRED_LEAD = 'Your Hermes Cloud session has expired.'

export const CLOUD_AGENT_ACCESS_LOST_MESSAGE =
  'You no longer have access to this Hermes Cloud agent. Ask an organization admin for access, or sign in to Hermes Cloud again and choose another agent.'

/**
 * §5 is rate limited per desktop session (429 `slow_down` + Retry-After).
 * A rate-limited exchange is transient: never an auth verdict, never retried
 * in a tight loop.
 */
export const CLOUD_EXCHANGE_RATE_LIMITED_MESSAGE = (retryAfterSeconds: number) =>
  `Hermes Cloud is rate-limiting agent sign-ins. Try again in ${Math.max(1, Math.ceil(retryAfterSeconds))} seconds.`

/**
 * Portal discovery could not confirm which agent a dashboard URL belongs to
 * (network / portal failure). Transient: never a sign-out or access-lost
 * verdict, and nothing is exchanged from an unconfirmed binding meanwhile.
 */
export const CLOUD_DISCOVERY_UNAVAILABLE_MESSAGE =
  'Could not reach Hermes Cloud to confirm this agent. Try again in a moment.'

export type CloudLoginRequiredError = Error & { needsCloudLogin: true; cause?: unknown }
export type CloudAgentAccessLostError = Error & { cloudAgentAccessLost: true; cause?: unknown }

export function cloudLoginRequiredError(message: string, cause?: unknown): CloudLoginRequiredError {
  const error = new Error(message) as CloudLoginRequiredError
  error.needsCloudLogin = true

  if (cause !== undefined) {
    error.cause = cause
  }

  return error
}

/**
 * The local gateway will not mint a Cloud machine's pass for this Hermes's Nous login (a login made
 * before the Cloud consent, an expired one, one without a team): only a new Nous sign-in helps. It
 * stays a needsCloudLogin verdict for main's classifiers and carries its facts (`cloudSignIn`: the
 * row's id, the portal's `reason`); IPC handlers resolve it as the structured sentinel
 * (`withCloudSignInSentinel`), so the renderer never reads a refusal from message text.
 */
export const CLOUD_SIGNIN_REQUIRED = 'cloud_signin_required'

export type CloudSignInRequiredError = CloudLoginRequiredError & {
  cloudSignIn: CloudSignInIpcFacts
  cloudSignInRequired: true
}

export function cloudSignInRequiredError(
  connectionId: string,
  reason: string,
  detail: string,
  cause?: unknown
): CloudSignInRequiredError {
  const body = { error: CLOUD_SIGNIN_REQUIRED, connection_id: connectionId, detail, reason }
  const error = cloudLoginRequiredError(`409: ${JSON.stringify(body)}`, cause) as CloudSignInRequiredError
  error.cloudSignInRequired = true
  error.cloudSignIn = { connectionId, detail, reason }

  return error
}

/** What an IPC handler resolves with for a refused Nous login (preload turns it back into the
 *  structured rejection, `apps/shared/src/cloud-signin-ipc.ts`); null for any other failure. */
export function cloudSignInIpcSentinelOf(error: unknown): CloudSignInIpcSentinel | null {
  return isCloudSignInRequired(error) ? cloudSignInIpcSentinel(error.cloudSignIn) : null
}

export function isCloudSignInRequired(error: unknown): error is CloudSignInRequiredError {
  return Boolean(
    error && typeof error === 'object' && (error as { cloudSignInRequired?: unknown }).cloudSignInRequired === true
  )
}

/** A Cloud machine its listing names stopped or failed: no dial wakes it, so it is reported as itself. */
export type CloudMachineNotRunningError = Error & { cloudMachineNotRunning: true }

export function cloudMachineNotRunningError(status: string): CloudMachineNotRunningError {
  const error = new Error(
    `This Hermes Cloud machine is ${status.toLowerCase()}. Start it in Hermes Cloud, then try again.`
  ) as CloudMachineNotRunningError
  error.cloudMachineNotRunning = true

  return error
}

export function isCloudMachineNotRunning(error: unknown): error is CloudMachineNotRunningError {
  return Boolean(
    error &&
    typeof error === 'object' &&
    (error as { cloudMachineNotRunning?: unknown }).cloudMachineNotRunning === true
  )
}

export function cloudAgentAccessLostError(cause?: unknown): CloudAgentAccessLostError {
  const error = new Error(CLOUD_AGENT_ACCESS_LOST_MESSAGE) as CloudAgentAccessLostError
  error.cloudAgentAccessLost = true

  if (cause !== undefined) {
    error.cause = cause
  }

  return error
}

export type CloudExchangeRateLimitedError = Error & {
  cloudRateLimited: true
  statusCode: 429
  retryAfterSeconds: number
  cause?: unknown
}

export function cloudExchangeRateLimitedError(
  retryAfterSeconds: number,
  cause?: unknown
): CloudExchangeRateLimitedError {
  const error = new Error(CLOUD_EXCHANGE_RATE_LIMITED_MESSAGE(retryAfterSeconds)) as CloudExchangeRateLimitedError
  error.cloudRateLimited = true
  // Same shape as an HTTP 429 so status-based classifiers agree.
  error.statusCode = 429
  error.retryAfterSeconds = retryAfterSeconds

  if (cause !== undefined) {
    error.cause = cause
  }

  return error
}

/** A 429 (portal §5 rate limit, or our own backoff gate). Transient, never auth loss. */
export function isCloudRateLimited(error: unknown): boolean {
  if (!error || typeof error !== 'object') {
    return false
  }

  const tagged = error as { cloudRateLimited?: unknown; statusCode?: unknown }

  return tagged.cloudRateLimited === true || Number(tagged.statusCode) === 429
}

export function isCloudLoginRequired(error: unknown): boolean {
  return Boolean(
    error && typeof error === 'object' && (error as { needsCloudLogin?: unknown }).needsCloudLogin === true
  )
}

/**
 * Renderer-side check. Electron's ipcRenderer.invoke rejects with a plain
 * Error whose message wraps the main-process message and drops custom
 * properties, so the stable needsCloudLogin messages are the cross-process
 * discriminator (same approach as the pool slot-timeout phrase).
 */
export function isCloudLoginRequiredErrorLike(error: unknown): boolean {
  if (isCloudLoginRequired(error)) {
    return true
  }

  const message = error instanceof Error ? error.message : typeof error === 'string' ? error : ''

  return message.includes(CLOUD_NOT_SIGNED_IN_LEAD) || message.includes(CLOUD_SESSION_EXPIRED_LEAD)
}

export function isCloudAgentAccessLost(error: unknown): boolean {
  return Boolean(
    error && typeof error === 'object' && (error as { cloudAgentAccessLost?: unknown }).cloudAgentAccessLost === true
  )
}

export type CloudDiscoveryUnavailableError = Error & { cloudDiscoveryUnavailable: true; cause?: unknown }

export function cloudDiscoveryUnavailableError(cause?: unknown): CloudDiscoveryUnavailableError {
  const error = new Error(CLOUD_DISCOVERY_UNAVAILABLE_MESSAGE) as CloudDiscoveryUnavailableError
  error.cloudDiscoveryUnavailable = true

  if (cause !== undefined) {
    error.cause = cause
  }

  return error
}

export function isCloudDiscoveryUnavailable(error: unknown): boolean {
  return Boolean(
    error &&
    typeof error === 'object' &&
    (error as { cloudDiscoveryUnavailable?: unknown }).cloudDiscoveryUnavailable === true
  )
}

/** An IPC handler whose every answer is main's envelope (apps/shared/src/cloud-signin-ipc.ts): its
 *  result as `ok`, a refused Nous login as the sentinel, an expected 404 as `not-found`. Preload
 *  reads only the variant, so remote data inside `ok` is never mistaken for either. *gatewayReauth*
 *  says which calls answer an expired gateway session as `gateway-reauth`: the connection lookups, and on
 *  the REST channel only the chat-history read, whose reader knows the shape. Every other REST caller
 *  prints `error.message`, so it stays an ordinary rejection there. */
export function withCloudSignInSentinel<A extends unknown[], R>(
  handler: (...args: A) => Promise<R>,
  { gatewayReauth = () => true }: { gatewayReauth?: (...args: A) => boolean } = {}
): (...args: A) => Promise<HermesIpcResult<R>> {
  return async (...args: A) => {
    try {
      return ipcOk(await handler(...args))
    } catch (error) {
      if (error instanceof TransferDestinationMismatch) {
        return { hermesIpc: 'transfer-target-changed' }
      }
      const sentinel = cloudSignInIpcSentinelOf(error)

      if (sentinel) {
        return sentinel
      }

      if (isExpectedApiNotFound(error)) {
        return ipcNotFound(error.message)
      }

      // The gateway rejected the OAuth session (resolveRemoteOauthTicket's 401/403): the flag is an
      // Error property the invoke would drop, so it rides the envelope instead.
      if (gatewayReauth(...args) && error instanceof Error && isReauthRequiredError(error)) {
        return ipcGatewayReauth(error.message)
      }

      throw error
    }
  }
}

/** Whether a REST request reads a single chat or its history (`getSession`, `getSessionMessages`). */
export function isTranscriptRead(request: { method?: string; path?: string } | null | undefined): boolean {
  if ((request?.method || 'GET') !== 'GET') {
    return false
  }

  const match = /^\/api\/sessions\/([^/?]+)(?:\/messages)?(?:\?|$)/.exec(request?.path || '')

  return Boolean(match && match[1] !== 'search')
}

/** A boot failure only a new sign-in ends: the gateway's own re-auth (*isReauth*), or a Cloud
 *  machine's refused Nous login. Neither is retried by the boot loop. */
export function needsNewSignIn(error: unknown, isReauth: (error: unknown) => boolean): boolean {
  return isReauth(error) || isCloudSignInRequired(error)
}
