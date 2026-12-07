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
 * stays a needsCloudLogin verdict for main's classifiers, and its message is CLOUD_SIGNIN_TAG + the
 * Webapp relay's 409 body (`cloud_signin_required`, the row's id, the portal's `reason`), so the
 * renderer reads it through the one parser both shells share, whichever side raised it.
 */
export const CLOUD_SIGNIN_REQUIRED = 'cloud_signin_required'
/** Heads main's own refusal message, and only it (remote failures are `<status>: <body>`): the
 *  renderer's `cloudSignInRefusalOf` (src/lib/browser-transport.ts) reads a refusal across IPC only
 *  from a message that begins with it, never from marker text inside a remote answer. */
export const CLOUD_SIGNIN_TAG = 'hermes-cloud-signin-required '

export type CloudSignInRequiredError = CloudLoginRequiredError & { cloudSignInRequired: true }

export function cloudSignInRequiredError(
  connectionId: string,
  reason: string,
  detail: string,
  cause?: unknown
): CloudSignInRequiredError {
  const body = { error: CLOUD_SIGNIN_REQUIRED, connection_id: connectionId, detail, reason }
  const error = cloudLoginRequiredError(`${CLOUD_SIGNIN_TAG}${JSON.stringify(body)}`, cause) as CloudSignInRequiredError
  error.cloudSignInRequired = true

  return error
}

export function isCloudSignInRequired(error: unknown): error is CloudSignInRequiredError {
  return Boolean(
    error && typeof error === 'object' && (error as { cloudSignInRequired?: unknown }).cloudSignInRequired === true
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
