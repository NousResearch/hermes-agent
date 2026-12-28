import { AsyncLocalStorage } from 'node:async_hooks'

import { CLOUD_WAKE_TIMEOUT_MS } from '../../shared/src/desktop-wait-budgets'
import { isGatewayTicketDnsError } from '../../shared/src/gateway-failure'
import { reconnectBackoffDelayMs } from '../../shared/src/reconnect-backoff'

import { readJsonErrorBody, readStatusCode } from './api-transport'
import { isCloudRateLimited, isCloudSignInRequired } from './cloud-auth-errors'
import { isGatewayAuthRejection, withTransientRetries } from './connection-config'
import { type NativeAccessTokenOptions, NativeAuthChangedError } from './native-access-token'
import { shouldRotateNativeTokenAfterRejection } from './native-auth-decisions'

export interface OauthRestRequestDeps<T> {
  ensureNativeAccessToken: (baseUrl: string, options?: NativeAccessTokenOptions) => Promise<string | null>
  requestWithBearer: (accessToken: string) => Promise<T>
  requestWithCookie: () => Promise<T>
}

async function cookieFallback<T>(request: () => Promise<T>, nativeError: unknown): Promise<T> {
  // An old request must not cross into a newly selected identity's cookie jar, and a Cloud
  // machine's refused Nous login has no cookie session to fall back to.
  if (nativeError instanceof NativeAuthChangedError || isCloudSignInRequired(nativeError)) {
    throw nativeError
  }

  try {
    return await request()
  } catch (cookieError) {
    if (isGatewayAuthRejection(cookieError)) {
      throw nativeError
    }

    throw cookieError
  }
}

/** A confirmed bearer 401 is an app-token failure, not a server OAuth session. */
function markStaleAppToken(error: unknown): void {
  if (error && typeof error === 'object') {
    ;(error as { appTokenRejected?: boolean }).appTokenRejected = true
  }
}

/**
 * Native-first OAuth selection for REST, readiness, downloads and media.
 * Cookie coexistence can recover a failed refresh, but an empty cookie jar
 * cannot turn that transport failure into a terminal sign-in verdict.
 * Never replay a submitted request: it may be a non-idempotent mutation.
 */
export async function requestWithOauthFallback<T>(baseUrl: string, deps: OauthRestRequestDeps<T>): Promise<T> {
  let nativeAccessToken: string | null

  try {
    nativeAccessToken = await deps.ensureNativeAccessToken(baseUrl)
  } catch (error) {
    return cookieFallback(deps.requestWithCookie, error)
  }

  return nativeAccessToken ? deps.requestWithBearer(nativeAccessToken) : deps.requestWithCookie()
}

export interface MintGatewayWsTicketDeps {
  ensureNativeAccessToken: OauthRestRequestDeps<unknown>['ensureNativeAccessToken']
  fetchJson: (url: string, token: string | null, options: any) => Promise<any>
  fetchJsonViaOauthSession: (url: string, options: any) => Promise<any>
  onCookieTicket?: () => void
  /** Whether *baseUrl* is a Hermes Cloud machine (main: a Cloud host, a portal binding, a saved or
   *  gateway-synced Cloud row). Only those take a user open's single cold-start mint; `wake` alone
   *  marks any user open, so other gateways keep their transient retries. */
  isCloudAgentUrl?: (baseUrl: string) => boolean
}

// Roster polling reads saved gateways in the background. Its auth failures
// belong on the source row, not in a login window over the active workspace.
const interactiveLoginAllowed = new AsyncLocalStorage<boolean>()

// The user's own open of a Hermes Cloud machine (a dial carrying `wake`): every ticket mint inside it
// waits out the machine's cold start, the descriptor's verifying mint as much as the socket's.
const userWake = new AsyncLocalStorage<boolean>()

/** Whether the running request is the user's own open of a Cloud machine (`asUserWake`). */
export function isUserWake(): boolean {
  return userWake.getStore() === true
}

/** Run *fn* as the user's own open when *wake* (see `mintGatewayWsTicketWithRetries`). */
export function asUserWake<T>(wake: boolean, fn: () => Promise<T>): Promise<T> {
  return wake ? userWake.run(true, fn) : fn()
}

export function withoutInteractiveOauthLogin<T>(work: () => Promise<T>): Promise<T> {
  return interactiveLoginAllowed.run(false, work)
}

export function canShowInteractiveOauthLogin(): boolean {
  return interactiveLoginAllowed.getStore() !== false
}

export interface CookieReloginActions<T> {
  clearCookies: () => void
  login: () => Promise<unknown>
  retry: () => Promise<T>
  /**
   * False for a gateway whose credential never comes from an embedded cookie
   * login. A Hermes Cloud agent signs in only through the desktop's portal
   * session (system browser + token exchange); a hidden cookie window there
   * would land on the portal's own login page inside an app window.
   */
  cookieLoginAllowed?: boolean
}

export async function retryCookie401WithLogin<T>(
  error: unknown,
  options: { method?: unknown; replayOn401?: unknown },
  actions: CookieReloginActions<T>
): Promise<T> {
  if (
    actions.cookieLoginAllowed === false ||
    !canShowInteractiveOauthLogin() ||
    !shouldReplayAfterCookie401(error, options)
  ) {
    throw error
  }

  actions.clearCookies()

  try {
    await actions.login()
  } catch {
    throw error
  }

  return actions.retry()
}

/**
 * Whether a cookie-mode 401 may be answered by ONE silent re-login and a
 * single resubmission of the same request (#61457). The no-replay rule above
 * stands for arbitrary mutations; a replay needs BOTH:
 *   - pre-effect evidence: the 401 body carries the dashboard auth gate's
 *     structured `{error: unauthenticated|session_expired, reason}` shape,
 *     which the middleware emits before any route handler runs; and
 *   - a replay-safe operation: an idempotent method (GET/HEAD), or the caller
 *     vouching for the operation with `replayOn401: true` (ticket minting).
 */
export function shouldReplayAfterCookie401(
  error: unknown,
  options: { method?: unknown; replayOn401?: unknown } = {}
): boolean {
  if (readStatusCode(error) !== 401) {
    return false
  }

  const body = readJsonErrorBody(error)

  const gateRefusal =
    body !== null &&
    (body.error === 'unauthenticated' || body.error === 'session_expired') &&
    typeof body.reason === 'string' &&
    body.reason.length > 0

  if (!gateRefusal) {
    return false
  }

  const method = String(options.method || 'GET').toUpperCase()

  return method === 'GET' || method === 'HEAD' || options.replayOn401 === true
}

/** Ticket minting is replay-safe, unlike arbitrary REST mutations. */
export async function mintGatewayWsTicket(
  baseUrl: string,
  deps: MintGatewayWsTicketDeps,
  headers: Record<string, string> = {},
  timeoutMs = 8_000
): Promise<string> {
  const url = `${baseUrl}/api/auth/ws-ticket`
  // replayOn401: a ticket that was never issued has no effect to double.
  const options = { method: 'POST', timeoutMs, headers, replayOn401: true }

  const ticketFrom = async (request: Promise<any>): Promise<string> => {
    const body = await request

    if (!body?.ticket || typeof body.ticket !== 'string') {
      throw new Error('Gateway did not return a WS ticket.')
    }

    return body.ticket
  }

  const mintWithBearer = (bearer: string) => ticketFrom(deps.fetchJson(url, null, { ...options, bearer }))
  const requestWithCookie = async () => {
    const ticket = await ticketFrom(deps.fetchJsonViaOauthSession(url, options))
    deps.onCookieTicket?.()
    return ticket
  }

  return requestWithOauthFallback(baseUrl, {
    ensureNativeAccessToken: deps.ensureNativeAccessToken,
    requestWithCookie,
    requestWithBearer: async nativeAt => {
      try {
        try {
          return await mintWithBearer(nativeAt)
        } catch (error) {
          // Preserve #107990: the gate does not rotate a native bearer itself.
          // Only a structured 401 earns one forced refresh; never a 403.
          if (!shouldRotateNativeTokenAfterRejection(error)) {
            throw error
          }

          const rotatedAt = await deps.ensureNativeAccessToken(baseUrl, {
            forceRefresh: true,
            rejectedAccessToken: nativeAt
          })

          if (!rotatedAt || rotatedAt === nativeAt) {
            throw error
          }

          return await mintWithBearer(rotatedAt)
        }
      } catch (error) {
        if (readStatusCode(error) === 401) {
          markStaleAppToken(error)
        }

        return cookieFallback(requestWithCookie, error)
      }
    }
  })
}

interface TicketDnsState {
  /** Zero while the first EAI_AGAIN is eligible for a single quick probe. */
  failures: number
  retryAt: number
  pending?: Promise<string>
  releaseWait?: () => void
}

// Below the renderer's 20s reconnect IPC budget. This is a minimum gap between
// transport attempts, not another retry loop; demand from the existing caller
// drives recovery. Different base URLs (including path prefixes) never wait on
// each other.
const TICKET_DNS_BACKOFF = { baseDelayMs: 1_000, capMs: 8_000, jitter: false }
const TICKET_DNS_QUICK_RETRY_MS = 250
const TICKET_DNS_IDLE_MS = 60_000
const ticketDnsByRoute = new Map<string, TicketDnsState>()

/** An explicit retry advances a waiting dial, but never replaces one already on the wire. */
function resumeGatewayTicketDnsRetry(baseUrl: string): void {
  const state = ticketDnsByRoute.get(baseUrl)
  if (state) {
    state.retryAt = Math.min(state.retryAt, Date.now())
    state.releaseWait?.()
  }
}

async function mintWithSharedDnsCheck(baseUrl: string, mint: () => Promise<string>): Promise<string> {
  const now = Date.now()
  for (const [url, state] of ticketDnsByRoute) {
    if (!state.pending && now - state.retryAt > TICKET_DNS_IDLE_MS) {
      ticketDnsByRoute.delete(url)
    }
  }
  const state = ticketDnsByRoute.get(baseUrl)
  if (!state) {
    // Healthy routes must not queue one window's authentication and ticket
    // behind another's. Only serialize probes after a confirmed DNS failure.
    try {
      return await mint()
    } catch (error) {
      if (isGatewayTicketDnsError(error)) {
        const temporary = (error as Error & { code?: string }).code === 'EAI_AGAIN'
        const failure = ticketDnsByRoute.get(baseUrl)
        if (!failure) {
          ticketDnsByRoute.set(baseUrl, {
            failures: temporary ? 0 : 1,
            retryAt: Date.now() + (temporary ? TICKET_DNS_QUICK_RETRY_MS : TICKET_DNS_BACKOFF.baseDelayMs)
          })
        }
        // EAI_AGAIN is explicitly temporary. Callers still in the first wave
        // can join one short probe; if it fails, only the shared backoff runs.
        if (temporary && (!failure || failure.failures === 0)) {
          return mintWithSharedDnsCheck(baseUrl, mint)
        }
      }
      throw error
    }
  }
  if (state.pending) {
    try {
      await state.pending
    } catch (error) {
      if (isGatewayTicketDnsError(error)) {
        throw error
      }
    }
    // A ticket is one-use and the caller owns its authentication context.
    // Never return another window's ticket or its auth verdict.
    return mintWithSharedDnsCheck(baseUrl, mint)
  }

  const run = async () => {
    const delay = Math.min(state.retryAt - now, TICKET_DNS_BACKOFF.capMs)
    if (delay > 0) {
      await new Promise<void>(resolve => {
        const timer = setTimeout(resolve, delay)
        state.releaseWait = () => {
          clearTimeout(timer)
          resolve()
        }
      })
      state.releaseWait = undefined
    }
    try {
      const ticket = await mint()
      ticketDnsByRoute.delete(baseUrl)
      return ticket
    } catch (error) {
      if (isGatewayTicketDnsError(error)) {
        state.retryAt = Date.now() + reconnectBackoffDelayMs(state.failures++, TICKET_DNS_BACKOFF)
      } else {
        ticketDnsByRoute.delete(baseUrl)
      }
      throw error
    } finally {
      state.pending = undefined
    }
  }
  state.pending = run()
  return state.pending
}

/**
 * main.ts's ws-ticket mint: the replay-safe mint above inside the transient
 * retry loop. Transport blips (brief host unreachable, 5xx, timeouts) retry so
 * a 1-3s flap does not become the "couldn't start" lockout. Never retried:
 * an auth rejection (hammers a dead session), a binding change (the caller's
 * next connect uses the fresh binding), and a 429 (Hermes Cloud exchange rate
 * limit / its Retry-After backoff — fail this mint, the next connect retries
 * once the backoff has passed).
 */
export function mintGatewayWsTicketWithRetries(
  baseUrl: string,
  deps: MintGatewayWsTicketDeps,
  headers: Record<string, string> = {},
  retry: { sleep?: (ms: number) => Promise<unknown> } = {},
  wake = false
): Promise<string> {
  // The user's own open of a scale-to-zero Cloud machine: one mint that waits out the cold start
  // inside the budget both shells share, not three short attempts that give up mid-boot.
  const cloud = deps.isCloudAgentUrl?.(baseUrl) === true
  const userInitiated = wake || isUserWake()
  if (userInitiated && cloud) {
    return mintGatewayWsTicket(baseUrl, deps, headers, CLOUD_WAKE_TIMEOUT_MS)
  }
  if (userInitiated) {
    resumeGatewayTicketDnsRetry(baseUrl)
  }

  const mint = () => mintGatewayWsTicket(baseUrl, deps, headers)
  return withTransientRetries(cloud ? mint : () => mintWithSharedDnsCheck(baseUrl, mint), {
    ...retry,
    isRetryable: (error: unknown) =>
      (cloud || !isGatewayTicketDnsError(error)) &&
      !(error instanceof NativeAuthChangedError) &&
      !isGatewayAuthRejection(error) &&
      !isCloudRateLimited(error) &&
      !isCloudSignInRequired(error)
  })
}
