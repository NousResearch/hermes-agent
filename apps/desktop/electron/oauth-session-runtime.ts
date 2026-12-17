/**
 * OAuth cookie-session runtime: partition lookup, cookie-jar warm-up, liveness
 * checks, the login window, and the credentialed REST request path. Kept out of
 * main.ts (file-size ratchet) and electron-free; main.ts injects sessions,
 * windows and electronNet.
 */

import { cookiesHaveLiveSession, cookiesHaveSession, normalizeRemoteBaseUrl } from './connection-config'
import { DEFAULT_FETCH_TIMEOUT_MS, errorMessage, resolveTimeoutMs } from './hardening'
import { connectionConfigUrls } from './oauth-jar-removal'
import { loginFlightKey, OauthLoginFlights } from './oauth-login-flights'
import { startOauthLoginWindow } from './oauth-login-window'
import { isExpectedOauthNavigationAbort } from './oauth-navigation'
import { serializeJsonBody, setJsonRequestHeaders } from './oauth-net-request'
import { LEGACY_OAUTH_PARTITION, legacyJarHostShared, resolveOauthPartition } from './oauth-partition'
import { canShowInteractiveOauthLogin } from './oauth-rest-request'
import { requestWithSessionCookieRecovery, type SessionCookieOwner } from './oauth-session-recovery'
import { authProxySignInRequiredError, wireOauthSessionResponse } from './oauth-session-response'
import {
  captureRemoteSessionCookiesIntoMirror,
  clearOauthSessionPartition,
  type ProxyAuthIdentity
} from './proxy-auth'
import type { RemoteSessionCookieStore } from './remote-session-cookies'
import { oauthLoginLoadUrlOptions } from './remote-ws-headers'

export interface OauthSessionRuntimeDeps {
  appIsReady: () => boolean
  createPartitionSession: (partition: string) => any
  createWindow: (options: any) => any
  getLegacyOauthSession: () => any
  headersForUrl: (url: string) => Record<string, string>
  installWindowLifecycle: (win: any) => void
  isCloudAgentRequestUrl: (url: string) => boolean
  log: (message: string) => void
  mirror: RemoteSessionCookieStore
  netRequest: (options: any) => any
  readConnectionConfig: () => any
  readConnectionsRegistry: () => any
  resolvePortalBaseUrl: () => string
}

export function createOauthSessionRuntime(deps: OauthSessionRuntimeDeps) {
  const OAUTH_SESSION_PARTITION = LEGACY_OAUTH_PARTITION
  const oauthSessionsByPartition = new Map<string, any>()
  const oauthCookieWarmups = new Map<string, Promise<void>>()
  const oauthLoginFlights = new OauthLoginFlights()

  function resolveOauthPartitionForUrl(url, identity: ProxyAuthIdentity = {}) {
    const { connectionId = '', pendingAuthMode = '', pendingKind = '' } = identity

    try {
      return resolveOauthPartition(url, {
        connectionId: connectionId ?? '',
        pendingAuthMode,
        pendingKind,
        registry: deps.readConnectionsRegistry(),
        v1RemoteUrl: deps.readConnectionConfig()?.remote?.url
      })
    } catch {
      // A broken registry read must never take cookie auth down with it.
      return OAUTH_SESSION_PARTITION
    }
  }

  function oauthSessionForPartition(partition: string) {
    if (partition === OAUTH_SESSION_PARTITION) {
      return deps.getLegacyOauthSession()
    }

    if (!deps.appIsReady()) {
      return null
    }

    let sess = oauthSessionsByPartition.get(partition)

    if (!sess) {
      sess = deps.createPartitionSession(partition)
      oauthSessionsByPartition.set(partition, sess)
    }

    return sess
  }

  function getOauthSessionForUrl(url, identity: ProxyAuthIdentity = {}) {
    return oauthSessionForPartition(resolveOauthPartitionForUrl(url, identity))
  }

  function warmOauthCookieStore(url?, identity: ProxyAuthIdentity = {}) {
    const partition = resolveOauthPartitionForUrl(url, identity)
    const pending = oauthCookieWarmups.get(partition)

    if (pending) {
      return pending
    }

    const warmup = (async () => {
      const sess = getOauthSessionForUrl(url, identity)

      if (!sess) {
        // App not ready yet — don't memoize a no-op; let a later call retry.
        oauthCookieWarmups.delete(partition)

        return
      }

      try {
        // flushStorageData() forces Chromium to reconcile the in-memory cookie
        // monster with the on-disk SQLite store; the subsequent get() then reads
        // a populated jar rather than racing the lazy first-access load.
        sess.flushStorageData?.()
        await sess.cookies.get({})
      } catch {
        // Best effort; the real read below re-checks with bounded retries.
      }
    })()

    oauthCookieWarmups.set(partition, warmup)

    return warmup
  }

  async function hasOauthSessionCookie(baseUrl, identity: ProxyAuthIdentity = {}) {
    const sess = getOauthSessionForUrl(baseUrl, identity)

    if (!sess) {
      return false
    }

    const parsed = new URL(baseUrl)

    try {
      // Query by URL so the cookie jar applies Domain/Path/Secure scoping for us.
      const cookies = await sess.cookies.get({ url: baseUrl })

      return cookiesHaveSession(cookies)
    } catch {
      // Fall back to a host match if the URL query path errors.
      try {
        const cookies = await sess.cookies.get({ domain: parsed.hostname })

        return cookiesHaveSession(cookies)
      } catch {
        return false
      }
    }
  }

  // Like hasOauthSessionCookie, but returns true when EITHER a live access-token
  // cookie OR a (longer-lived) refresh-token cookie is present. This is the right
  // "is the user signed in at all?" check: an expired AT with a live RT is still
  // a connectable session because the gateway rotates a fresh AT server-side on
  // the next authenticated request. Gating on the AT alone forces a needless full
  // re-login every ~15 min. Used for the Settings "connected" indicator and as a
  // cheap early-out before attempting a network round-trip in resolveRemoteBackend.
  async function hasLiveOauthSession(baseUrl, identity: ProxyAuthIdentity = {}) {
    const sess = getOauthSessionForUrl(baseUrl, identity)

    if (!sess) {
      return false
    }

    const parsed = new URL(baseUrl)

    const readLive = async () => {
      try {
        const cookies = await sess.cookies.get({ url: baseUrl })

        return cookiesHaveLiveSession(cookies)
      } catch {
        try {
          const cookies = await sess.cookies.get({ domain: parsed.hostname })

          return cookiesHaveLiveSession(cookies)
        } catch {
          return false
        }
      }
    }

    // First read against the (possibly still-hydrating) jar.
    if (await readLive()) {
      return true
    }

    // Cold-start false-negative guard. A `persist:` partition's cookie store
    // loads lazily, so the FIRST read on a fresh boot can come back empty even
    // for a signed-in user — the exact race that produced the transient "Hermes
    // couldn't start / not signed in" overlay that Retry always cleared. Before
    // trusting a negative, force the store to hydrate and re-read a couple of
    // times with a short backoff. A genuinely signed-out user still resolves
    // false quickly (≤ ~180ms); a signed-in user racing the load now wins.
    await warmOauthCookieStore(baseUrl, identity)

    for (const delayMs of [30, 60, 90]) {
      if (await readLive()) {
        return true
      }

      await new Promise(resolve => setTimeout(resolve, delayMs))
    }

    return readLive()
  }

  // Addresses outside the connection list that keep cookies in the legacy jar.
  const sharedUrls = () => [deps.resolvePortalBaseUrl(), ...connectionConfigUrls(deps.readConnectionConfig())]

  async function clearOauthSession(baseUrl, identity: ProxyAuthIdentity = {}): Promise<boolean> {
    return clearOauthSessionPartition({
      baseUrl,
      mirror: deps.mirror,
      partition: resolveOauthPartitionForUrl(baseUrl, identity),
      session: getOauthSessionForUrl(baseUrl, identity)
    })
  }

  function openOauthLoginWindow(
    baseUrl,
    { silent = false, background = false, connectionId = '', pendingAuthMode = '', pendingKind = '' } = {}
  ) {
    const identity = { connectionId, pendingAuthMode, pendingKind }
    const unattended = background || !canShowInteractiveOauthLogin()
    const partition = resolveOauthPartitionForUrl(baseUrl, identity)

    return oauthLoginFlights.run(loginFlightKey(partition, baseUrl), unattended ? 'background' : 'foreground', () => {
      const sess = deps.appIsReady() ? getOauthSessionForUrl(baseUrl, identity) : null

      if (!sess) {
        throw new Error(
          deps.appIsReady()
            ? 'OAuth session partition is unavailable.'
            : 'Desktop is not ready to start an OAuth login.'
        )
      }

      return startOauthLoginWindow(
        { baseUrl: normalizeRemoteBaseUrl(baseUrl), session: sess, silent, background: unattended },
        {
          createWindow: ({ session: windowSession, show, title }) =>
            deps.createWindow({
              width: 520,
              height: 720,
              title,
              autoHideMenuBar: true,
              show,
              webPreferences: {
                contextIsolation: true,
                nodeIntegration: false,
                sandbox: true,
                session: windowSession,
                webSecurity: true
              }
            }),
          hasSessionCookie: () => hasOauthSessionCookie(baseUrl, identity),
          isExpectedNavigationAbort: isExpectedOauthNavigationAbort,
          loadOptionsFor: loginUrl => {
            const loginHeaders = deps.headersForUrl(loginUrl)
            deps.log(
              `OAuth login: attaching ${Object.keys(loginHeaders).length} extra gateway header(s) to ${new URL(loginUrl).host}`
            )

            return oauthLoginLoadUrlOptions(loginHeaders)
          },
          log: deps.log,
          // #61457: mirror the fresh cookies before the jar can drop them again.
          onLanded: () =>
            void captureRemoteSessionCookiesIntoMirror(sess, partition, baseUrl, {
              log: deps.log,
              mirror: deps.mirror
            }),
          // A crashed sign-in renderer never settles the promise; log it (#81290).
          onWindowCreated: win => deps.installWindowLifecycle(win)
        }
      )
    })
  }

  function fetchJsonViaOauthSession(url, options: any = {}) {
    // The jar owner right now: one registry read names the partition and its session.
    const owner = () => {
      const partition = resolveOauthPartitionForUrl(url)
      const sess = oauthSessionForPartition(partition)

      return { jar: sess?.cookies, partition, sess }
    }

    const attempt = (noteSent: (cookieHeader: string, owner: SessionCookieOwner) => void): Promise<unknown> =>
      new Promise((resolve, reject) => {
        const own = owner()
        const { partition, sess } = own

        if (!sess) {
          reject(new Error('OAuth session partition is unavailable.'))

          return
        }

        let parsed

        try {
          parsed = new URL(url)
        } catch (error) {
          reject(new Error(`Invalid URL: ${errorMessage(error)}`))

          return
        }

        if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
          reject(new Error(`Unsupported Hermes backend URL protocol: ${parsed.protocol}`))

          return
        }

        const body = serializeJsonBody(options.body)
        const timeoutMs = resolveTimeoutMs(options.timeoutMs, DEFAULT_FETCH_TIMEOUT_MS)

        const request = deps.netRequest({
          method: options.method || 'GET',
          url,
          session: sess,
          useSessionCookies: true,
          redirect: options.proxySession ? 'manual' : 'follow'
        })

        setJsonRequestHeaders(request)

        const headerBag = { ...deps.headersForUrl(url), ...(options.headers || {}) }

        // Explicit mirror cookies ride last so an existing caller-supplied
        // Cookie header still wins, and the mirror never clobbers intent.
        const mirroredCookies = deps.mirror.cookieHeaderFor(partition, url)

        const explicit = headerBag.Cookie === undefined && headerBag.cookie === undefined ? mirroredCookies || '' : ''

        if (explicit) {
          headerBag.Cookie = explicit
        }

        // The recovery deletes from the jar and the mirror this attempt used.
        noteSent(explicit, own)

        for (const [name, value] of Object.entries(headerBag)) {
          request.setHeader(name, String(value))
        }

        let timedOut = false

        const timer = setTimeout(() => {
          timedOut = true

          try {
            request.abort()
          } catch {
            // already finished
          }

          reject(new Error(`Timed out connecting to Hermes backend after ${timeoutMs}ms`))
        }, timeoutMs)

        if (options.proxySession === true) {
          // Electron's manual redirect mode emits `redirect` (not `response`) for a 3xx
          // and cancels the request unless followed; for a proxy that IS the sign-in bounce.
          request.on('redirect', (statusCode: number): void => {
            if (timedOut) {
              return
            }

            clearTimeout(timer)
            reject(authProxySignInRequiredError(Number(statusCode) || 302))

            try {
              request.abort()
            } catch {
              // already finished
            }
          })
        }

        request.on('response', (res: any): void => {
          wireOauthSessionResponse(res, {
            url,
            isTimedOut: (): boolean => timedOut,
            clearTimer: (): void => clearTimeout(timer),
            resolve,
            reject,
            onSetCookies: setCookie => deps.mirror.record(partition, url, setCookie),
            treatRedirectAsAuthRejection: options.proxySession === true
          })
        })
        request.on('error', error => {
          if (timedOut) {
            return
          }

          clearTimeout(timer)
          reject(error)
        })

        if (body) {
          request.write(body)
        }

        request.end()
      })

    return requestWithSessionCookieRecovery(url, options, {
      attempt,
      // Hermes Cloud agents authenticate with exchanged bearers only; a cookie
      // re-login there would open the portal's login page in an app window.
      // Auth-proxy sessions re-login through the proxy window, never the OAuth one.
      cookieLoginAllowed: !deps.isCloudAgentRequestUrl(url) && options.proxySession !== true,
      log: deps.log,
      // A refused request is never a user gesture: try the hidden auto-SSO, and
      // on failure leave the 401 to the app's own "Sign in" surface instead of
      // opening a window nobody asked for.
      login: origin => openOauthLoginWindow(origin, { silent: true, background: true }),
      hostShared: (jar, at) =>
        jar === OAUTH_SESSION_PARTITION &&
        legacyJarHostShared(at, deps.readConnectionsRegistry(), {
          v1RemoteUrl: deps.readConnectionConfig()?.remote?.url,
          sharedUrls: sharedUrls()
        }),
      loginRunning: (jar, origin) => oauthLoginFlights.isRunning(loginFlightKey(jar, origin)),
      mirror: deps.mirror,
      owner
    })
  }

  return {
    clearOauthSession,
    fetchJsonViaOauthSession,
    getOauthSessionForUrl,
    hasLiveOauthSession,
    hasOauthSessionCookie,
    openOauthLoginWindow,
    resolveOauthPartitionForUrl,
    sharedUrls,
    warmOauthCookieStore
  }
}
