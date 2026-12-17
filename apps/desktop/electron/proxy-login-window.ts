/**
 * The embedded auth-proxy sign-in window.
 *
 * Remote gateways behind an identity-aware proxy (Authentik, Cloudflare
 * Access, oauth2-proxy, …) answer the desktop's unauthenticated API calls with
 * a redirect to the proxy's login page. The window loads the gateway root in
 * the connection's cookie partition, lets the user complete that login, and
 * settles once the proxy forwards an authenticated request: the root loaded
 * again and a credentialed `/api/health` through the same partition answers
 * 200 JSON. The proxy's session cookies then live in that partition and are
 * sent on the desktop's REST and WebSocket requests (REST/WS cookie injection
 * lives in main.ts).
 *
 * At settlement the window also reads the standard Hermes Webapp session
 * token a proxy may inject into the served page (`window.__HERMES_SESSION_TOKEN__`
 * from web_server_dashboard.py or the `hermes.webapp.session.v1:[origin,basePath]`
 * launch-session slot set by hermes_cli/web_routers/webapp.py and vite.config.ts).
 * That token is optional:
 * proxy-only deployments that inject upstream credentials themselves need
 * none. When present it is stored as the connection's encrypted token so the
 * same requests keep working against a loopback Webapp behind the proxy.
 */

export const PROXY_SESSION_TOKEN_SCRIPT = `(() => {
  try {
    if (typeof window.__HERMES_SESSION_TOKEN__ === 'string' && window.__HERMES_SESSION_TOKEN__) {
      return window.__HERMES_SESSION_TOKEN__;
    }
    for (let i = 0; i < sessionStorage.length; i += 1) {
      const key = sessionStorage.key(i);
      if (key && key.startsWith('hermes.webapp.session.v1:')) {
        const value = sessionStorage.getItem(key);
        if (value) return value;
      }
    }
  } catch {}
  return '';
})()`

export interface ProxyLoginWindowLike {
  destroy(): void
  isDestroyed(): boolean
  loadURL(url: string, options?: unknown): Promise<unknown>
  on(event: 'closed', listener: () => void): unknown
  webContents: {
    on(event: string, listener: (...args: any[]) => void): unknown
    executeJavaScript?: (code: string, userGesture?: boolean) => Promise<unknown>
    getURL?: () => string
    isLoading?: () => boolean
  }
}

export interface ProxyLoginWindowDeps<S> {
  createWindow: (options: { session: S; title: string }) => ProxyLoginWindowLike
  /** Whether a credentialed request through the window's partition is authenticated. */
  verifyAuthenticated: () => Promise<boolean>
  loadOptionsFor: (loginUrl: string) => unknown
  log: (message: string) => void
  /** Seed the in-memory cookie mirror from the now-authenticated jar. */
  onLanded: () => Promise<void> | void
  onWindowCreated?: (win: ProxyLoginWindowLike) => void
  isExpectedNavigationAbort: (error: unknown) => boolean
  pollMs?: number
}

export interface ProxyLoginWindowRequest<S> {
  baseUrl: string
  session: S
  title: string
}

export interface ProxyLoginOutcome {
  baseUrl: string
  ok: true
  /** Captured Hermes Webapp session token, when the page carried one. */
  sessionToken?: string
  /**
   * True when executeJavaScript failed to read the page token, so the absence
   * of `sessionToken` does not prove the page carries none.
   */
  sessionTokenReadFailed?: true
}

/**
 * Token persistence decision from a successful login outcome:
 *   - string: captured token to save
 *   - null: page reported no token; clear any saved proxy token
 *   - undefined: read failed; leave a saved token untouched
 */
export function proxyTokenFromLoginOutcome(
  outcome: Pick<ProxyLoginOutcome, 'sessionToken' | 'sessionTokenReadFailed'>
): string | null | undefined {
  if (outcome.sessionToken) {
    return outcome.sessionToken
  }

  return outcome.sessionTokenReadFailed ? undefined : null
}

export class ProxyLoginCancelledError extends Error {
  readonly cancelled = true

  constructor() {
    super('Login window closed before authentication completed.')
    this.name = 'ProxyLoginCancelledError'
  }
}

function normalizedBasePath(baseUrl: string): string {
  try {
    const path = new URL(baseUrl).pathname.replace(/\/+$/, '')

    return path === '/' ? '' : path
  } catch {
    return ''
  }
}

/**
 * True when `url` is same-origin and under the gateway's base path. Dashboards
 * built with BrowserRouter may redirect `/` to `/sessions`; the credentialed
 * `/api/health` probe decides authentication, not the landing path.
 */
export function isProxyGatewayRoot(url: string, baseUrl: string): boolean {
  let target: URL
  let base: URL

  try {
    target = new URL(url)
    base = new URL(baseUrl)
  } catch {
    return false
  }

  if (target.origin !== base.origin) {
    return false
  }

  const basePath = normalizedBasePath(baseUrl)

  if (!basePath) {
    return true
  }

  const path = target.pathname.replace(/\/+$/, '')

  return path === basePath || path.startsWith(`${basePath}/`)
}

/** Sanitize the value read from the page's session storage. */
export function parseProxySessionToken(value: unknown): string {
  return typeof value === 'string' ? value.trim() : ''
}

export function startProxyLoginWindow<S>(
  { baseUrl, session, title }: ProxyLoginWindowRequest<S>,
  deps: ProxyLoginWindowDeps<S>
): { result: Promise<ProxyLoginOutcome> } {
  const { pollMs = 750 } = deps

  const result = new Promise<ProxyLoginOutcome>((resolve, reject) => {
    let settled = false
    let checking = false
    let loaded = false
    let win: ProxyLoginWindowLike | null = null
    let pollTimer: ReturnType<typeof setInterval> | null = null

    const finish = (error: Error | null, tokenResult?: { failed: boolean; token: string }) => {
      if (settled) {
        return
      }

      settled = true

      if (pollTimer) {
        clearInterval(pollTimer)
      }

      try {
        if (win && !win.isDestroyed()) {
          win.destroy()
        }
      } catch {
        // window already torn down
      }

      if (error) {
        reject(error)

        return
      }

      resolve({
        baseUrl,
        ok: true,
        ...(tokenResult?.token ? { sessionToken: tokenResult.token } : {}),
        ...(tokenResult?.failed ? { sessionTokenReadFailed: true as const } : {})
      })
    }

    const currentUrl = (): string => {
      try {
        return typeof win?.webContents.getURL === 'function' ? win.webContents.getURL() : ''
      } catch {
        return ''
      }
    }

    const isLoading = (): boolean => {
      try {
        return typeof win?.webContents.isLoading === 'function' ? win.webContents.isLoading() : false
      } catch {
        return false
      }
    }

    const readSessionToken = async (): Promise<{ failed: boolean; token: string }> => {
      try {
        if (!win || typeof win.webContents.executeJavaScript !== 'function') {
          return { failed: true, token: '' }
        }

        return {
          failed: false,
          token: parseProxySessionToken(await win.webContents.executeJavaScript(PROXY_SESSION_TOKEN_SCRIPT, true))
        }
      } catch (error) {
        deps.log(`Auth proxy login: could not read the Webapp session token: ${String(error)}`)

        return { failed: true, token: '' }
      }
    }

    const checkAuthenticated = async (): Promise<void> => {
      if (settled || checking || !loaded) {
        return
      }

      const url = currentUrl()

      if (url && !isProxyGatewayRoot(url, baseUrl)) {
        return
      }

      checking = true

      try {
        if (!(await deps.verifyAuthenticated()) || settled) {
          return
        }

        // The page may have navigated between the probe and the check.
        const landedUrl = currentUrl()

        if (landedUrl && !isProxyGatewayRoot(landedUrl, baseUrl)) {
          return
        }

        try {
          await deps.onLanded()
        } catch (error) {
          deps.log(`Auth proxy login: cookie mirror capture failed: ${String(error)}`)
        }

        const tokenResult = await readSessionToken()

        if (!settled) {
          finish(null, tokenResult)
        }
      } catch (error) {
        deps.log(`Auth proxy login: authentication check failed: ${String(error)}`)
      } finally {
        checking = false
      }
    }

    try {
      win = deps.createWindow({ session, title })
    } catch (error) {
      finish(error instanceof Error ? error : new Error(String(error)))

      return
    }

    const live: ProxyLoginWindowLike = win
    const maybeCheck = (): void => {
      if (settled || !loaded) {
        return
      }

      const url = currentUrl()

      if (!isLoading() && isProxyGatewayRoot(url, baseUrl)) {
        void checkAuthenticated()
      }
    }

    live.webContents.on('did-navigate', () => {
      loaded = false
    })
    live.webContents.on('did-finish-load', () => {
      loaded = true
      maybeCheck()
    })
    live.webContents.on('did-navigate-in-page', () => {
      loaded = true
      maybeCheck()
    })
    deps.onWindowCreated?.(live)
    pollTimer = setInterval(maybeCheck, pollMs)

    live.on('closed', () => finish(new ProxyLoginCancelledError()))

    const loginUrl = `${baseUrl.replace(/\/+$/, '')}/`

    live.loadURL(loginUrl, deps.loadOptionsFor(loginUrl)).catch(error => {
      if (settled) {
        return
      }

      if (deps.isExpectedNavigationAbort(error)) {
        loaded = true
        void checkAuthenticated()

        return
      }

      finish(error instanceof Error ? error : new Error(String(error)))
    })
  })

  return { result }
}
