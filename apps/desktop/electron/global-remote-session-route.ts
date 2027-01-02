// Mixed remote mode (app-global remote + an explicit override on the active
// profile): the window's primary backend is that override, but the app-global
// remote still owns every inherited profile's sessions, the default profile's
// Telegram chat included (#81198). This dials that remote separately for those
// session reads and mutations; every other topology keeps the primary route.

import { gt as semverGt, parse as semverParse } from 'semver'

import { authModeFromStatus, normalizeRemoteBaseUrl } from './connection-config'
import { type OwnedAggregateFetchOptions, resolveProfileSessionAggregateRoute } from './profile-session-routing'

// The full resolved connection (headers, connectionId, ...) rides through untouched: readiness and
// requests must see exactly what the later session request sends.
interface RemoteConnection {
  authMode?: string
  baseUrl: string
  connectionId?: string
  headers?: Record<string, string>
  token?: string
}

export interface GlobalRemoteSessionDeps {
  globalRemoteActive: () => boolean
  primaryHasRemoteOverride: () => boolean
  request: (conn: RemoteConnection, path: string, method: string, body?: unknown) => Promise<unknown>
  requestPrimary: (path: string, method: string, body?: unknown) => Promise<unknown>
  resolveGlobalRemote: () => Promise<null | RemoteConnection>
  resolvePrimary: () => Promise<unknown>
  waitReady: (conn: RemoteConnection) => Promise<unknown>
  /** Sidebar read budget: an offline global remote must not hold healthy profiles' rows. */
  readBudgetMs?: number
}

const GLOBAL_REMOTE_READ_BUDGET_MS = 10_000

function withinBudget<T>(work: Promise<T>, budgetMs: number): Promise<T> {
  let timer: ReturnType<typeof setTimeout> | undefined

  const expired = new Promise<never>((_, reject) => {
    timer = setTimeout(
      () => reject(new Error(`the app-global Hermes backend did not respond within ${budgetMs}ms`)),
      budgetMs
    )
  })

  return Promise.race([work, expired]).finally(() => clearTimeout(timer))
}

export function createGlobalRemoteSessionRoute(deps: GlobalRemoteSessionDeps) {
  let pending: null | Promise<RemoteConnection> = null

  const connect = async (): Promise<RemoteConnection> => {
    const remote = await deps.resolveGlobalRemote()

    if (!remote) {
      throw new Error('The app-global Hermes backend is not remote.')
    }

    await deps.waitReady(remote)

    return remote
  }

  const connection = () => pending || (pending = connect())

  // A failed dial or request drops the cached connection so the next read redials.
  const requestGlobal = async (
    path: string,
    method: string,
    body?: unknown,
    answeredBy?: (conn: RemoteConnection) => void
  ) => {
    const attempt = connection()

    try {
      const conn = await attempt
      const response = await deps.request(conn, path, method, body)
      answeredBy?.(conn)

      return response
    } catch (error) {
      if (pending === attempt) {
        pending = null
      }

      throw error
    }
  }

  const fetchOptions = (): OwnedAggregateFetchOptions => {
    let served: null | RemoteConnection = null

    const route = {
      globalRemote: deps.globalRemoteActive(),
      primaryProfileRemoteOverride: deps.primaryHasRemoteOverride()
    }

    return {
      ...route,
      // A budget, not the dial's readiness deadline: the read settles as a named error next to the
      // healthy profiles' rows, and the dial keeps going so a slow boot lands on a later refresh.
      fetchJsonForGlobalRemote: (_profile, path) =>
        withinBudget(
          requestGlobal(path, 'GET', undefined, conn => (served = conn)),
          deps.readBudgetMs ?? GLOBAL_REMOTE_READ_BUDGET_MS
        ),
      servedBy: async () =>
        resolveProfileSessionAggregateRoute(route) === 'global-remote' ? served : deps.resolvePrimary()
    }
  }

  const usesGlobal = () => resolveProfileSessionAggregateRoute(fetchOptions()) === 'global-remote'

  return {
    /** The backend the aggregate is read from: its install id dedupes totals. */
    aggregateBackend: (): Promise<unknown> =>
      usesGlobal()
        ? withinBudget(connection(), deps.readBudgetMs ?? GLOBAL_REMOTE_READ_BUDGET_MS)
        : deps.resolvePrimary(),
    fetchOptions,
    request: (path: string, method: string, body?: unknown) =>
      usesGlobal() ? requestGlobal(path, method, body) : deps.requestPrimary(path, method, body),
    reset: () => {
      pending = null
    }
  }
}

type FetchPublicJson = (url: string, options?: { timeoutMs?: number }) => Promise<unknown>

/** A gate can take a sign-in and the provisioned token; the form then offers both. Before v0.23.1 such a
 *  gate took the token on the WebSocket but not on REST, so a connection made with it was broken. An
 *  unknown version (0.0.0 is an unstamped build) is taken at its word. */
function signInGateTakesToken(status: any): boolean {
  const version = semverParse(String(status?.version ?? ''))
  const restRefusesToken = version !== null && semverGt(version, '0.0.0') && semverGt('0.23.1', version)

  return Boolean(status?.auth_providers?.includes?.('session-token')) && !restRefusesToken
}

export async function probeRemoteAuthMode(rawUrl: string, fetchPublicJson: FetchPublicJson) {
  // Determine how a remote gateway expects callers to authenticate, WITHOUT
  // sending any credentials. ``/api/status`` is public on every Hermes
  // gateway (it backs the portal liveness probe) and reports:
  //   auth_required: true  → sign-in gate engaged: 'oauth', or 'token' when a
  //     session token is the only way in (authModeFromStatus, #167625)
  //   auth_required: false → loopback/--insecure: legacy session-token auth
  // ``/api/auth/providers`` (also public, only meaningful when gated) gives
  // the human-facing provider name(s) for the login button label.
  //
  // The settings UI calls this as the user types a URL so it can render an
  // OAuth login button vs a session-token entry box. Network/parse failures
  // surface as ``reachable: false`` rather than throwing, so a half-typed or
  // unreachable URL degrades to "can't tell yet" instead of a hard error.
  const baseUrl = normalizeRemoteBaseUrl(rawUrl)

  let status

  try {
    status = await fetchPublicJson(`${baseUrl}/api/status`, { timeoutMs: 8_000 })
  } catch (error: any) {
    return {
      baseUrl,
      reachable: false,
      authMode: 'unknown',
      acceptsSessionToken: false,
      providers: [],
      version: null,
      error: error instanceof Error ? error.message : String(error)
    }
  }

  const authMode = authModeFromStatus(status)
  let providers = []

  // Interactive-provider labels only matter for a sign-in button; a
  // token-only gate needs no /api/auth/providers round trip.
  if (authMode === 'oauth') {
    // Best-effort: a gated gateway exposes the registered providers so the
    // button can read "Sign in with Nous Research" instead of a generic
    // label, and so a username/password provider can be distinguished from
    // an OAuth-redirect one (``supports_password``). A failure here doesn't
    // change the auth mode, so swallow it.
    try {
      const body = (await fetchPublicJson(`${baseUrl}/api/auth/providers`, { timeoutMs: 8_000 })) as any

      if (Array.isArray(body?.providers)) {
        providers = body.providers
          .filter(p => p && typeof p === 'object')
          .map(p => ({
            name: String(p.name || ''),
            displayName: String(p.display_name || p.name || ''),
            supportsPassword: Boolean(p.supports_password)
          }))
          .filter(p => p.name)
      }
    } catch {
      // Provider listing is optional metadata; the auth mode is already known.
    }
  }

  return {
    baseUrl,
    reachable: true,
    authMode,
    acceptsSessionToken: authMode === 'token' || signInGateTakesToken(status),
    providers,
    version: status?.version || null,
    error: null
  }
}
