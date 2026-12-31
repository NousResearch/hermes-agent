import { readJsonErrorBody, readStatusCode } from './api-transport'
import { nativeLoginKey, type NativeTokenSet } from './native-oauth'
import { CLOUD_AGENT_TOKEN_PROVIDER } from './portal-oauth'

export interface NativeAccessTokenOptions {
  forceRefresh?: boolean
  /** A late 401 must reuse a concurrent rotation rather than rotate its winner again. */
  rejectedAccessToken?: string
}

export interface NativeAccessTokenCoordinatorDeps {
  /**
   * Whether a stored set can be renewed at all. Defaults to "has a refresh
   * token"; Hermes Cloud agent bearers carry none but renew by re-exchange.
   */
  canRefresh?: (tokens: NativeTokenSet, baseUrl: string) => boolean
  /**
   * Mint a token set for a host with nothing stored (Hermes Cloud: a
   * discovered agent re-exchanges from the live portal session). Resolving
   * null — or an auth rejection — means "not signed in". Shares the host's
   * single refresh flight and epoch fence.
   */
  bootstrapTokens?: (baseUrl: string) => Promise<NativeTokenSet | null>
  clearTokens: (baseUrl: string) => void
  /** Shared stores must compare the flight's original set under the writer lock. */
  commitRefresh?: (baseUrl: string, expected: NativeTokenSet | null, next: NativeTokenSet | null, logout?: string) => void
  isRefreshAuthRejection: (error: unknown) => boolean
  /** An auth rejection the caller must see as itself rather than as "not signed in" (a Cloud
   *  machine's refused Nous login names its reason): cleared like any other, then thrown. */
  isSurfacedRejection?: (error: unknown) => boolean
  loadTokens: (baseUrl: string) => NativeTokenSet | null
  normalizeBaseUrl: (baseUrl: string) => string
  nowSeconds?: () => number
  /**
   * `forced` is true when the caller reported the stored access token as
   * rejected (a 401), so handing the same token back cannot help.
   */
  refreshTokens: (baseUrl: string, tokens: NativeTokenSet, context: { forced: boolean }) => Promise<NativeTokenSet>
  storeTokens: (baseUrl: string, tokens: NativeTokenSet) => void
  tokenNeedsRefresh: (tokens: NativeTokenSet, nowSeconds: number) => boolean
}

export class NativeAuthChangedError extends Error {
  constructor() {
    super('Authentication changed while the request was in progress. Try again.')
  }
}

/**
 * A web filter, proxy or captive portal answered the renewal with its own page.
 * It carries no HTTP status on purpose: a 401/403 would open the sign-in prompt
 * for a login that is still good.
 */
export class NativeRenewalBlockedError extends Error {
  constructor(status: number, cause: unknown) {
    super(
      `Could not renew the sign-in: something on the network answered instead of the server (HTTP ${status}). ` +
        'A web filter, proxy or network sign-in page is probably blocking it. ' +
        'Your sign-in is kept; try again later or from another network.',
      { cause }
    )
  }
}

/**
 * One owner for refresh flights and explicit native-token mutations. Per-host
 * token epochs fence refreshes; login epochs order pending browser flows without
 * discarding a valid rotation if a login is abandoned. Other hosts are independent.
 */
export function createNativeAccessTokenCoordinator(deps: NativeAccessTokenCoordinatorDeps) {
  const refreshFlights = new Map<string, Promise<string | null>>()
  const authEpochs = new Map<string, number>()
  const loginEpochs = new Map<string, number>()
  const epochFor = (baseUrl: string) => authEpochs.get(baseUrl) ?? 0

  function beginLogin(rawBaseUrl: string): () => boolean {
    const baseUrl = deps.normalizeBaseUrl(rawBaseUrl)
    const epoch = (loginEpochs.get(baseUrl) ?? 0) + 1
    loginEpochs.set(baseUrl, epoch)

    return () => loginEpochs.get(baseUrl) === epoch
  }

  function beginExplicitAuthChange(baseUrl: string): void {
    beginLogin(baseUrl)
    authEpochs.set(baseUrl, epochFor(baseUrl) + 1)
    refreshFlights.delete(baseUrl)
  }

  function commitRefresh(baseUrl: string, expected: NativeTokenSet | null, next: NativeTokenSet | null) {
    if (deps.commitRefresh) {
      deps.commitRefresh(baseUrl, expected, next)
    } else if (next) {
      deps.storeTokens(baseUrl, next)
    } else {
      deps.clearTokens(baseUrl)
    }
  }

  async function ensure(rawBaseUrl: string, options: NativeAccessTokenOptions = {}): Promise<string | null> {
    const baseUrl = deps.normalizeBaseUrl(rawBaseUrl)
    const existingFlight = refreshFlights.get(baseUrl)

    if (existingFlight) {
      return existingFlight
    }

    const tokens = deps.loadTokens(baseUrl)

    if (!tokens) {
      return deps.bootstrapTokens ? runFlight(baseUrl, () => deps.bootstrapTokens!(baseUrl), null) : null
    }

    const nowSeconds = deps.nowSeconds?.() ?? Math.floor(Date.now() / 1_000)
    const rejectedCurrentToken = !options.rejectedAccessToken || options.rejectedAccessToken === tokens.accessToken
    const forced = Boolean(options.forceRefresh && rejectedCurrentToken)

    if (!forced && !deps.tokenNeedsRefresh(tokens, nowSeconds)) {
      return tokens.accessToken
    }

    if (!(deps.canRefresh ? deps.canRefresh(tokens, baseUrl) : Boolean(tokens.refreshToken))) {
      commitRefresh(baseUrl, tokens, null)

      return null
    }

    return runFlight(baseUrl, () => deps.refreshTokens(baseUrl, tokens, { forced }), tokens)
  }

  // One flight per host: a refresh of the stored set, or a bootstrap when
  // nothing is stored. An auth rejection clears (refresh) / reports signed
  // out (bootstrap); anything else propagates and keeps the stored set.
  async function runFlight(
    baseUrl: string,
    mint: () => Promise<NativeTokenSet | null>,
    expected: NativeTokenSet | null
  ): Promise<string | null> {
    const flightEpoch = epochFor(baseUrl)

    const assertCurrent = () => {
      if (epochFor(baseUrl) !== flightEpoch) {
        throw new NativeAuthChangedError()
      }
    }

    const refreshFlight = (async (): Promise<string | null> => {
      let rotated: NativeTokenSet | null

      try {
        rotated = await mint()
      } catch (error) {
        assertCurrent()

        if (deps.isRefreshAuthRejection(error)) {
          if (expected) {
            commitRefresh(baseUrl, expected, null)
          }

          if (deps.isSurfacedRejection?.(error)) {
            throw error
          }

          return null
        }

        const status = readStatusCode(error)

        throw (status === 401 || status === 403) && !readJsonErrorBody(error)
          ? new NativeRenewalBlockedError(status, error)
          : error
      }

      if (!rotated) {
        return null
      }

      assertCurrent()
      if (expected?.refreshToken && !rotated.loginId) {
        if (!expected.loginId) {
          rotated.legacyKey = nativeLoginKey(expected)
        } else if (rotated.provider !== CLOUD_AGENT_TOKEN_PROVIDER) {
          // A refresh continues the same login, so a reply that names none (a
          // proxy dropped the header) keeps its id. A Cloud pass is another login.
          rotated.loginId = expected.loginId
        }
      }
      commitRefresh(baseUrl, expected, rotated)

      return rotated.accessToken
    })()

    refreshFlights.set(baseUrl, refreshFlight)

    try {
      return await refreshFlight
    } finally {
      if (refreshFlights.get(baseUrl) === refreshFlight) {
        refreshFlights.delete(baseUrl)
      }
    }
  }

  return {
    ensure,
    beginLogin,
    storeTokens: (rawBaseUrl: string, tokens: NativeTokenSet) => {
      const baseUrl = deps.normalizeBaseUrl(rawBaseUrl)
      beginExplicitAuthChange(baseUrl)
      deps.storeTokens(baseUrl, tokens)
    },
    clearTokens: (rawBaseUrl: string, logout?: string) => {
      const baseUrl = deps.normalizeBaseUrl(rawBaseUrl)
      if (logout === undefined || nativeLoginKey(deps.loadTokens(baseUrl)) === logout) {
        beginExplicitAuthChange(baseUrl)
      }
      if (logout !== undefined) {
        return deps.commitRefresh?.(baseUrl, null, null, logout)
      }
      deps.clearTokens(baseUrl)
    }
  }
}
