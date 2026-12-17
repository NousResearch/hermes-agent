import type { BackendFetchOptions } from './api-transport'
import { joinBackendApiUrl } from './backend-api-url'
import { requestWithOauthFallback } from './oauth-rest-request'
import {
  fetchAllProfilesAggregatePerProfile,
  fetchAllProfilesSessionsPerProfile,
  isAllProfilesAggregateRequest,
  isAllProfilesSessionListRequest
} from './profile-session-routing'

export interface BackendJsonDescriptor {
  authMode?: string
  baseUrl: string
  gatewayEndpoint?: unknown
  headers?: Record<string, string>
  token?: null | string
}

export interface BackendJsonTransportDeps {
  ensureNativeAccessToken: (baseUrl: string) => Promise<null | string>
  fetchJson: (
    url: string,
    token: null | string | undefined,
    opts: {
      bearer?: string
      body?: unknown
      freshSocket?: boolean
      gatewayDescriptor?: BackendJsonDescriptor
      headers?: Record<string, string>
      method?: string
      /** Auth-proxy mode: a redirect is a sign-in bounce, not JSON. */
      proxySession?: boolean
      timeoutMs?: number
      upload?: unknown
    }
  ) => Promise<unknown>
  fetchJsonViaOauthSession: (
    url: string,
    opts: {
      body?: unknown
      freshSocket?: boolean
      headers?: Record<string, string>
      method?: string
      /** Auth-proxy mode: a redirect is a sign-in bounce, and no OAuth window recovery applies. */
      proxySession?: boolean
      timeoutMs?: number
    }
  ) => Promise<unknown>
  /** Explicit Cookie header from an auth-proxy connection's session partition. */
  proxyCookieHeader?: (url: string) => Promise<string | null>
}

/** Recheck after alias translation and on every redial, using the exact descriptor about to receive the body. */
async function checkPausedRoute(path: string, read: (path: string) => Promise<unknown>) {
  const { pathname, searchParams } = new URL(path, 'http://hermes.local')
  const expected = searchParams.get('expected_profile')
  const install = searchParams.get('expected_install')
  const profile = searchParams.get('profile')?.trim().toLowerCase()

  if (!expected || !install || profile !== expected) {
    throw new Error('The routine no longer routes to the selected agent.')
  }

  const target = await read(`${pathname}?profile=${encodeURIComponent(profile)}`) as { install_id?: string; profile?: string }

  if (target?.install_id !== install || target.profile !== expected) {
    throw new Error('The routine no longer routes to the selected machine or agent.')
  }
}

async function fetchProxyJsonForBackend(
  deps: BackendJsonTransportDeps,
  descriptor: BackendJsonDescriptor,
  url: string,
  opts: BackendFetchOptions
): Promise<unknown> {
  const { body, freshSocket, method, timeoutMs } = opts
  const token = typeof descriptor.token === 'string' && descriptor.token ? descriptor.token : ''
  const headers: Record<string, string> = {
    ...(descriptor.headers || {}),
    ...(token ? { 'X-Hermes-Session-Token': token } : {})
  }

  if (opts.upload) {
    const hasCookie = headers.Cookie !== undefined || headers.cookie !== undefined
    const cookie = hasCookie ? '' : (await deps.proxyCookieHeader?.(url)) || ''

    return deps.fetchJson(url, token || null, {
      body,
      freshSocket,
      headers: { ...headers, ...(cookie ? { Cookie: cookie } : {}) },
      method,
      proxySession: true,
      timeoutMs,
      upload: opts.upload
    })
  }

  return deps.fetchJsonViaOauthSession(url, {
    body,
    freshSocket,
    headers,
    method,
    proxySession: true,
    timeoutMs
  })
}

async function maybeCheckPausedPost(
  descriptor: any,
  path: string,
  opts: BackendFetchOptions,
  read: (descriptor: any, path: string, opts: BackendFetchOptions) => Promise<any>
): Promise<void> {
  if (opts.method !== 'POST' || !path.startsWith('/api/cron/jobs/paused/')) {
    return
  }

  await checkPausedRoute(path, probe => read(descriptor, probe, { timeoutMs: opts.timeoutMs }))
}

/**
 * Shared REST transport for resolved backend descriptors. Attaches
 * `descriptor.headers` and (when present) `gatewayDescriptor` on every
 * native-gateway / token call, and carries `descriptor.headers` through both
 * bearer and cookie legs of OAuth fallback (#112072).
 */
export function createBackendJsonFetcher(deps: BackendJsonTransportDeps) {
  async function fetchJsonForBackend(
    descriptor: any,
    path: string,
    opts: BackendFetchOptions = {}
  ): Promise<any> {
    const url = joinBackendApiUrl(descriptor.baseUrl, path)

    await maybeCheckPausedPost(descriptor, path, opts, fetchJsonForBackend)

    // A native grant names one profile and the gateway refuses `all`: assemble the unified
    // session lists, project tree and PR scan from one read per profile, each carrying that
    // profile's own grant.
    if (descriptor.gatewayEndpoint && !opts.profileScoped) {
      const sessions = isAllProfilesSessionListRequest(opts.method, path)

      if (sessions || isAllProfilesAggregateRequest(opts.method, path)) {
        const listing = (await fetchJsonForBackend(descriptor, '/api/profiles', { timeoutMs: opts.timeoutMs })) as {
          profiles?: Array<{ name?: unknown }>
        }

        const profiles = (Array.isArray(listing?.profiles) ? listing.profiles : [])
          .map(profile => profile?.name)
          .filter((name): name is string => typeof name === 'string' && name.length > 0)

        const readProfile = (_profile: string, scoped: string) =>
          fetchJsonForBackend(descriptor, scoped, {
            body: opts.body,
            method: opts.method,
            profileScoped: true,
            timeoutMs: opts.timeoutMs
          })

        return sessions
          ? fetchAllProfilesSessionsPerProfile(path, profiles, readProfile)
          : fetchAllProfilesAggregatePerProfile(path, profiles, readProfile)
      }
    }

    if (descriptor.authMode === 'oauth') {
      const { body, freshSocket, method, timeoutMs } = opts
      const options = { body, freshSocket, headers: descriptor.headers, method, timeoutMs }

      // The bearer leg is fetchJson, which carries multipart; the cookie leg rides electron.net with
      // JSON headers only, so an upload there fails loudly rather than corrupting the file.
      return requestWithOauthFallback(descriptor.baseUrl, {
        ensureNativeAccessToken: deps.ensureNativeAccessToken,
        requestWithBearer: (bearer: string) => deps.fetchJson(url, null, { ...options, bearer, upload: opts.upload }),
        requestWithCookie: async () => {
          if (opts.upload) {
            throw new Error('File uploads are not supported against OAuth-gated remote backends yet.')
          }

          return deps.fetchJsonViaOauthSession(url, options)
        }
      })
    }

    if (descriptor.authMode === 'proxy') {
      return fetchProxyJsonForBackend(deps, descriptor, url, opts)
    }

    return deps.fetchJson(url, descriptor.token, {
      body: opts.body,
      freshSocket: opts.freshSocket,
      gatewayDescriptor: descriptor.gatewayEndpoint ? descriptor : undefined,
      headers: descriptor.headers,
      method: opts.method,
      timeoutMs: opts.timeoutMs,
      upload: opts.upload
    })
  }

  return fetchJsonForBackend
}
