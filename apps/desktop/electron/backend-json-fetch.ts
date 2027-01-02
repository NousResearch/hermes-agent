import { createHash } from 'node:crypto'

import type { BackendFetchOptions } from './api-transport'
import { joinBackendApiUrl } from './backend-api-url'
import { localFileJson, LocalFileUpload, sendLocalFile } from './local-file-upload'
import { requestWithOauthFallback } from './oauth-rest-request'
import {
  fetchAllProfilesAggregatePerProfile,
  fetchAllProfilesSessionsPerProfile,
  isAllProfilesAggregateRequest,
  isAllProfilesSessionListRequest
} from './profile-session-routing'
import { createSessionListSync } from './session-list-sync'
import { wantsListSync } from './session-list-sync-mark'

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
      remoteBackend?: boolean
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
      timeoutMs?: number
    }
  ) => Promise<unknown>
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

/** One backend as one caller reaches it: another address or credential is another backend. A restarted gateway
 *  at the same address keeps its windows; its tokens outlive the restart or come back as a reset. */
function listSyncBackend(descriptor: any): string {
  const endpoint = descriptor.gatewayEndpoint ?? {}
  const who = JSON.stringify([descriptor.token ?? '', descriptor.authMode ?? '', descriptor.headers ?? {}])
  const digest = createHash('sha256').update(who).digest('hex').slice(0, 16)

  return [descriptor.baseUrl, descriptor.connectionId ?? '', endpoint.profile_id ?? '', digest].join('|')
}

/**
 * Shared REST transport for resolved backend descriptors. Attaches
 * `descriptor.headers` and (when present) `gatewayDescriptor` on every
 * native-gateway / token call, and carries `descriptor.headers` through both
 * bearer and cookie legs of OAuth fallback (#112072).
 */
export function createBackendJsonFetcher(deps: BackendJsonTransportDeps) {
  const listSync = createSessionListSync()

  async function fetchJsonForBackend(
    descriptor: any,
    path: string,
    opts: BackendFetchOptions = {}
  ): Promise<any> {
    const url = joinBackendApiUrl(descriptor.baseUrl, path)
    const file = opts.upload instanceof LocalFileUpload ? opts.upload : null
    // The dial that produced this descriptor may have followed a switch of the primary.
    file?.assertDestination()

    // A local file's encoding depends on the gateway it reaches; any other upload goes out as given.
    const withUpload = (send: (upload: unknown) => Promise<unknown>) =>
      file ? sendLocalFile(file, send) : send(opts.upload)

    if (opts.method === 'POST' && path.startsWith('/api/cron/jobs/paused/')) {
      await checkPausedRoute(path, probe => fetchJsonForBackend(descriptor, probe, { timeoutMs: opts.timeoutMs }))
    }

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

    if (wantsListSync(path) && (opts.method || 'GET').toUpperCase() === 'GET') {
      return listSync.serve(listSyncBackend(descriptor), path, next => fetchJsonForBackend(descriptor, next, opts))
    }

    if (descriptor.authMode === 'oauth') {
      const { body, freshSocket, method, timeoutMs } = opts
      const options = { body, freshSocket, headers: descriptor.headers, method, timeoutMs }

      // The bearer leg is fetchJson, which carries multipart; the cookie leg rides electron.net with
      // JSON headers only, so an upload there fails loudly rather than corrupting the file.
      return requestWithOauthFallback(descriptor.baseUrl, {
        ensureNativeAccessToken: deps.ensureNativeAccessToken,
        requestWithBearer: (bearer: string) =>
          withUpload(upload =>
            deps.fetchJson(url, null, {
              ...options,
              bearer,
              remoteBackend: descriptor.mode === 'remote',
              upload
            })
          ),
        requestWithCookie: async () => {
          if (file) {
            return deps.fetchJsonViaOauthSession(url, { ...options, body: await localFileJson(file) })
          }

          if (opts.upload) {
            throw new Error('File uploads are not supported against OAuth-gated remote backends yet.')
          }

          return deps.fetchJsonViaOauthSession(url, options)
        }
      })
    }

    return withUpload(upload =>
      deps.fetchJson(url, descriptor.token, {
        body: opts.body,
        freshSocket: opts.freshSocket,
        gatewayDescriptor: descriptor.gatewayEndpoint ? descriptor : undefined,
        headers: descriptor.headers,
        method: opts.method,
        // An SSH backend is dialled through a loopback port forward; its descriptor marks it remote.
        remoteBackend: descriptor.mode === 'remote',
        timeoutMs: opts.timeoutMs,
        upload
      })
    )
  }

  return fetchJsonForBackend
}
