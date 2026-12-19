/**
 * Auth-proxy helpers: cookie injection for renderer WebSockets, credentialed
 * liveness probes, partition clearing, and captured-token persistence.
 *
 * Kept free of `electron` imports so the decisions unit-test in the electron
 * vitest project; main.ts injects sessions, electronNet.request and storage.
 */

import {
  modeIsRemoteLike,
  normAuthMode,
  remoteRequestMatchesBaseUrl,
  sameRemoteBaseUrl
} from './connection-config'
import { LEGACY_OAUTH_PARTITION } from './oauth-partition'
import { cookiePathMatches, type RemoteSessionCookieStore } from './remote-session-cookies'

export interface ProxyAuthIdentity {
  connectionId?: string | null
  pendingAuthMode?: string
  pendingKind?: string
}

export interface CookieLike {
  domain?: unknown
  hostOnly?: unknown
  name?: unknown
  path?: unknown
  secure?: unknown
  value?: unknown
}

export interface CookieSessionLike {
  cookies: {
    get(filter?: Record<string, unknown>): Promise<CookieLike[]>
    remove(url: string, name: string): Promise<void>
  }
  clearStorageData?: (options?: unknown) => Promise<void> | void
}

export interface ProxyNetRequestLike {
  on(event: string, listener: (...args: any[]) => void): unknown
  setHeader(name: string, value: string): void
  abort(): void
  end(): void
}

export interface ProxyNetResponseLike {
  statusCode?: number
  headers?: Record<string, unknown>
  on(event: string, listener: (...args: any[]) => void): unknown
}

export type ProxyNetRequestFactory = (options: {
  method: 'GET'
  redirect: 'manual'
  session: unknown
  url: string
  useSessionCookies: true
}) => ProxyNetRequestLike

export interface ProxyProbeDeps {
  mirror: Pick<RemoteSessionCookieStore, 'recordFromJar'>
  request: ProxyNetRequestFactory
  timeoutMs?: number
}

export interface SessionLookupDeps {
  getSessionForUrl: (url: string, identity?: ProxyAuthIdentity) => CookieSessionLike | null
  mirror: Pick<RemoteSessionCookieStore, 'clear' | 'cookieHeaderFor' | 'recordFromJar'>
  resolvePartitionForUrl: (url: string, identity?: ProxyAuthIdentity) => string
}

function proxyConfigEntries(config: any): Array<{ authMode: unknown; url: unknown }> {
  if (!config || typeof config !== 'object') {
    return []
  }

  const entries: Array<{ authMode: unknown; url: unknown }> = []

  if (modeIsRemoteLike(config.mode) && config.remote && typeof config.remote === 'object') {
    entries.push({ authMode: config.remote.authMode, url: config.remote.url })
  }

  for (const entry of Object.values(config.profiles || {})) {
    if (entry && typeof entry === 'object' && modeIsRemoteLike((entry as any).mode)) {
      entries.push({ authMode: (entry as any).authMode, url: (entry as any).url })
    }
  }

  return entries
}

/** Gateway base URLs of every configured auth-proxy connection matching `requestUrl`. */
export function matchingProxyBaseUrls(requestUrl: string, registry: any, config: any): string[] {
  const bases: string[] = []
  const add = (url: unknown, authMode: unknown) => {
    if (normAuthMode(authMode) === 'proxy' && typeof url === 'string' && remoteRequestMatchesBaseUrl(requestUrl, url)) {
      bases.push(url)
    }
  }

  for (const entry of registry?.connections || []) {
    if (entry && (entry.kind === 'remote' || entry.kind === 'cloud')) {
      add(entry.url, entry.authMode)
    }
  }

  for (const entry of proxyConfigEntries(config)) {
    add(entry.url, entry.authMode)
  }

  return bases
}

export function isProxyConnectionUrl(requestUrl: string, registry: any, config: any): boolean {
  return matchingProxyBaseUrls(requestUrl, registry, config).length > 0
}

/** Gateway WEBSOCKET routes beside `/api/ws` that renderer code dials directly. */
const PROXY_WS_SUFFIXES = new Set([
  '/api/audio/speak-stream',
  '/api/audio/transcribe-stream',
  '/api/display/ws',
  '/api/host-terminal',
  '/api/pty',
  '/api/console',
  '/api/pub',
  '/api/events'
])

function relativeProxyPath(requestUrl: string, baseUrl: string): string | null {
  if (!remoteRequestMatchesBaseUrl(requestUrl, baseUrl)) {
    return null
  }

  try {
    const request = new URL(requestUrl)
    const base = new URL(baseUrl)
    const basePath = base.pathname.replace(/\/+$/, '')

    if (!basePath) {
      return request.pathname
    }

    return request.pathname === basePath ? '/' : request.pathname.slice(basePath.length)
  } catch {
    return null
  }
}

/** True when `requestUrl` is a legitimate gateway WebSocket URL for a proxy connection. */
export function isAllowedProxyWebSocketUrl(
  requestUrl: string,
  options: { config: any; isIssuedWsUrl: (url: string) => boolean; registry: any }
): boolean {
  for (const baseUrl of matchingProxyBaseUrls(requestUrl, options.registry, options.config)) {
    const relative = relativeProxyPath(requestUrl, baseUrl)

    if (!relative) {
      continue
    }

    if (relative === '/api/ws') {
      if (options.isIssuedWsUrl(requestUrl)) {
        return true
      }

      continue
    }

    if (relative.startsWith('/api/plugins/') || relative.startsWith('/api/relay/') || PROXY_WS_SUFFIXES.has(relative)) {
      return true
    }
  }

  return false
}

export interface RendererRequestFrameLike {
  /** Direct child frames (Electron WebFrameMain.frames); present on the main frame. */
  frames?: unknown[]
  origin?: unknown
  parent?: unknown
  top?: unknown
  url?: unknown
}

export interface RendererWebContentsLike {
  id?: number
  isDestroyed?: () => boolean
  mainFrame?: RendererRequestFrameLike | null
}

export interface RendererRequestDetails {
  frame?: RendererRequestFrameLike | null
  initiatorOrigin?: string | null
  resourceType?: string
  url: string
  webContents?: RendererWebContentsLike | null
  webContentsId?: number
}

/** Resolve `details.webContents` via webContents.fromId when Electron omitted the object. */
export function withResolvedRendererWebContents(
  details: RendererRequestDetails,
  webContentsById: (id: number) => RendererWebContentsLike | null | undefined
): RendererRequestDetails {
  if (details.webContents || details.webContentsId === undefined) {
    return details
  }

  const webContents = webContentsById(details.webContentsId)

  return webContents ? { ...details, webContents } : details
}

function frameMatchesAppUrl(frame: RendererRequestFrameLike, isAppUrl?: (url: string) => boolean): boolean {
  if (!isAppUrl) {
    return true
  }

  return typeof frame.url === 'string' && frame.url.length > 0 && isAppUrl(frame.url)
}

function topFrameFallbackMatches(
  details: RendererRequestDetails,
  mainFrame: RendererRequestFrameLike,
  isAppUrl: ((url: string) => boolean) | undefined,
  isIssuedWsUrl?: (url: string) => boolean
): boolean {
  if (!frameMatchesAppUrl(mainFrame, isAppUrl)) {
    return false
  }

  const origin =
    details.initiatorOrigin === null || details.initiatorOrigin === undefined ? '' : String(details.initiatorOrigin)
  const frameOrigin = typeof mainFrame.origin === 'string' ? mainFrame.origin : ''

  if (origin && origin !== 'null') {
    return frameOrigin ? origin === frameOrigin : true
  }

  const hasSubframes = Array.isArray(mainFrame.frames) && mainFrame.frames.length > 0

  if (!hasSubframes) {
    return true
  }

  if (origin === 'null' && frameOrigin && frameOrigin !== 'null') {
    return false
  }

  return isIssuedWsUrl?.(details.url) === true
}

/**
 * Only a WebSocket upgrade from the app's own top-level frame may carry proxy
 * cookies. Electron normally populates `details.frame`; when it is missing or
 * null we resolve `details.webContents`/webContentsId and require the app's
 * mainFrame, matching `initiatorOrigin` (opaque subframe origins rejected; an
 * ambiguous request with child frames requires an issued URL).
 */
export function isAppTopLevelWebSocketRequest(
  details: RendererRequestDetails,
  isAppUrl?: (url: string) => boolean,
  isIssuedWsUrl?: (url: string) => boolean
): boolean {
  if (String(details.resourceType || '').toLowerCase() !== 'websocket') {
    return false
  }

  const webContents = details.webContents
  const unusable = webContents && typeof webContents.isDestroyed === 'function' && webContents.isDestroyed()
  const mainFrame = !unusable ? webContents?.mainFrame ?? null : null
  const frame = details.frame

  if (frame) {
    if (frame.parent !== null) {
      return false
    }

    if (frame.top !== undefined && frame.top !== frame) {
      return false
    }

    if (webContents && mainFrame !== undefined && mainFrame !== frame) {
      return false
    }

    return frameMatchesAppUrl(frame, isAppUrl)
  }

  if (!mainFrame) {
    return false
  }

  return topFrameFallbackMatches(details, mainFrame, isAppUrl, isIssuedWsUrl)
}

function hasHeader(headers: Record<string, string>, name: string): boolean {
  const lower = name.toLowerCase()

  return Object.keys(headers).some(key => key.toLowerCase() === lower)
}

/**
 * Remote headers for a renderer request, adding an auth-proxy `Cookie` only on
 * a top-level app WebSocket upgrade to an issued `/api/ws` or sibling/plugin
 * gateway WebSocket path.
 */
export function proxyCookieHeadersForRendererRequest(
  details: RendererRequestDetails,
  options: {
    /** Snapshot or lazy reader; only read for a qualifying top-level WebSocket request. */
    config: any | (() => any)
    cookieHeaderForUrl: (url: string) => string
    headersForUrl: (url: string) => Record<string, string>
    isAppUrl?: (url: string) => boolean
    isIssuedWsUrl: (url: string) => boolean
    registry: any | (() => any)
  }
): Record<string, string> {
  const headers = options.headersForUrl(details.url)

  if (hasHeader(headers, 'cookie')) {
    return headers
  }

  if (!isAppTopLevelWebSocketRequest(details, options.isAppUrl, options.isIssuedWsUrl)) {
    return headers
  }

  const config = typeof options.config === 'function' ? options.config() : options.config
  const registry = typeof options.registry === 'function' ? options.registry() : options.registry

  if (!isAllowedProxyWebSocketUrl(details.url, { config, isIssuedWsUrl: options.isIssuedWsUrl, registry })) {
    return headers
  }

  const cookie = options.cookieHeaderForUrl(details.url)

  return cookie ? { ...headers, Cookie: cookie } : headers
}

/** Explicit Cookie header from one partition's jar for `url`, recording what was sent into the mirror. */
export async function cookieHeaderFromJar(
  sess: CookieSessionLike | null,
  partition: string,
  url: string,
  mirror: Pick<RemoteSessionCookieStore, 'recordFromJar'>
): Promise<string> {
  if (!sess) {
    return ''
  }

  try {
    const cookies = await sess.cookies.get({ url })
    const pairs = cookies.filter(
      cookie =>
        cookie &&
        typeof cookie.name === 'string' &&
        cookie.name &&
        typeof cookie.value === 'string' &&
        cookie.value
    )

    if (pairs.length) {
      mirror.recordFromJar(partition, url, pairs)
    }

    return pairs.map(cookie => `${String(cookie.name)}=${String(cookie.value)}`).join('; ')
  } catch {
    return ''
  }
}

export async function sessionCookieHeaderForUrl(
  url: string,
  identity: ProxyAuthIdentity,
  deps: SessionLookupDeps
): Promise<string> {
  const partition = deps.resolvePartitionForUrl(url, identity)
  const sess = deps.getSessionForUrl(url, identity)

  return cookieHeaderFromJar(sess, partition, url, deps.mirror)
}

export async function sessionCookieHeaderForBaseUrl(
  baseUrl: string,
  identity: ProxyAuthIdentity,
  deps: SessionLookupDeps
): Promise<string> {
  const base = String(baseUrl).replace(/\/+$/, '')
  const partition = deps.resolvePartitionForUrl(base, identity)
  const sess = deps.getSessionForUrl(base, identity)

  return cookieHeaderFromJar(sess, partition, `${base}/api/ws`, deps.mirror)
}

export function extendedSessionCookieHeader(
  url: string,
  identity: ProxyAuthIdentity,
  deps: Pick<SessionLookupDeps, 'mirror' | 'resolvePartitionForUrl'>
): string {
  const partition = deps.resolvePartitionForUrl(url, identity)

  return deps.mirror.cookieHeaderFor(partition, url) || ''
}

export async function captureRemoteSessionCookiesIntoMirror(
  sess: CookieSessionLike | null,
  partition: string,
  url: string,
  deps: { log: (message: string) => void; mirror: Pick<RemoteSessionCookieStore, 'recordFromJar'> }
): Promise<void> {
  if (!sess || !partition) {
    return
  }

  try {
    deps.mirror.recordFromJar(partition, url, await sess.cookies.get({ url }))
  } catch (error) {
    deps.log(`Remote session cookie mirror capture failed: ${String(error)}`)
  }
}

/** Replace the partition/origin mirror with the jar's current cookies (drops stale/expired/chunked ones). */
export async function refreshProxyCookieMirror(
  baseUrl: string,
  identity: ProxyAuthIdentity,
  deps: SessionLookupDeps & { log: (message: string) => void }
): Promise<void> {
  const partition = deps.resolvePartitionForUrl(baseUrl, identity)
  const sess = deps.getSessionForUrl(baseUrl, identity)

  if (!sess) {
    return
  }

  const apiUrl = `${String(baseUrl).replace(/\/+$/, '')}/api/ws`

  deps.mirror.clear(partition, apiUrl)
  await captureRemoteSessionCookiesIntoMirror(sess, partition, apiUrl, deps)
}

/** One GET through a session partition without following redirects; 2xx JSON is authenticated. */
export function probeProxyJson(
  url: string,
  sess: CookieSessionLike,
  partition: string,
  deps: ProxyProbeDeps
): Promise<{ ok: boolean; status: number }> {
  return new Promise(resolve => {
    let settled = false
    let timer: ReturnType<typeof setTimeout> | null = null
    const request = deps.request({
      method: 'GET',
      redirect: 'manual',
      session: sess,
      url,
      useSessionCookies: true
    })

    const finish = (status: number, ok = false) => {
      if (settled) {
        return
      }

      settled = true

      if (timer) {
        clearTimeout(timer)
      }

      try {
        request.abort()
      } catch {
        // already finished
      }

      resolve({ ok, status })
    }

    request.on('redirect', (statusCode: number) => finish(Number(statusCode) || 302, false))
    timer = setTimeout(() => finish(0), deps.timeoutMs ?? 5_000)

    void cookieHeaderFromJar(sess, partition, url, deps.mirror).then(cookie => {
      if (settled) {
        return
      }

      if (cookie) {
        request.setHeader('Cookie', cookie)
      }

      request.on('response', (res: ProxyNetResponseLike) => {
        const status = res.statusCode || 0
        const contentType = String(res.headers?.['content-type'] || res.headers?.['Content-Type'] || '').toLowerCase()

        res.on('data', () => {})
        res.on('end', () => finish(status, status >= 200 && status < 300 && contentType.includes('application/json')))
        res.on('error', () => finish(status, false))
      })
      request.on('error', () => finish(0, false))
      request.end()
    })
  })
}

/** The window's partition verifies the proxy sign-in; only a 2xx JSON response settles it. */
export async function verifyProxyAuthentication(
  baseUrl: string,
  sess: CookieSessionLike | null,
  partition: string,
  deps: ProxyProbeDeps
): Promise<boolean> {
  if (!sess) {
    return false
  }

  const base = String(baseUrl).replace(/\/+$/, '')
  const health = await probeProxyJson(`${base}/api/health`, sess, partition, deps)

  if (health.ok) {
    return true
  }

  // Older backends without /api/health answer 404 on a credentialed request.
  if (health.status !== 404) {
    return false
  }

  return (await probeProxyJson(`${base}/api/status`, sess, partition, deps)).ok
}

/**
 * Signed-in liveness for auth-proxy mode comes from a credentialed probe, not
 * cookie presence: proxies set state/CSRF cookies on unauthenticated redirects.
 * Transport failure reads as not signed in rather than a false positive.
 */
export async function hasLiveProxySession(
  baseUrl: string,
  identity: ProxyAuthIdentity,
  deps: SessionLookupDeps & ProxyProbeDeps
): Promise<boolean> {
  const partition = deps.resolvePartitionForUrl(baseUrl, identity)
  const sess = deps.getSessionForUrl(baseUrl, identity)

  if (!sess) {
    return false
  }

  return verifyProxyAuthentication(baseUrl, sess, partition, deps)
}

function cookieHostMatches(cookie: CookieLike, host: string): boolean {
  const raw = String(cookie.domain || '')
    .trim()
    .toLowerCase()
  const bare = raw.replace(/^\./, '')

  if (!bare) {
    return false
  }

  if (host === bare) {
    return true
  }

  const domainCookie = cookie.hostOnly === true ? false : raw.startsWith('.') || cookie.hostOnly === false

  return domainCookie && host.endsWith(`.${bare}`)
}

function cookieUrl(cookie: CookieLike, fallbackHost: string): string {
  const host = String(cookie.domain || fallbackHost).replace(/^\./, '') || fallbackHost
  const scheme = cookie.secure ? 'https' : 'http'

  return `${scheme}://${host}${String(cookie.path || '/')}`
}

function cookieRelevantToGateway(cookie: CookieLike, host: string, basePath: string): boolean {
  if (!cookieHostMatches(cookie, host)) {
    return false
  }

  if (basePath === '/') {
    return true
  }

  const cookiePath = String(cookie.path || '/')

  if (cookiePath === '/') {
    return true
  }

  if (cookiePathMatches(cookiePath, basePath)) {
    return true
  }

  return cookiePath.startsWith(`${basePath}/`)
}

/**
 * Clear a connection's cookie session. A connection-owned partition is wiped
 * whole (including IdP origins); the shared legacy partition removes only
 * cookies scoped to this gateway's host/path so other sign-ins survive.
 */
export async function clearOauthSessionPartition(options: {
  baseUrl: string
  mirror: Pick<RemoteSessionCookieStore, 'clear'>
  partition: string
  session: CookieSessionLike | null
}): Promise<boolean> {
  const { baseUrl, mirror, partition, session } = options
  const base = String(baseUrl || '').replace(/\/+$/, '')
  let parsed: URL | null = null

  if (base) {
    try {
      parsed = new URL(base)
    } catch {
      parsed = null
    }
  }

  if (partition !== LEGACY_OAUTH_PARTITION) {
    mirror.clear(partition)

    if (!session) {
      return false
    }

    try {
      if (typeof session.clearStorageData === 'function') {
        await session.clearStorageData()

        return true
      }

      const cookies = await session.cookies.get({})
      const fallbackHost = parsed?.hostname.toLowerCase() ?? ''
      const removed = await Promise.all(
        cookies.map(cookie =>
          session.cookies.remove(cookieUrl(cookie, fallbackHost), String(cookie.name)).then(
            () => true,
            () => false
          )
        )
      )

      return removed.every(Boolean)
    } catch {
      return false
    }
  }

  if (parsed) {
    mirror.clear(partition, base)
  } else {
    mirror.clear(partition)
  }

  if (!session) {
    return false
  }

  try {
    const cookies = await session.cookies.get({})
    const host = parsed?.hostname.toLowerCase() ?? ''
    const basePath = parsed ? parsed.pathname.replace(/\/+$/, '') || '/' : '/'
    const doomed = parsed ? cookies.filter(cookie => cookieRelevantToGateway(cookie, host, basePath)) : cookies
    const removed = await Promise.all(
      doomed.map(cookie =>
        session.cookies.remove(cookieUrl(cookie, host), String(cookie.name)).then(
          () => true,
          () => false
        )
      )
    )

    return removed.every(Boolean)
  } catch {
    return false
  }
}

function isProxyRemoteEntry(entry: any): boolean {
  return Boolean(
    entry && (entry.kind === 'remote' || entry.kind === 'cloud') && normAuthMode(entry.authMode) === 'proxy'
  )
}

export interface ProxyTokenMutationOptions {
  baseUrl: string
  /** New token to persist, or null to clear the captured token. */
  connectionId?: string | null
  decrypt: (secret: unknown) => string
  encrypt: (token: string) => unknown
  token: string | null
}

export function updateProxyTokenInRegistry(
  registry: any,
  options: ProxyTokenMutationOptions
): { changed: Array<{ after: any; before: any }>; registry: any } {
  const connections = Array.isArray(registry?.connections) ? registry.connections : []
  const targetId = typeof options.connectionId === 'string' ? options.connectionId.trim() : ''
  const changed: Array<{ after: any; before: any }> = []

  const nextConnections = connections.map((entry: any) => {
    if (!isProxyRemoteEntry(entry) || !sameRemoteBaseUrl(entry.url, options.baseUrl)) {
      return entry
    }

    if (targetId && entry.id !== targetId) {
      return entry
    }

    if (options.token === null) {
      if (entry.token === undefined) {
        return entry
      }

      const after = { ...entry }
      delete after.token
      changed.push({ after, before: entry })

      return after
    }

    if (options.decrypt(entry.token) === options.token) {
      return entry
    }

    const after = { ...entry, token: options.encrypt(options.token) }
    changed.push({ after, before: entry })

    return after
  })

  return {
    changed,
    registry: changed.length ? { ...registry, connections: nextConnections } : registry
  }
}

export function updateProxyTokenInConfig(
  config: any,
  options: Omit<ProxyTokenMutationOptions, 'connectionId'>
): { changed: { profiles: string[]; remote: boolean }; config: any } {
  if (!config || typeof config !== 'object') {
    return { changed: { profiles: [], remote: false }, config }
  }

  const apply = (entry: any): any => {
    if (!entry || typeof entry !== 'object' || normAuthMode(entry.authMode) !== 'proxy') {
      return entry
    }

    if (!sameRemoteBaseUrl(entry.url, options.baseUrl)) {
      return entry
    }

    if (options.token === null) {
      if (entry.token === undefined) {
        return entry
      }

      const next = { ...entry }
      delete next.token

      return next
    }

    if (options.decrypt(entry.token) === options.token) {
      return entry
    }

    return { ...entry, token: options.encrypt(options.token) }
  }

  let remote = config.remote
  let remoteChanged = false

  if (modeIsRemoteLike(config.mode) && remote && typeof remote === 'object') {
    remote = apply(remote)
    remoteChanged = remote !== config.remote
  }

  const profiles: Record<string, any> = { ...(config.profiles || {}) }
  const changedProfiles: string[] = []

  for (const [name, entry] of Object.entries(profiles)) {
    if (!entry || typeof entry !== 'object' || !modeIsRemoteLike((entry as any).mode)) {
      continue
    }

    const next = apply(entry)

    if (next !== entry) {
      profiles[name] = next
      changedProfiles.push(name)
    }
  }

  if (!remoteChanged && changedProfiles.length === 0) {
    return { changed: { profiles: [], remote: false }, config }
  }

  return {
    changed: { profiles: changedProfiles, remote: remoteChanged },
    config: {
      ...config,
      ...(remoteChanged ? { remote } : {}),
      ...(changedProfiles.length ? { profiles } : {})
    }
  }
}

/** Gated endpoint used by Connection Test to prove a captured proxy token is live. */
export const PROXY_TOKEN_CHECK_PATH = '/api/sessions?limit=1'

export async function verifyProxyConnectionTestToken(
  fetchForBackend: (descriptor: any, path: string, options?: any) => Promise<unknown>,
  target: { baseUrl: string; headers?: Record<string, string>; token: null | string }
): Promise<void> {
  if (!target.token) {
    return
  }

  await fetchForBackend(
    { authMode: 'proxy', baseUrl: target.baseUrl, headers: target.headers, token: target.token },
    PROXY_TOKEN_CHECK_PATH,
    { timeoutMs: 8_000 }
  )
}

export interface ProxyTokenChangeDeps {
  connectionDialFieldsChanged: (before: any, after: any) => boolean
  decrypt: (secret: unknown) => string
  encrypt: (token: string) => unknown
  invalidatePrimary: () => void
  isPrimaryProfile: (profile: string) => boolean
  log: (message: string) => void
  readConfig: () => any
  readRegistry: () => any
  recycleConnection: (connectionId: string) => Promise<void> | void
  stopPool: (profile: string) => Promise<void> | void
  writeConfig: (config: any) => void
  writeRegistry: (registry: any) => void
}

/** Persist or clear a captured proxy token on disk and recycle the affected live backends. */
export async function applyProxyTokenChange(
  baseUrl: string,
  token: string | null,
  connectionId: string | null | undefined,
  deps: ProxyTokenChangeDeps
): Promise<void> {
  try {
    const registry = deps.readRegistry()
    const result = updateProxyTokenInRegistry(registry, {
      baseUrl,
      connectionId,
      decrypt: deps.decrypt,
      encrypt: deps.encrypt,
      token
    })

    if (result.changed.length) {
      deps.writeRegistry(result.registry)
      const primaryId = typeof registry?.primary === 'string' ? registry.primary : ''
      let primaryChanged = false

      for (const { after, before } of result.changed) {
        if (deps.connectionDialFieldsChanged(before, after)) {
          await deps.recycleConnection(after.id)
        }

        if (after.id === primaryId) {
          primaryChanged = true
        }
      }

      if (primaryChanged) {
        deps.invalidatePrimary()
      }
    }
  } catch (error) {
    deps.log(`[auth-proxy] could not update the saved registry token: ${String(error)}`)
  }

  try {
    const config = deps.readConfig()
    const result = updateProxyTokenInConfig(config, {
      baseUrl,
      decrypt: deps.decrypt,
      encrypt: deps.encrypt,
      token
    })

    if (result.changed.remote || result.changed.profiles.length) {
      deps.writeConfig(result.config)
      let primaryChanged = result.changed.remote && modeIsRemoteLike(result.config.mode)

      for (const profile of result.changed.profiles) {
        if (deps.isPrimaryProfile(profile)) {
          primaryChanged = true
        } else {
          await deps.stopPool(profile)
        }
      }

      if (primaryChanged) {
        deps.invalidatePrimary()
      }
    }
  } catch (error) {
    deps.log(`[auth-proxy] could not update the saved connection token: ${String(error)}`)
  }
}
