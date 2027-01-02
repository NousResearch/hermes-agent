import { BROWSER_NATIVE_DIAL, buildHermesWebSocketUrl, cloudSignInIpcFacts, normalizeBasePath } from '@hermes/shared'

import type { HermesApiRequest } from '@/global'
import { ImportReplyLost, TransferTargetChanged } from '@/lib/agent-transfer'
import { readWebappSession, webappSignInRequired } from '@/lib/browser-launch-session'
import { announceCloudSignIn, cloudSignInWording } from '@/lib/cloud-signin-refusal'
import { type BrowserHostGlobals, hasBrowserHostBootstrap } from '@/lib/platform'

import { createSessionListSync } from '../../electron/session-list-sync'
import { wantsListSync } from '../../electron/session-list-sync-mark'

export interface BrowserBootstrap {
  authRequired: boolean
  basePath: string
  /** Webapp on an unauthenticated bind: the operator's launch link is the only credential source. */
  privateSession: boolean
  token: string
}

const SESSION_HEADER = 'X-Hermes-Session-Token'
const DEFAULT_TIMEOUT_MS = 30_000
// Exceeds Cloud's 15s webappWakeBudget so waking instances are not aborted early.
export const GATEWAY_TICKET_MINT_TIMEOUT_MS = 20_000
const REAUTH_EVENT = 'hermes:browser-reauth-required'

export class BrowserApiError extends Error {
  readonly body: string
  readonly status: number
  readonly statusText: string

  constructor(status: number, body: string, statusText = '') {
    super(`${status}: ${body || statusText}`)
    this.name = 'BrowserApiError'
    this.status = status
    this.statusText = statusText
    this.body = body
  }
}

/**
 * The serving gateway's relay refused a Hermes Cloud machine because this Hermes's Nous login
 * cannot open it (409 `cloud_signin_required`): only a new Nous sign-in helps. Still an HTTP error
 * (callers that read a 409 keep reading it), worded for its cause instead of the raw body. The
 * app installs that wording: this module loads before the app (the Webapp's preferences read), so it
 * must not import the translations.
 */
export class CloudSignInRequiredError extends BrowserApiError {
  /** Offered to the user as the sign-in prompt (a request the user made); a background read is not. */
  announced = false

  constructor(
    readonly connectionId: string,
    readonly reason = '',
    body = ''
  ) {
    super(409, body)
    this.message = cloudSignInWording(reason) ?? this.message
    this.name = 'CloudSignInRequiredError'
  }
}

const CLOUD_SIGNIN_REQUIRED = 'cloud_signin_required'
/** Set by the serving gateway's relay on ITS OWN refusals only, never on a machine's forwarded
 *  answer (the relay keeps a fixed allow-list of upstream headers; webapp_relay_proxy.RELAY_REFUSAL_HEADER). */
const RELAY_REFUSAL_HEADER = 'x-hermes-relay-refusal'

/** The refusal a `cloud_signin_required` body names, or null for any other body. */
function refusalFromBody(text: string): CloudSignInRequiredError | null {
  let parsed: { connection_id?: unknown; error?: unknown; reason?: unknown } | null

  try {
    parsed = JSON.parse(text)
  } catch {
    return null
  }

  if (parsed?.error !== CLOUD_SIGNIN_REQUIRED || typeof parsed.connection_id !== 'string') {
    return null
  }

  return new CloudSignInRequiredError(parsed.connection_id, String(parsed.reason ?? ''), text)
}

/** The typed refusal of a relay answer, or null; a user's request (*announce*) offers the prompt.
 *  Only the relay's own 409 counts: a machine's 409 with the same body is its content. */
function cloudSignInRefusal(response: Response, text: string, announce: boolean): CloudSignInRequiredError | null {
  const own = response.status === 409 && response.headers.get(RELAY_REFUSAL_HEADER) === CLOUD_SIGNIN_REQUIRED
  const refusal = own ? refusalFromBody(text) : null

  if (refusal && announce) {
    announceCloudSignIn(refusal)
  }

  return refusal
}

/**
 * The relayed Cloud machines whose Nous login the serving gateway's relay refused, by the relay's
 * base path. A background read (`passive`: the roster and Bots polls) of one is answered from its
 * refusal and never sent, so an open tab does not keep asking for a machine only a sign-in can open;
 * a request the user makes still goes, and the first one that gets through lifts the park.
 */
const parkedSignIns = new Map<string, CloudSignInRequiredError>()

/** *basePath* now names another target (its saved connection was edited or removed): its refusal
 *  was for the old one, so its background reads go out again. */
export function forgetParkedSignIn(basePath: string): void {
  parkedSignIns.delete(basePath)
}

/** Desktop main's structured refusal, typed once per rejection (its `announced` state sticks). */
const typedIpcRefusals = new WeakMap<object, CloudSignInRequiredError>()

/**
 * The one reader of a refused Nous login, for both shells: the typed error itself (the Webapp's
 * relay refusal), or Desktop main's structured IPC rejection (`@hermes/shared` cloud-signin-ipc).
 * Never text: a remote's error message or body that mentions the marker stays an ordinary error.
 */
export function cloudSignInRefusalOf(error: unknown): CloudSignInRequiredError | null {
  if (error instanceof CloudSignInRequiredError) {
    return error
  }

  const facts = error instanceof Error ? null : cloudSignInIpcFacts(error)

  if (!facts) {
    return null
  }

  const known = typedIpcRefusals.get(error as object)

  if (known) {
    return known
  }

  const refusal = new CloudSignInRequiredError(facts.connectionId, facts.reason, facts.detail)
  typedIpcRefusals.set(error as object, refusal)

  return refusal
}

/** The refusal *error* carries (`cloudSignInRefusalOf`), offered as the one sign-in prompt: for a
 *  request the user made, on either shell. Null for anything else. */
export function offerCloudSignInRefusal(error: unknown): CloudSignInRequiredError | null {
  const refusal = cloudSignInRefusalOf(error)

  if (refusal && !refusal.announced) {
    announceCloudSignIn(refusal)
  }

  return refusal
}

export class BrowserTimeoutError extends Error {
  readonly timeoutMs: number

  constructor(path: string, timeoutMs: number, options?: { cause?: unknown }) {
    super(`Request timed out after ${timeoutMs}ms: ${path}`, options)
    this.name = 'BrowserTimeoutError'
    this.timeoutMs = timeoutMs
  }
}

export class BrowserNetworkError extends Error {
  constructor(path: string, options?: { cause?: unknown }) {
    const detail = options?.cause instanceof Error && options.cause.message ? options.cause.message : ''
    super(detail ? `Network request failed for ${path}: ${detail}` : `Network request failed for ${path}`, options)
    this.name = 'BrowserNetworkError'
  }
}

function isAbortError(error: unknown): boolean {
  return (
    (typeof DOMException !== 'undefined' && error instanceof DOMException && error.name === 'AbortError') ||
    (typeof error === 'object' && error !== null && (error as { name?: unknown }).name === 'AbortError')
  )
}

function abortReason(signal: AbortSignal): unknown {
  return signal.reason ?? new DOMException('The operation was aborted.', 'AbortError')
}

function classifyFetchError(error: unknown, request: BrowserFetchRequest, timedOut: boolean): unknown {
  if (request.signal?.aborted) {
    return error
  }

  if (timedOut && request.timeoutMs !== undefined) {
    return new BrowserTimeoutError(request.path, request.timeoutMs, { cause: error })
  }

  if (isAbortError(error)) {
    return error
  }

  return new BrowserNetworkError(request.path, { cause: error })
}

function startRequestAbort(request: BrowserFetchRequest): {
  cleanup: () => void
  didTimeout: () => boolean
  signal: AbortSignal | undefined
} {
  if (request.timeoutMs === undefined && !request.signal) {
    return { cleanup: () => undefined, didTimeout: () => false, signal: undefined }
  }

  const controller = new AbortController()
  let timedOut = false
  const onCallerAbort = () => controller.abort(request.signal?.reason)

  if (request.signal) {
    request.signal.addEventListener('abort', onCallerAbort, { once: true })
  }

  const timeout =
    request.timeoutMs === undefined
      ? null
      : window.setTimeout(() => {
          timedOut = true
          controller.abort()
        }, request.timeoutMs)

  return {
    cleanup: () => {
      if (timeout !== null) {
        window.clearTimeout(timeout)
      }
      request.signal?.removeEventListener('abort', onCallerAbort)
    },
    didTimeout: () => timedOut,
    signal: controller.signal
  }
}

export class BrowserReauthRequiredError extends Error {
  readonly loginUrl: string
  readonly needsOauthLogin = true

  constructor(message: string, loginUrl: string) {
    super(message)
    this.name = 'BrowserReauthRequiredError'
    this.loginUrl = loginUrl
  }
}

export function browserBootstrap(): BrowserBootstrap | null {
  if (!hasBrowserHostBootstrap()) {
    return null
  }

  const win = window as Window & BrowserHostGlobals
  const authRequired = win.__HERMES_AUTH_REQUIRED__ === true
  const basePath = normalizeBasePath(win.__HERMES_BASE_PATH__)
  const privateSession = !authRequired && win.__HERMES_UI_SURFACE__ === 'webapp'
  const token = privateSession ? readWebappSession(basePath) : ''

  return {
    authRequired,
    basePath,
    privateSession,
    token
  }
}

export function endpointUrl(path: string, basePath: string, profile?: null | string): URL {
  const suffix = path.startsWith('/') ? path : `/${path}`
  const normalizedBase = normalizeBasePath(basePath)
  const url = new URL(`${normalizedBase}${suffix}`, window.location.origin)

  if (url.origin !== window.location.origin) {
    throw new Error('Hermes API paths must remain on the Webapp origin')
  }

  if (normalizedBase && url.pathname !== normalizedBase && !url.pathname.startsWith(`${normalizedBase}/`)) {
    throw new Error('Hermes API paths must remain inside the configured base path')
  }

  if (profile && !url.searchParams.has('profile')) {
    url.searchParams.set('profile', profile)
  }

  return url
}

/** A socket URL on this origin; its only credential is a one-use ticket, never the session token. */
export function websocketUrl(
  basePath: string,
  path: string,
  credential: { ticket?: string },
  profile?: null | string
): string {
  return buildHermesWebSocketUrl({
    authParam: credential.ticket ? ['ticket', credential.ticket] : undefined,
    basePath,
    params: profile ? { profile } : undefined,
    path
  })
}

function reauthError(bootstrap: BrowserBootstrap, response: Response, text: string): BrowserReauthRequiredError | null {
  if (!bootstrap.authRequired || response.status !== 401) {
    return null
  }

  let payload: { detail?: unknown; error?: unknown; login_url?: unknown } = {}

  try {
    payload = JSON.parse(text) as typeof payload
  } catch {
    return null
  }

  if (
    !['session_expired', 'unauthenticated'].includes(String(payload.error || '')) ||
    typeof payload.login_url !== 'string'
  ) {
    return null
  }

  let target: URL

  try {
    target = new URL(payload.login_url, window.location.origin)
  } catch {
    return null
  }

  if (target.origin !== window.location.origin) {
    return null
  }

  return new BrowserReauthRequiredError(
    `${String(payload.error)}: ${String(payload.detail || 'Unauthorized')}`,
    target.href
  )
}

export function navigateToBrowserLogin(error: BrowserReauthRequiredError): void {
  const event = new CustomEvent(REAUTH_EVENT, {
    cancelable: true,
    detail: { loginUrl: error.loginUrl }
  })

  if (window.dispatchEvent(event)) {
    window.location.assign(error.loginUrl)
  }
}

interface BrowserFetchRequest {
  body?: BodyInit
  headers?: HeadersInit
  method?: string
  path: string
  profile?: null | string
  signal?: AbortSignal
  timeoutMs?: number
}

function enforceResponseAuth(bootstrap: BrowserBootstrap, response: Response, text: string): void {
  if (!bootstrap.authRequired && response.status === 401) {
    throw webappSignInRequired()
  }

  const authError = reauthError(bootstrap, response, text)

  if (authError) {
    navigateToBrowserLogin(authError)
    throw authError
  }
}

async function performAuthenticatedFetch(
  bootstrap: BrowserBootstrap,
  request: BrowserFetchRequest
): Promise<{
  abort: ReturnType<typeof startRequestAbort>
  response: Response
}> {
  if (!bootstrap.authRequired && !bootstrap.token) {
    throw webappSignInRequired()
  }

  const url = endpointUrl(request.path, bootstrap.basePath, request.profile)

  if (request.signal?.aborted) {
    throw abortReason(request.signal)
  }

  const abort = startRequestAbort(request)
  const headers = new Headers(request.headers)

  if (bootstrap.token) {
    headers.set(SESSION_HEADER, bootstrap.token)
  }

  try {
    const response = await fetch(url, {
      body: request.body,
      credentials: 'same-origin',
      headers,
      method: request.method || 'GET',
      signal: abort.signal
    })

    return { abort, response }
  } catch (error) {
    abort.cleanup()
    throw classifyFetchError(error, request, abort.didTimeout())
  }
}

export async function browserFetch(
  bootstrap: BrowserBootstrap,
  request: BrowserFetchRequest
): Promise<{ response: Response; text: string }> {
  const { abort, response } = await performAuthenticatedFetch(bootstrap, request)

  try {
    let text: string

    try {
      text = await response.text()
    } catch (error) {
      if (
        response.status === 200 && !response.redirected && request.method === 'POST' &&
        (request.path === '/api/ops/transfer/restore' || request.path === '/api/ops/import') &&
        new Headers(request.headers).has('X-Hermes-Transfer-Url') &&
        response.headers.get('content-type')?.startsWith('application/json')
      ) {
        throw new ImportReplyLost('Import accepted but reply lost', { cause: error })
      }
      throw classifyFetchError(error, request, abort.didTimeout())
    }

    if (request.signal?.aborted) {
      throw abortReason(request.signal)
    }

    if (!response.ok) {
      enforceResponseAuth(bootstrap, response, text)
    }

    return { response, text }
  } finally {
    abort.cleanup()
  }
}

/** A gateway route's ok response and Blob body, sharing browserFetch's auth/reauth policy. */
export async function browserFetchBlobResponse(
  bootstrap: BrowserBootstrap,
  request: BrowserFetchRequest,
  options?: { validateResponse?: (response: Response) => void }
): Promise<{ blob: Blob; response: Response }> {
  const { abort, response } = await performAuthenticatedFetch(bootstrap, request)

  try {
    if (!response.ok) {
      let text: string

      try {
        text = await response.text()
      } catch (error) {
        throw classifyFetchError(error, request, abort.didTimeout())
      }

      if (request.signal?.aborted) {
        throw abortReason(request.signal)
      }

      enforceResponseAuth(bootstrap, response, text)
      throw new BrowserApiError(response.status, text, response.statusText)
    }

    options?.validateResponse?.(response)

    let blob: Blob

    try {
      blob = await response.blob()
    } catch (error) {
      throw classifyFetchError(error, request, abort.didTimeout())
    }

    if (request.signal?.aborted) {
      throw abortReason(request.signal)
    }

    return { blob, response }
  } finally {
    abort.cleanup()
  }
}

/** A gateway route's body as a Blob, for a download a ticketed link cannot reach. */
export async function browserFetchBlob(bootstrap: BrowserBootstrap, request: BrowserFetchRequest): Promise<Blob> {
  return (await browserFetchBlobResponse(bootstrap, request)).blob
}

/** An automatic dial refused because its Hermes Cloud machine sleeps: nothing was sent, so it was
 *  not woken. The dial parks until the user's own open, which wakes it. */
export class CloudMachineAsleepError extends Error {
  constructor(
    readonly connectionId: string,
    label: string
  ) {
    super(`The Hermes Cloud machine "${label}" is asleep; open it to wake it.`)
    this.name = 'CloudMachineAsleepError'
  }
}

/** Marks a background read; the relay answers `machine_asleep` instead of waking a sleeping machine. */
export const BACKGROUND_HEADER = 'X-Hermes-Background'

/** The relay's answer to a background read of a sleeping Hermes Cloud machine (nothing was sent). */
export function isMachineAsleep(error: unknown): boolean {
  if (!(error instanceof BrowserApiError) || error.status !== 409) {
    return false
  }

  try {
    return (JSON.parse(error.body) as { error?: unknown } | null)?.error === 'machine_asleep'
  } catch {
    return false
  }
}

const listSync = createSessionListSync()

export async function browserApi<T>(
  bootstrap: BrowserBootstrap,
  request: HermesApiRequest,
  options?: { signal?: AbortSignal }
): Promise<T> {
  if (wantsListSync(request.path) && (request.method || 'GET').toUpperCase() === 'GET') {
    const scoped =
      request.profile && request.path.startsWith('/api/sessions?') && !/[?&]profile=/.test(request.path)
        ? `${request.path}&profile=${encodeURIComponent(request.profile)}`
        : request.path

    return listSync.serve(`${bootstrap.basePath}|${bootstrap.token}`, scoped, path =>
      sendBrowserApi(bootstrap, { ...request, path }, options)
    )
  }

  return sendBrowserApi<T>(bootstrap, request, options)
}

async function sendBrowserApi<T>(
  bootstrap: BrowserBootstrap,
  request: HermesApiRequest,
  options?: { signal?: AbortSignal }
): Promise<T> {
  const headers = new Headers()
  let body: BodyInit | undefined

  if (request.expectedTransferUrl !== undefined) {
    if (!request.connectionId || !bootstrap.basePath.endsWith(`/api/relay/${encodeURIComponent(request.connectionId)}`)) {
      throw new TransferTargetChanged()
    }
    headers.set('X-Hermes-Transfer-Url', request.expectedTransferUrl)
  }

  if (request.upload) {
    const form = new FormData()

    const blob = new Blob([request.upload.bytes], {
      type: request.upload.contentType || 'application/octet-stream'
    })

    form.append('file', blob, request.upload.filename || 'file')
    body = form
  } else if (request.body !== undefined) {
    headers.set('Content-Type', 'application/json')
    body = JSON.stringify(request.body)
  }

  // A background read (no user asked for it): the serving gateway's relay does not wake a sleeping
  // Hermes Cloud machine for it (`webapp_relay_proxy.BACKGROUND_HEADER`).
  if (request.passive) {
    const parked = parkedSignIns.get(bootstrap.basePath)

    if (parked) {
      throw parked
    }

    headers.set(BACKGROUND_HEADER, '1')
  }

  const { response, text } = await browserFetch(bootstrap, {
    body,
    headers,
    method: request.method,
    path: request.path,
    profile: request.profile,
    signal: options?.signal,
    timeoutMs: request.timeoutMs ?? DEFAULT_TIMEOUT_MS
  })

  if (!response.ok) {
    if (response.status === 409 && response.headers.get(RELAY_REFUSAL_HEADER) === 'transfer_target_changed') {
      throw new TransferTargetChanged()
    }
    const refusal = cloudSignInRefusal(response, text, !request.passive)

    if (refusal) {
      parkedSignIns.set(bootstrap.basePath, refusal)

      throw refusal
    }

    throw new BrowserApiError(response.status, text, response.statusText)
  }

  parkedSignIns.delete(bootstrap.basePath)

  if (!text) {
    return null as T
  }

  if (/^\s*<(?:!doctype|html)/i.test(text)) {
    throw new Error(`Hermes API returned HTML for ${request.path}`)
  }

  return JSON.parse(text) as T
}

export interface FileEndpointQuery {
  path: string
  profile?: null | string
  session_id?: string
}

/**
 * Where each ticketed file URL reads. A download uses the workspace route native Desktop downloads
 * with, which reads an SSH-backed profile's files on that machine, like the file tree that lists
 * them; media plays through the managed stream route.
 */
export const FILE_ENDPOINTS = { download: '/api/fs/download', stream: '/api/files/stream' } as const

/**
 * URL for a download link or media element, which cannot send the session
 * header. Gated hosts authenticate it with the same-origin cookie. A token
 * session mints a ticket bound to this exact route and query: the session
 * token grants host shells, so it must never reach download history or a
 * copyable media address.
 */
export async function fileEndpointUrl(
  bootstrap: BrowserBootstrap,
  route: 'download' | 'stream',
  query: FileEndpointQuery
): Promise<URL> {
  const params = Object.fromEntries(Object.entries(query).filter(([, value]) => value)) as Record<string, string>
  const url = endpointUrl(FILE_ENDPOINTS[route], bootstrap.basePath)

  Object.entries(params).forEach(([key, value]) => url.searchParams.set(key, value))

  if (bootstrap.token) {
    const result = await browserApi<null | { ticket?: string }>(bootstrap, {
      body: { ...params, route },
      method: 'POST',
      path: '/api/files/ticket'
    })

    const ticket = String(result?.ticket || '')

    if (!ticket) {
      throw new Error('Hermes did not return a file ticket')
    }
    url.searchParams.set('ticket', ticket)
  }

  return url
}

/**
 * The sockets a Webapp page dials, each with a one-use ticket minted for that socket alone by an
 * authenticated request on this same origin (the session header on a loopback Webapp, the sign-in
 * cookie on a gated host), so the session token never rides a socket URL that logs, history and
 * proxies keep. Each maps to its name in `POST /api/webapp/socket-ticket?socket=`.
 */
const TICKET_SOCKETS = {
  '/api/audio/speak-stream': 'speak-stream',
  '/api/audio/transcribe-stream': 'transcribe-stream',
  '/api/host-terminal': 'host-terminal',
  '/api/ws': 'gateway'
} as const

export type TicketSocketPath = keyof typeof TICKET_SOCKETS
export type AudioSocketPath = '/api/audio/speak-stream' | '/api/audio/transcribe-stream'

/**
 * Socket *path*'s URL for one dial, carrying a ticket minted for it alone; a failed mint is the
 * reason to show. The gateway socket's mint also checks *profile*, and its `native_dial` makes the
 * client speak the gateway's canonical contract and move the ticket into the socket's subprotocol.
 */
export interface TicketedWebsocketUrlOptions {
  signal?: AbortSignal
  timeoutMs?: number
}

export async function ticketedWebsocketUrl(
  bootstrap: BrowserBootstrap,
  path: TicketSocketPath,
  profile?: null | string,
  options?: TicketedWebsocketUrlOptions
): Promise<string> {
  const gateway = path === '/api/ws'

  const result = await browserApi<null | { ticket?: string }>(
    bootstrap,
    {
      method: 'POST',
      path: `/api/webapp/socket-ticket?socket=${TICKET_SOCKETS[path]}`,
      profile: gateway ? profile : undefined,
      timeoutMs: options?.timeoutMs
    },
    options?.signal ? { signal: options.signal } : undefined
  )

  const ticket = String(result?.ticket || '').trim()

  if (!ticket) {
    throw new Error(`Hermes did not return a ticket for ${path}`)
  }

  if (!gateway) {
    return websocketUrl(bootstrap.basePath, path, { ticket }, profile)
  }

  const url = new URL(gatewaySocketUrl(bootstrap, profile))
  url.searchParams.set('ticket', ticket)

  return url.toString()
}

/** The credential-free canonical socket URL a browser connection descriptor reports. */
export function gatewaySocketUrl(bootstrap: BrowserBootstrap, profile?: null | string): string {
  const url = new URL(websocketUrl(bootstrap.basePath, '/api/ws', {}, profile))
  url.searchParams.set('native_dial', BROWSER_NATIVE_DIAL)

  return url.toString()
}
