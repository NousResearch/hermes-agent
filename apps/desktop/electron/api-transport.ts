/**
 * Shared HTTP transport policy for the Electron main process's Hermes REST
 * helpers (fetchJson / fetchPublicJson / downloadViaTokenToFile).
 *
 * Two concerns live here so they can be unit-tested without Electron:
 *
 * 1. Connection-pooled keep-alive agents. Opening a fresh TCP socket per call
 *    is what produced the burst-traffic ECONNRESET storms (#92976): the
 *    backend closes idle keep-alive sockets and the next write on a reused
 *    raw socket dies with 'socket hang up'. JSON calls and streaming
 *    downloads get SEPARATE pools so a handful of long-lived download
 *    streams can never starve the small, latency-sensitive JSON calls out of
 *    the socket pool.
 *
 * 2. A retry policy that is safe for non-idempotent verbs. A transient
 *    transport error does NOT mean the server didn't process the request —
 *    an ECONNRESET can arrive after the backend already handled a POST
 *    (created the session, submitted the prompt) and merely lost the socket
 *    before the response was read. Blindly retrying every verb double-submits.
 *
 *    The rule implemented by shouldRetryRequest():
 *      - Idempotent verbs (GET / HEAD / OPTIONS) retry on any transient
 *        transport error — replaying them is harmless by definition.
 *      - Non-idempotent verbs (POST / PUT / PATCH / DELETE) retry ONLY when
 *        the request provably never reached the server:
 *          a) connection-establishment failures (ECONNREFUSED, ENOTFOUND,
 *             EAI_AGAIN, EHOSTUNREACH, ENETUNREACH) — no connection means no
 *             request; or
 *          b) a transient error thrown before we started flushing the
 *             request (requestState.bodySent === false).
 *        Anything ambiguous — ECONNRESET / EPIPE / 'socket hang up' after
 *        the body went out — is NOT retried; the error surfaces to the
 *        caller. When in doubt, don't retry a non-idempotent request.
 */

import { constants as bufferConstants } from 'node:buffer'
import crypto from 'node:crypto'
import http from 'node:http'
import https from 'node:https'
import zlib from 'node:zlib'

// JSON pool: many small concurrent calls (session lists, config, prompts).
const HTTP_JSON_AGENT = new http.Agent({ keepAlive: true, maxSockets: 50 })
const HTTPS_JSON_AGENT = new https.Agent({ keepAlive: true, maxSockets: 50 })

// Download pool: few long-lived streaming bodies. Isolated from the JSON pool
// so saturating it with large file downloads can't block interactive calls.
const HTTP_DOWNLOAD_AGENT = new http.Agent({ keepAlive: true, maxSockets: 8 })
const HTTPS_DOWNLOAD_AGENT = new https.Agent({ keepAlive: true, maxSockets: 8 })

// A keep-alive pool can hold a socket whose peer (an SSH forward channel)
// stalled mid-session: it stays open locally but never delivers, so the next
// reuse dies with 'socket hang up' or times out while the backend is healthy
// (#131765). A liveness confirmation asks for `freshSocket`: a one-shot,
// un-pooled agent, so the answer cannot come from a stale pool entry and the
// probe never queues behind bulk JSON traffic. Never use it for bulk calls.
function jsonAgentFor(protocol, freshSocket = false) {
  if (freshSocket) {
    return protocol === 'https:'
      ? new https.Agent({ keepAlive: false, maxSockets: 1 })
      : new http.Agent({ keepAlive: false, maxSockets: 1 })
  }

  return protocol === 'https:' ? HTTPS_JSON_AGENT : HTTP_JSON_AGENT
}

/** Per-call options of main.ts's fetchJsonForBackend. */
interface BackendFetchOptions {
  body?: unknown
  freshSocket?: boolean
  method?: string
  profileScoped?: boolean
  timeoutMs?: number
  upload?: unknown
}

function downloadAgentFor(protocol) {
  return protocol === 'https:' ? HTTPS_DOWNLOAD_AGENT : HTTP_DOWNLOAD_AGENT
}

// Close pooled sockets so lingering keep-alive connections can't hold the
// process open (or leak FDs) across quit. Wired to app 'will-quit' in main.ts.
function destroyKeepaliveAgents() {
  for (const agent of [HTTP_JSON_AGENT, HTTPS_JSON_AGENT, HTTP_DOWNLOAD_AGENT, HTTPS_DOWNLOAD_AGENT]) {
    agent.destroy()
  }

  jsonConditionalCache.clear()
}

// Transient transport errors: retry MAY be safe (subject to verb gating).
const TRANSIENT_CODES = new Set([
  'ECONNRESET',
  'ECONNREFUSED',
  'EPIPE',
  'ETIMEDOUT',
  'EAI_AGAIN',
  'ENOTFOUND',
  'EHOSTUNREACH',
  'ENETUNREACH'
])

// Errors that prove the request never reached the server: the TCP connection
// (or name resolution) failed outright, so nothing was submitted.
const NEVER_SENT_CODES = new Set(['ECONNREFUSED', 'ENOTFOUND', 'EAI_AGAIN', 'EHOSTUNREACH', 'ENETUNREACH'])

const IDEMPOTENT_METHODS = new Set(['GET', 'HEAD', 'OPTIONS'])

function isIdempotentMethod(method) {
  return IDEMPOTENT_METHODS.has(String(method || 'GET').toUpperCase())
}

function isTransientTransportError(error) {
  if (!error) {
    return false
  }

  if (TRANSIENT_CODES.has(error.code)) {
    return true
  }

  const msg = String(error.message || '')

  return msg.includes('socket hang up') || msg.includes('read ECONNRESET')
}

/**
 * The verb-gated retry decision.
 *
 * @param error        the transport error from the failed attempt
 * @param method       HTTP verb of the request ('GET', 'POST', ...)
 * @param requestState per-attempt state; requestState.bodySent is set true by
 *                     the caller just BEFORE the first byte of the request is
 *                     flushed, so a `false` here proves nothing went out.
 */
function shouldRetryRequest(error, method, requestState: any = {}) {
  if (!isTransientTransportError(error)) {
    return false
  }

  if (isIdempotentMethod(method)) {
    return true
  }

  // Non-idempotent: only when the request provably never reached the server.
  if (NEVER_SENT_CODES.has(error && error.code)) {
    return true
  }

  if (requestState.bodySent === false) {
    return true
  }

  // Ambiguous (reset/hang-up after the body was flushed): the server may have
  // processed it. Surface the error rather than risk a double submit.
  return false
}

/**
 * Run `makeAttempt` with bounded retries under the policy above.
 *
 * `makeAttempt(requestState)` must return a Promise and should set
 * `requestState.bodySent = true` immediately before flushing the request
 * (before the first req.write()/req.end()). Each attempt gets a fresh state
 * object initialized to { bodySent: false }.
 */
async function withRetry(makeAttempt, options: any = {}) {
  const method = String(options.method || 'GET').toUpperCase()
  const maxRetries = Number.isInteger(options.maxRetries) ? options.maxRetries : 2

  const delayFn =
    options.delayFn || (attempt => new Promise(r => setTimeout(r, Math.min(200 * Math.pow(2, attempt), 2000))))

  let lastError

  for (let attempt = 0; attempt <= maxRetries; attempt++) {
    const requestState = { bodySent: false }

    try {
      return await makeAttempt(requestState)
    } catch (error) {
      lastError = error

      if (attempt < maxRetries && shouldRetryRequest(error, method, requestState)) {
        await delayFn(attempt)

        continue
      }

      throw error
    }
  }

  throw lastError
}

/** The slice of a `ClientRequest` a wall-clock deadline needs. */
interface DeadlineRequest {
  destroy(error?: Error): void
}

interface RequestSettlers<T> {
  clear(): void
  reject(error: unknown): void
  resolve(value: T): void
}

/**
 * Give one request a wall-clock deadline and settle its promise at most once.
 *
 * `req.setTimeout(timeoutMs)` only starts once the agent hands the request a
 * socket: with the shared 50-socket JSON pool stalled behind unresponsive
 * peers, a QUEUED request never arms that idle timer and waits forever — a hung
 * gateway froze every caller (#HADESK-916). This timer starts at issue time,
 * destroys the request (which also drops it from the agent's queue) and rejects
 * directly: a queued request that never reached a socket does not reliably emit
 * 'error' when destroyed.
 *
 * The deadline, the response and a transport error all race, so the returned
 * pair settles once and clears the timer on the winner; a destroyed request's
 * later 'error' is swallowed.
 */
function withRequestDeadline<T>(
  req: DeadlineRequest,
  timeoutMs: number,
  resolve: (value: T) => void,
  reject: (error: unknown) => void
): RequestSettlers<T> {
  let settled = false
  let timer: ReturnType<typeof setTimeout> | null = null

  const clear = () => {
    if (timer !== null) {
      clearTimeout(timer)
      timer = null
    }
  }

  const settle =
    <V>(fn: (value: V) => void) =>
    (value: V) => {
      if (settled) {
        return
      }

      settled = true
      clear()
      fn(value)
    }

  const fail = settle(reject)

  timer = setTimeout(() => {
    // Worded "connecting" on purpose: isCloudColdStart reads this exact prefix
    // off the IPC-crossed message to park a sleeping Cloud machine instead of
    // reporting a failed dial (cloud-cold-start.ts).
    const error = new Error(`Timed out connecting to Hermes backend after ${timeoutMs}ms`)

    req.destroy(error)
    fail(error)
  }, timeoutMs)
  timer.unref?.()

  return { clear, reject: fail, resolve: settle(resolve) }
}

/**
 * The one error shape the REST helpers throw for an HTTP >= 400 response.
 *
 * `statusCode` is the structured contract every downstream classifier reads —
 * isGatewayAuthRejection (401/403 → reauth, never retried), isServerSideHttpError
 * (502/503/504 → Cloud-down), ensureNativeAccessToken's dead-refresh-token
 * check — and the "<status>: <body>" message keeps the legacy prefix readers
 * working. fetchJson used to build a bare Error here, so a native-bearer 401
 * reached the boot path as an anonymous transport failure: it was retried,
 * then classified as transient, and the renderer's boot-retry loop flickered
 * the Sign in overlay away (#95701). Shared by fetchJson, fetchPublicJson and
 * the OAuth-session fetch so the three paths cannot drift apart again.
 */
function httpStatusError(statusCode, text, statusMessage?) {
  const status = Number.isInteger(statusCode) && statusCode > 0 ? statusCode : 500
  const detail = String(text || statusMessage || '')
  const error: any = new Error(`${status}: ${detail}`)
  error.statusCode = status

  return error
}

/** Read side of httpStatusError: the HTTP status an error carries, NaN when it carries none. */
function readStatusCode(error: unknown): number {
  return Number(error && typeof error === 'object' ? (error as { statusCode?: unknown }).statusCode : NaN)
}

/**
 * The structured JSON body an httpStatusError carries after its "<status>: "
 * prefix, or null when the body was not a JSON object. NAS answers
 * `{ error: "<code>", ... }` on 4xx, and every reader of that code (the 409
 * org picker, the stale-team fallback) must parse the prefix the same way.
 */
function readJsonErrorBody(error: unknown): null | Record<string, unknown> {
  const message = error instanceof Error ? error.message : ''
  const start = message.indexOf('{')

  if (start < 0) {
    return null
  }

  try {
    const parsed: unknown = JSON.parse(message.slice(start))

    return parsed && typeof parsed === 'object' && !Array.isArray(parsed) ? (parsed as Record<string, unknown>) : null
  } catch {
    return null
  }
}

/**
 * Error for a JSON endpoint that did not answer JSON. A 2xx HTML body is the
 * SPA index.html for an unregistered /api path, and downstream capability
 * probes (isMissingHealthEndpointError, gateway-rpc) key on the "endpoint is
 * likely missing" wording. A 3xx (callers never follow redirects, whatever
 * the body) is the request being bounced elsewhere: an access proxy sending
 * it to its login page, or a scheme / trailing-slash redirect when the saved
 * URL is off by that much — so it must neither carry that wording nor blame
 * the backend, and it names the Location when the server sent one.
 */
function htmlResponseError(url: string, statusCode: unknown, location?: unknown) {
  const status = Number(statusCode)

  if (status >= 300 && status < 400) {
    const target = typeof location === 'string' && location.trim() ? location.trim() : null

    const hint = isSchemeOrSlashRedirect(url, target)
      ? 'The saved gateway URL differs from the server by scheme or trailing slash; update it to match.'
      : 'This is usually an authentication proxy in front of the gateway; check the saved token and extra gateway headers.'

    return new Error(
      `Expected JSON from ${url} but the request was redirected (status ${statusCode})${target ? ` to ${target}` : ''}. ${hint}`
    )
  }

  return new Error(
    `Expected JSON from ${url} but got HTML (status ${statusCode}). The endpoint is likely missing on the Hermes backend.`
  )
}

function isSchemeOrSlashRedirect(requestUrl: string, location: null | string): boolean {
  if (!location) {
    return false
  }

  try {
    const from = new URL(requestUrl)
    const to = new URL(location, requestUrl)
    const strip = (value: string) => value.replace(/\/+$/, '')

    return (
      from.host === to.host &&
      from.search === to.search &&
      (from.protocol !== to.protocol || from.pathname !== to.pathname) &&
      strip(from.pathname) === strip(to.pathname)
    )
  } catch {
    return false
  }
}

const ACCEPT_ENCODING_JSON = 'gzip, deflate, br'
// Match V8's UTF-8 string ceiling (~512 MiB) so large transcript pages that loaded
// uncompressed continue to load compressed while multi-GB bombs still fail safely.
const MAX_DECOMPRESSED_JSON_BYTES = bufferConstants.MAX_STRING_LENGTH

/** Loopback bytes are free, so a local backend is not asked to compress. An SSH backend is dialled
 *  through a 127.0.0.1 port forward; its descriptor marks it remote. */
function wantsCompressedJson(url: string, remoteBackend = false): boolean {
  const host = new URL(url).hostname

  return remoteBackend || !(host === 'localhost' || host === '[::1]' || host.startsWith('127.'))
}

type JsonCacheValue = null | boolean | number | string | JsonCacheValue[] | { [key: string]: JsonCacheValue }

interface ConditionalCacheEntry {
  body: string
  bytes: number
  etag: string
}

interface ConditionalRequestContext {
  enabled: boolean
  fallbackBody?: string
  fallbackEtag?: string
  scope: string
}

type NotModifiedResolution = { status: 'conflict' } | { status: 'hit'; value: JsonCacheValue } | { status: 'miss' }

class ConditionalCacheConflictError extends Error {
  constructor(url: string) {
    super(`Conditional cache conflict on 304 for ${url}`)
    this.name = 'ConditionalCacheConflictError'
  }
}
function headerValue(headers: Record<string, string | string[] | undefined>, name: string): string {
  const target = name.toLowerCase()

  for (const [key, value] of Object.entries(headers)) {
    if (key.toLowerCase() !== target) {
      continue
    }

    if (Array.isArray(value)) {
      return value[0] || ''
    }

    return typeof value === 'string' ? value : ''
  }

  return ''
}

function hasHeader(headers: Record<string, string | number | string[] | undefined>, name: string): boolean {
  const target = name.toLowerCase()

  return Object.keys(headers).some(key => key.toLowerCase() === target)
}

const ASYNC_DECODE_MIN_BYTES = 32 * 1024

function normalizeContentEncoding(contentEncoding?: string | string[]): string {
  const rawHeader = Array.isArray(contentEncoding) ? contentEncoding[0] || '' : contentEncoding || ''

  return rawHeader.split(',')[0]?.trim().toLowerCase() || ''
}

function mapDecompressError(error: unknown, maxOutputLength: number): unknown {
  const code = error && typeof error === 'object' && 'code' in error ? String(error.code) : ''

  if (code === 'ERR_BUFFER_TOO_LARGE' || code === 'ERR_STRING_TOO_LONG') {
    return new Error(`Response body exceeded maximum JSON size (${maxOutputLength} bytes)`)
  }

  return error
}

/** Decompress a response buffer according to its Content-Encoding header. */
function decodeResponseBody(raw: Buffer, contentEncoding?: string | string[], maxOutputLength = MAX_DECOMPRESSED_JSON_BYTES): Buffer {
  const encoding = normalizeContentEncoding(contentEncoding)

  if (!encoding || encoding === 'identity' || raw.length === 0) {
    return raw
  }

  const opts = { maxOutputLength }

  try {
    if (encoding === 'gzip' || encoding === 'x-gzip') {
      return zlib.gunzipSync(raw, opts)
    }

    if (encoding === 'br') {
      return zlib.brotliDecompressSync(raw, opts)
    }

    if (encoding === 'deflate') {
      return zlib.inflateSync(raw, opts)
    }
  } catch (error) {
    throw mapDecompressError(error, maxOutputLength)
  }

  return raw
}

function shouldDecodeAsync(raw: Buffer, contentEncoding?: string | string[]): boolean {
  if (raw.length < ASYNC_DECODE_MIN_BYTES) {
    return false
  }

  const encoding = normalizeContentEncoding(contentEncoding)

  return encoding === 'gzip' || encoding === 'x-gzip' || encoding === 'br' || encoding === 'deflate'
}

/** Offload large compressed response bodies onto libuv's worker pool so a multi-megabyte
 *  transcript or data-URL payload cannot stall Electron's main thread. */
function decodeResponseBodyAsync(raw: Buffer, contentEncoding?: string | string[], maxOutputLength = MAX_DECOMPRESSED_JSON_BYTES): Promise<Buffer> {
  const encoding = normalizeContentEncoding(contentEncoding)

  if (!encoding || encoding === 'identity' || raw.length === 0) {
    return Promise.resolve(raw)
  }

  const opts = { maxOutputLength }

  return new Promise((resolve, reject) => {
    const done = (error: Error | null, result: Buffer) => {
      if (error) {
        reject(mapDecompressError(error, maxOutputLength))

        return
      }

      resolve(result)
    }

    if (encoding === 'gzip' || encoding === 'x-gzip') {
      zlib.gunzip(raw, opts, done)
    } else if (encoding === 'br') {
      zlib.brotliDecompress(raw, opts, done)
    } else if (encoding === 'deflate') {
      zlib.inflate(raw, opts, done)
    } else {
      resolve(raw)
    }
  })
}

/** Hash auth/profile scope parts so raw bearer or session tokens never live in cache keys. */
function conditionalCacheScope(...parts: Array<string | null | undefined>): string {
  return crypto.createHash('sha256').update(parts.map(p => p || '').join('\0')).digest('hex').slice(0, 24)
}

/** Bounded LRU cache mapping (scope, GET url) -> { etag, raw JSON string } so Electron's
 *  http.request / net.request paths revalidate with If-None-Match and honor 304 Not Modified.
 *  Storing the raw UTF-8 JSON string avoids V8 object-graph bloat and makes cache entries
 *  immutable against downstream caller mutations. */
class ConditionalJsonCache {
  private readonly entries = new Map<string, ConditionalCacheEntry>()
  private readonly maxEntries: number
  private readonly maxEntryBytes: number
  private readonly maxTotalBytes: number
  private totalBytes = 0

  constructor({ maxEntries = 256, maxEntryBytes = 4 * 1024 * 1024, maxTotalBytes = 32 * 1024 * 1024 } = {}) {
    this.maxEntries = maxEntries
    this.maxEntryBytes = maxEntryBytes
    this.maxTotalBytes = maxTotalBytes
  }

  private key(scope: string, url: string): string {
    return `${scope}\0${url}`
  }

  get(scope: string, url: string): { body: string; etag: string } | undefined {
    const k = this.key(scope, url)
    const hit = this.entries.get(k)

    if (!hit) {
      return undefined
    }

    this.entries.delete(k)
    this.entries.set(k, hit)

    return { body: hit.body, etag: hit.etag }
  }

  set(scope: string, url: string, etag: string, rawJson: string): void {
    const cleanEtag = etag.trim()
    const bytes = Buffer.byteLength(rawJson, 'utf8')

    if (!cleanEtag || bytes <= 0 || bytes > this.maxEntryBytes) {
      return
    }

    const k = this.key(scope, url)
    const existing = this.entries.get(k)

    if (existing) {
      this.totalBytes -= existing.bytes
      this.entries.delete(k)
    }

    this.entries.set(k, { body: rawJson, bytes, etag: cleanEtag })
    this.totalBytes += bytes

    while (this.entries.size > this.maxEntries || this.totalBytes > this.maxTotalBytes) {
      const oldestKey = this.entries.keys().next().value

      if (oldestKey === undefined) {
        break
      }

      const oldest = this.entries.get(oldestKey)

      if (oldest) {
        this.totalBytes -= oldest.bytes
      }

      this.entries.delete(oldestKey)
    }
  }

  touchResult(scope: string, url: string, newEtag?: string, fallbackBody?: string, fallbackEtag?: string): NotModifiedResolution {
    const k = this.key(scope, url)
    const hit = this.entries.get(k)
    const cleanEtag = newEtag?.trim() || ''

    if (hit) {
      if (fallbackEtag && hit.etag !== fallbackEtag) {
        // Another request updated this URL while our conditional GET was in flight.
        // Because content ETags are unordered hashes (state may have advanced OR reverted),
        // signal a conflict so the caller performs one unconditional refetch.
        return { status: 'conflict' }
      }

      this.entries.delete(k)
      const updated: ConditionalCacheEntry = cleanEtag ? { ...hit, etag: cleanEtag } : hit
      this.entries.set(k, updated)

      return { status: 'hit', value: JSON.parse(updated.body) as JsonCacheValue }
    }

    // Entry was evicted while the conditional GET was in flight: still honor 304
    // from the snapshot we validated against and re-insert it.
    if (fallbackBody !== undefined) {
      const restoreEtag = cleanEtag || fallbackEtag || ''

      if (restoreEtag) {
        this.set(scope, url, restoreEtag, fallbackBody)
      }

      return { status: 'hit', value: JSON.parse(fallbackBody) as JsonCacheValue }
    }

    return { status: 'miss' }
  }

  touch(scope: string, url: string, newEtag?: string, fallbackBody?: string, fallbackEtag?: string): JsonCacheValue | undefined {
    const result = this.touchResult(scope, url, newEtag, fallbackBody, fallbackEtag)

    return result.status === 'hit' ? result.value : undefined
  }

  clear(): void {
    this.entries.clear()
    this.totalBytes = 0
  }
}

const jsonConditionalCache = new ConditionalJsonCache()

/** Attach Accept-Encoding (optional) and If-None-Match (for cacheable GETs) onto
 *  outgoing headers, scoping cache keys by auth/profile dimensions. */
function prepareConditionalHeaders(
  method: string,
  url: string,
  headers: Record<string, string>,
  scopeParts: Array<string | null | undefined>,
  { addAcceptEncoding = true, bypass = false, cache = jsonConditionalCache } = {}
): ConditionalRequestContext {
  if (addAcceptEncoding && !hasHeader(headers, 'accept-encoding')) {
    headers['Accept-Encoding'] = ACCEPT_ENCODING_JSON
  }

  if (method !== 'GET' || hasHeader(headers, 'if-none-match')) {
    return { enabled: false, scope: '' }
  }

  const scope = conditionalCacheScope(
    ...scopeParts,
    headerValue(headers, 'authorization'),
    headerValue(headers, 'x-hermes-session-token'),
    headerValue(headers, 'cookie'),
    headerValue(headers, 'x-hermes-profile')
  )

  if (bypass) {
    return { enabled: true, scope }
  }

  const cached = cache.get(scope, url)

  if (cached) {
    headers['If-None-Match'] = cached.etag
  }

  return {
    enabled: true,
    fallbackBody: cached?.body,
    fallbackEtag: cached?.etag,
    scope
  }
}

function resolveNotModified(
  ctx: ConditionalRequestContext,
  url: string,
  etag: string,
  cache = jsonConditionalCache
): NotModifiedResolution {
  if (!ctx.enabled) {
    return { status: 'miss' }
  }

  return cache.touchResult(ctx.scope, url, etag, ctx.fallbackBody, ctx.fallbackEtag)
}

/** Run a conditional GET and perform one unconditional refetch if an overlapping
 *  request updated the cached ETag while a 304 was in flight. */
async function withConditionalConflictRetry<T>(run: (bypassConditional: boolean) => Promise<T>): Promise<T> {
  try {
    return await run(false)
  } catch (error) {
    if (error instanceof ConditionalCacheConflictError) {
      return run(true)
    }

    throw error
  }
}

function parseDecodedJsonResponseBody(
  res: http.IncomingMessage,
  decoded: Buffer,
  url: string,
  conditional: ConditionalRequestContext,
  cache = jsonConditionalCache
): JsonCacheValue {
  const statusCode = res.statusCode ?? 0
  const etag = headerValue(res.headers, 'etag')

  if ((res.statusCode || 500) >= 400) {
    const error = httpStatusError(res.statusCode, decoded.toString('utf8'), res.statusMessage)

    if (res.headers['retry-after']) {
      error.retryAfter = String(res.headers['retry-after'])
    }

    throw error
  }

  // http.request never follows redirects, so any 3xx -- with an HTML login page,
  // an empty body, whatever -- is the request bouncing off a proxy or a
  // scheme/slash mismatch, never JSON.
  if (statusCode >= 300) {
    throw htmlResponseError(url, statusCode, res.headers.location)
  }

  const text = decoded.toString('utf8')

  if (!text) {
    return null
  }

  // A 2xx response whose body is HTML means the request fell through to the SPA
  // index.html (e.g. an unregistered /api path).
  const looksHtml = /^\s*<(?:!doctype|html)/i.test(text)
  const contentType = String(res.headers['content-type'] || '')

  if (looksHtml || contentType.includes('text/html')) {
    throw htmlResponseError(url, res.statusCode)
  }

  let parsedJson: JsonCacheValue

  try {
    parsedJson = JSON.parse(text) as JsonCacheValue
  } catch {
    throw new Error(`Invalid JSON from ${url} (status ${res.statusCode}): ${text.slice(0, 200)}`)
  }

  if (conditional.enabled && statusCode === 200 && etag) {
    cache.set(conditional.scope, url, etag, text)
  }

  return parsedJson
}

function parseJsonResponseBody(
  res: http.IncomingMessage,
  raw: Buffer,
  url: string,
  conditional: ConditionalRequestContext,
  cache = jsonConditionalCache
): JsonCacheValue {
  const isError = (res.statusCode || 500) >= 400
  let decoded: Buffer

  try {
    decoded = decodeResponseBody(raw, res.headers['content-encoding'])
  } catch (error) {
    if (!isError) {
      throw error
    }

    // Check >= 400 before letting a malformed compressed error body mask the HTTP status.
    decoded = raw
  }

  return parseDecodedJsonResponseBody(res, decoded, url, conditional, cache)
}

const pendingResponseByCache = new WeakMap<ConditionalJsonCache, Map<string, Promise<void>>>()
const pendingResponseBySocket = new WeakMap<object, Promise<void>>()

function queueOrderedResponse(
  cache: ConditionalJsonCache,
  url: string,
  socket: object | null | undefined,
  needsAsync: boolean,
  run: (finish: () => void) => void
): void {
  let byUrl = pendingResponseByCache.get(cache)
  const prevUrl = byUrl?.get(url)
  const prevSocket = socket ? pendingResponseBySocket.get(socket) : undefined

  if (!prevUrl && !prevSocket && !needsAsync) {
    run(() => {})

    return
  }

  let finish!: () => void
  const done = new Promise<void>(resolve => {
    let settled = false
    finish = () => {
      if (settled) {
        return
      }

      settled = true

      if (byUrl?.get(url) === done) {
        byUrl.delete(url)
      }

      if (socket && pendingResponseBySocket.get(socket) === done) {
        pendingResponseBySocket.delete(socket)
      }

      resolve()
    }
  })

  if (!byUrl) {
    byUrl = new Map()
    pendingResponseByCache.set(cache, byUrl)
  }

  byUrl.set(url, done)

  if (socket) {
    pendingResponseBySocket.set(socket, done)
  }

  const start = () => {
    try {
      run(finish)
    } catch {
      finish()
    }
  }

  if (!prevUrl && !prevSocket) {
    start()
  } else if (prevUrl && prevSocket && prevUrl !== prevSocket) {
    void Promise.all([prevUrl, prevSocket]).then(start, start)
  } else {
    void (prevUrl ?? prevSocket)!.then(start, start)
  }
}

/** Wire a Node http.IncomingMessage for JSON responses with gzip decoding and
 *  conditional ETag / 304 Not Modified revalidation. */
function wireJsonHttpResponse(
  res: http.IncomingMessage,
  {
    cache = jsonConditionalCache,
    conditional,
    fail,
    onResponseEnd,
    settle,
    url
  }: {
    cache?: ConditionalJsonCache
    conditional: ConditionalRequestContext
    fail: (error: Error) => void
    onResponseEnd?: () => void
    settle: (value: JsonCacheValue) => void
    url: string
  }
): void {
  const chunks: Buffer[] = []
  // Capture before 'end': Node detaches res.socket back to the keep-alive agent pool on completion.
  const responseSocket = res.socket
  let bodyEnded = false
  res.on('error', error => {
    if (!bodyEnded) { fail(error) }
  })
  res.on('data', chunk => chunks.push(chunk))
  res.on('end', () => {
    bodyEnded = true
    onResponseEnd?.()
    const statusCode = res.statusCode ?? 0
    const isNotModified = statusCode === 304
    const isRedirect = statusCode >= 300 && statusCode < 400
    const raw = isRedirect ? Buffer.alloc(0) : chunks.length === 1 ? chunks[0]! : Buffer.concat(chunks)
    const decodeAsync = !isRedirect && shouldDecodeAsync(raw, res.headers['content-encoding'])

    queueOrderedResponse(cache, url, responseSocket, decodeAsync, finish => {
      const complete = (run: () => JsonCacheValue): void => {
        try {
          settle(run())
        } catch (error) {
          fail(error instanceof Error ? error : new Error(String(error)))
        } finally {
          finish()
        }
      }

      if (isNotModified) {
        const cached = resolveNotModified(conditional, url, headerValue(res.headers, 'etag'), cache)

        if (cached.status === 'hit') {
          complete(() => cached.value)

          return
        }

        if (cached.status === 'conflict') {
          complete(() => {
            throw new ConditionalCacheConflictError(url)
          })

          return
        }
      }

      if (decodeAsync) {
        const isError = (res.statusCode || 500) >= 400

        void decodeResponseBodyAsync(raw, res.headers['content-encoding']).then(
          decoded => complete(() => parseDecodedJsonResponseBody(res, decoded, url, conditional, cache)),
          error =>
            complete(() => {
              if (!isError) {
                throw error
              }

              return parseDecodedJsonResponseBody(res, raw, url, conditional, cache)
            })
        )

        return
      }

      complete(() => parseJsonResponseBody(res, raw, url, conditional, cache))
    })
  })
}

/** Bind deadline, socket timeout, and response decoding so nothing overrides a received body after 'end'. */
function wireJsonHttpRequest<T>(
  req: http.ClientRequest,
  { cache, conditional, reject, resolve, timeoutMs, url }: { cache?: ConditionalJsonCache; conditional: ConditionalRequestContext; reject: (error: unknown) => void; resolve: (value: T) => void; timeoutMs: number; url: string }
): void {
  const { clear, reject: fail, resolve: settle } = withRequestDeadline<T>(req, timeoutMs, resolve, reject)
  let ended = false
  const onResponseEnd = () => { ended = true; clear() }
  req.on('response', res => wireJsonHttpResponse(res, { cache, conditional, fail, onResponseEnd, settle: settle as (value: JsonCacheValue) => void, url }))
  req.on('error', error => { if (!ended) { fail(error) } })
  req.setTimeout(timeoutMs, () => { if (!ended) { req.destroy(new Error(`Timed out connecting to Hermes backend after ${timeoutMs}ms`)) } })
}

export type { BackendFetchOptions, ConditionalRequestContext, JsonCacheValue, NotModifiedResolution }

export {
  ACCEPT_ENCODING_JSON,
  ConditionalCacheConflictError,
  conditionalCacheScope,
  ConditionalJsonCache,
  decodeResponseBody,
  decodeResponseBodyAsync,
  destroyKeepaliveAgents,
  downloadAgentFor,
  hasHeader,
  headerValue,
  htmlResponseError,
  httpStatusError,
  isIdempotentMethod,
  isTransientTransportError,
  jsonAgentFor,
  jsonConditionalCache,
  prepareConditionalHeaders,
  readJsonErrorBody,
  readStatusCode,
  resolveNotModified,
  shouldRetryRequest,
  wantsCompressedJson,
  wireJsonHttpRequest,
  wireJsonHttpResponse,
  withConditionalConflictRetry,
  withRequestDeadline,
  withRetry
}
