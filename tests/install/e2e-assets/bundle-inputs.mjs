#!/usr/bin/env node
// Pin real release packages before a destructive update leg starts.
import { createHash } from 'node:crypto'
import { createReadStream, createWriteStream } from 'node:fs'
import { mkdir, open, rename, rm, writeFile } from 'node:fs/promises'
import path from 'node:path'
import { Transform, Readable } from 'node:stream'
import { pipeline } from 'node:stream/promises'
import { setTimeout as sleep } from 'node:timers/promises'
import { parseArgs } from 'node:util'
import { pathToFileURL } from 'node:url'
import { FORMATS, SHA256, artifactUrl, validateBundleInputs } from './bundle-manifest.cjs'

// A reset connection mid-body (ECONNRESET from the CDN) surfaces as `TypeError: terminated`
// and fails the whole acceptance leg for a network blip. A wrong digest, TLS verification
// failure, redirect downgrade, or non-retryable HTTP error is terminal and never retried.
const TRANSIENT = Symbol('transient')
const TERMINAL = Symbol('terminal')
const RANGE_RECOVERABLE = Symbol('range-recoverable')
const DEFAULT_CHUNK_BYTES = 32 * 1024 * 1024
const DEFAULT_RANGE_CONCURRENCY = 6
const CHUNK_TIMEOUT_MS = 5 * 60 * 1000
const FULL_TIMEOUT_MS = 30 * 60 * 1000
const MAX_REDIRECTS = 10
const REDIRECT_STATUSES = new Set([301, 302, 303, 307, 308])
const CONTENT_RANGE_RE = /^bytes (\d+)-(\d+)\/(\d+)$/i
const CDN_CACHE_FILL_STATUSES = new Set(['MISS', 'EXPIRED', 'REVALIDATED', 'UPDATING'])
// Allowlist only genuine transport/socket/timeout errors as transient/recoverable;
// unknown fetch failures (including TLS/certificate/SSL errors such as INVALID_PURPOSE
// or ERR_SSL_WRONG_VERSION_NUMBER) stay terminal and never retry or fall back to full GET.
const RECOVERABLE_TRANSPORT_CODES = new Set([
  'ECONNRESET',
  'ECONNREFUSED',
  'ECONNABORTED',
  'ETIMEDOUT',
  'EPIPE',
  'EAI_AGAIN',
  'ENOTFOUND',
  'EHOSTUNREACH',
  'ENETUNREACH',
  'ERR_STREAM_PREMATURE_CLOSE',
  'UND_ERR_CONNECT_TIMEOUT',
  'UND_ERR_HEADERS_TIMEOUT',
  'UND_ERR_BODY_TIMEOUT',
  'UND_ERR_SOCKET',
  'UND_ERR_ABORTED',
  // Node 26's fetch speaks HTTP/2 to the CDN: a reset or cancelled stream, or a session the edge
  // tore down, ends the body as `TypeError: terminated` caused by one of these (release A/B: the
  // background NEW download died on a ClientHttp2Stream error and was never retried).
  'ERR_HTTP2_STREAM_ERROR',
  'ERR_HTTP2_STREAM_CANCEL',
  'ERR_HTTP2_SESSION_ERROR',
  'ERR_HTTP2_GOAWAY_SESSION',
  'ERR_HTTP2_INVALID_SESSION',
  // What Node 26's undici actually reports when an HTTP/2 body is cut mid-stream (RST_STREAM, GOAWAY,
  // session or socket teardown) on a response carrying Content-Length: `TypeError: terminated` caused
  // by ResponseContentLengthMismatchError. Its h2 client also ends streams with InformationalError
  // (UND_ERR_INFO: "stream closed before the response was complete", GOAWAY NO_ERROR, idle reset).
  // The release A/B's NEW .msixbundle download died on the first one, unretried.
  'UND_ERR_RES_CONTENT_LENGTH_MISMATCH',
  'UND_ERR_INFO',
])
// A CDN edge that just cut a stream needs a moment: retries back off 1 s, then 2 s. Tests that drive
// real retries set backoffMs to 0, so the wait never eats their timeout.
export const retryTiming = { backoffMs: 1000 }

function isRecoverableTransportError(error) {
  if (!error || error?.[TERMINAL]) return false
  if (error?.[TRANSIENT]) return true
  if (error?.name === 'TimeoutError' || error?.name === 'AbortError') return true
  if (error instanceof TypeError && error.message === 'terminated' && error.cause === undefined) return true
  let cursor = error
  for (let depth = 0; cursor && depth < 5; depth++) {
    if (cursor?.[TERMINAL]) return false
    const code = typeof cursor?.code === 'string' ? cursor.code : ''
    if (code && RECOVERABLE_TRANSPORT_CODES.has(code)) return true
    cursor = cursor.cause
  }
  return false
}

// `TypeError: terminated` alone says nothing; the cause chain names the transport failure.
export function describeError(error) {
  const parts = []
  for (let cursor = error, depth = 0; cursor && depth < 6; cursor = cursor.cause, depth++) {
    const code = cursor.code === undefined ? '' : ` [${cursor.code}]`
    parts.push(`${cursor.name ?? typeof cursor}${code}: ${cursor.message ?? String(cursor)}`)
  }
  return parts.join(' <- caused by ')
}

function isRecoverableRangeError(error) {
  if (!error || error?.[TERMINAL]) return false
  return Boolean(error?.[RANGE_RECOVERABLE]) || isRecoverableTransportError(error)
}

function rangeRecoverableError(message) {
  const error = new Error(message)
  error[RANGE_RECOVERABLE] = true
  return error
}

function terminalError(message) {
  const error = new Error(message)
  error[TERMINAL] = true
  return error
}

function cdnCacheFillStatus(headers) {
  const status = (headers.get('cf-cache-status') || '').trim().toUpperCase()
  if (CDN_CACHE_FILL_STATUSES.has(status)) return status
  if (status === 'HIT') {
    const age = (headers.get('age') || '').trim()
    if (/^\d+$/.test(age) && Number(age) === 0) return 'HIT (Age: 0)'
  }
  return null
}

function combinedSignal(parentSignal, timeoutMs) {
  const timeoutSignal = AbortSignal.timeout(timeoutMs)
  return parentSignal ? AbortSignal.any([parentSignal, timeoutSignal]) : timeoutSignal
}

async function fetchValidated(initialUrl, options = {}) {
  let currentUrl = artifactUrl(initialUrl instanceof URL ? initialUrl.href : initialUrl)
  const fetchFn = options.fetchImpl ?? fetch
  const fetchOptions = { ...options, redirect: 'manual' }
  delete fetchOptions.fetchImpl

  for (let hop = 0; hop <= MAX_REDIRECTS; hop++) {
    const response = await fetchFn(currentUrl.href, fetchOptions)
    if (!REDIRECT_STATUSES.has(response.status)) return response
    const location = response.headers.get('location')
    await response.body?.cancel?.().catch(() => {})
    if (!location) throw terminalError(`Redirect response HTTP ${response.status} missing Location header`)
    if (hop === MAX_REDIRECTS) throw terminalError(`Too many redirects while downloading ${currentUrl.href}`)
    let nextUrl
    try {
      const resolved = new URL(location, currentUrl)
      if (currentUrl.protocol === 'https:' && resolved.protocol !== 'https:') {
        throw terminalError(`Artifact redirect downgraded HTTPS to ${resolved.protocol}`)
      }
      nextUrl = artifactUrl(resolved.href)
    } catch (error) {
      if (error?.[TERMINAL]) throw error
      throw terminalError(`Blocked artifact redirect target: ${error.message}`)
    }
    currentUrl = nextUrl
  }
  throw terminalError(`Too many redirects while downloading ${currentUrl.href}`)
}

async function withRetries(attempt, tries = 3, signal) {
  for (let n = 1; ; n++) {
    if (signal?.aborted) throw signal.reason ?? new Error('Download aborted')
    try {
      return await attempt()
    } catch (error) {
      if (signal?.aborted || error?.[TERMINAL] || !error?.[TRANSIENT] || n >= tries) throw error
      console.error(`transient network failure (attempt ${n} of ${tries}): ${describeError(error)}`)
      // An abort mid-wait ends the wait; the check above then throws the abort's reason.
      await sleep(retryTiming.backoffMs * n, undefined, { signal }).catch(() => {})
    }
  }
}

async function transient(work, signal) {
  try {
    return await work()
  } catch (error) {
    if (!signal?.aborted && isRecoverableTransportError(error)) {
      error[TRANSIENT] = true
    }
    throw error
  }
}

async function hashFile(filepath) {
  const digest = createHash('sha256')
  await pipeline(createReadStream(filepath), new Transform({
    transform(chunk, _encoding, done) { digest.update(chunk); done() }
  }))
  return digest.digest('hex')
}

async function readResponseBuffer(response, expectedBytes, signal) {
  const chunks = []
  let received = 0
  for await (const chunk of Readable.fromWeb(response.body)) {
    if (signal?.aborted) throw signal.reason ?? new Error('Download aborted')
    const buf = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk)
    chunks.push(buf)
    received += buf.length
  }
  if (expectedBytes !== undefined && received !== expectedBytes) {
    const error = new TypeError(`Truncated range response: got ${received} of ${expectedBytes} bytes`)
    error[TRANSIENT] = true
    throw error
  }
  return Buffer.concat(chunks, received)
}

async function writeAtOffset(handle, buffer, offset) {
  let written = 0
  while (written < buffer.length) {
    const { bytesWritten } = await handle.write(buffer, written, buffer.length - written, offset + written)
    if (bytesWritten <= 0) throw new Error('Short write while staging bundle artifact')
    written += bytesWritten
  }
}

async function fetchRangeChunk(url, start, end, etag, signal, fetchImpl) {
  const expected = end - start + 1
  return withRetries(() => transient(async () => {
    const headers = { Range: `bytes=${start}-${end}` }
    if (etag && !etag.startsWith('W/')) headers['If-Range'] = etag
    const response = await fetchValidated(url, { headers, signal: combinedSignal(signal, CHUNK_TIMEOUT_MS), fetchImpl })
    if (response.status >= 500 || response.status === 429) {
      await response.body?.cancel?.().catch(() => {})
      const error = new TypeError(`Range download returned HTTP ${response.status}`)
      error[TRANSIENT] = true
      throw error
    }
    if (response.status !== 206 || !response.body) {
      await response.body?.cancel?.().catch(() => {})
      throw rangeRecoverableError(`Range download returned HTTP ${response.status}`)
    }
    const match = CONTENT_RANGE_RE.exec(response.headers.get('content-range') || '')
    if (!match || Number(match[1]) !== start || Number(match[2]) !== end) {
      await response.body?.cancel?.().catch(() => {})
      throw rangeRecoverableError(`Unexpected Content-Range header: ${response.headers.get('content-range')}`)
    }
    return readResponseBuffer(response, expected, signal)
  }, signal), 3, signal)
}

async function downloadRangedRemaining(url, temporary, firstChunk, totalSize, chunkBytes, concurrency, etag, parentSignal, fetchImpl) {
  const ranges = []
  for (let start = firstChunk.length; start < totalSize; start += chunkBytes) {
    ranges.push([start, Math.min(start + chunkBytes - 1, totalSize - 1)])
  }
  const poolAbort = new AbortController()
  const workerSignal = parentSignal ? AbortSignal.any([parentSignal, poolAbort.signal]) : poolAbort.signal
  const handle = await open(temporary, 'wx')
  try {
    await handle.truncate(totalSize)
    await writeAtOffset(handle, firstChunk, 0)
    let nextIndex = 0
    const workerCount = Math.min(concurrency, ranges.length)
    const results = await Promise.allSettled(Array.from({ length: workerCount }, async () => {
      while (!workerSignal.aborted && nextIndex < ranges.length) {
        const index = nextIndex++
        const [start, end] = ranges[index]
        try {
          const data = await fetchRangeChunk(url, start, end, etag, workerSignal, fetchImpl)
          if (workerSignal.aborted) return
          await writeAtOffset(handle, data, start)
        } catch (error) {
          if (!poolAbort.signal.aborted) poolAbort.abort(error)
          throw error
        }
      }
    }))
    const failed = results.find(result => result.status === 'rejected')
    if (failed) throw failed.reason
    if (parentSignal?.aborted) throw parentSignal.reason ?? new Error('Download aborted')
  } finally {
    await handle.close()
  }
}

async function streamToTemporary(response, temporary, signal) {
  const digest = createHash('sha256')
  await pipeline(Readable.fromWeb(response.body), new Transform({
    transform(chunk, _encoding, done) { digest.update(chunk); done(null, chunk) }
  }), createWriteStream(temporary, { flags: 'wx' }), signal ? { signal } : {})
  return digest.digest('hex')
}

async function downloadFullSequential(url, temporary, signal, fetchImpl) {
  const response = await fetchValidated(url, { signal: combinedSignal(signal, FULL_TIMEOUT_MS), fetchImpl })
  if (response.status >= 500 || response.status === 429) {
    await response.body?.cancel?.().catch(() => {})
    const error = new TypeError(`Package download returned HTTP ${response.status}`)
    error[TRANSIENT] = true
    throw error
  }
  if (!response.ok || !response.body) {
    await response.body?.cancel?.().catch(() => {})
    throw new Error(`Package download returned HTTP ${response.status}`)
  }
  return streamToTemporary(response, temporary, signal)
}

async function downloadRangedAttempt(url, temporary, { chunkBytes, concurrency, signal, fetchImpl }) {
  const response = await fetchValidated(url, {
    headers: { Range: `bytes=0-${chunkBytes - 1}` },
    signal: combinedSignal(signal, FULL_TIMEOUT_MS),
    fetchImpl,
  })
  if (response.status === 416 || response.status >= 500 || response.status === 429) {
    await response.body?.cancel?.().catch(() => {})
    throw rangeRecoverableError(`range probe returned HTTP ${response.status}`)
  }
  if (!response.ok || !response.body) {
    await response.body?.cancel?.().catch(() => {})
    throw new Error(`Package download returned HTTP ${response.status}`)
  }
  if (response.status === 200) {
    return streamToTemporary(response, temporary, signal)
  }
  if (response.status !== 206) {
    await response.body?.cancel?.().catch(() => {})
    throw rangeRecoverableError(`range probe returned unexpected HTTP ${response.status}`)
  }
  const rangeMatch = CONTENT_RANGE_RE.exec(response.headers.get('content-range') || '')
  const start = rangeMatch ? Number(rangeMatch[1]) : -1
  const end = rangeMatch ? Number(rangeMatch[2]) : -1
  const total = rangeMatch ? Number(rangeMatch[3]) : -1
  if (!rangeMatch || start !== 0 || total <= 0 || end < 0 || end >= total) {
    await response.body?.cancel?.().catch(() => {})
    throw rangeRecoverableError(`range probe returned unusable Content-Range (${response.headers.get('content-range')})`)
  }
  if (end === total - 1) {
    return streamToTemporary(response, temporary, signal)
  }
  // Cloudflare edge populates MISS/REVALIDATED/Age:0 objects sequentially from byte 0,
  // stalling high-offset Range bodies until the fill catches up.
  const cacheFill = cdnCacheFillStatus(response.headers)
  if (cacheFill) {
    await response.body?.cancel?.().catch(() => {})
    throw rangeRecoverableError(`cold CDN cache fill (${cacheFill})`)
  }
  const firstChunk = await readResponseBuffer(response, end - start + 1, signal)
  const etag = response.headers.get('etag') || undefined
  await downloadRangedRemaining(url, temporary, firstChunk, total, chunkBytes, concurrency, etag, signal, fetchImpl)
  return hashFile(temporary)
}

export async function downloadArtifact(artifact, destination, options = {}) {
  const url = artifactUrl(artifact.url)
  const chunkBytes = options.chunkBytes ?? DEFAULT_CHUNK_BYTES
  const concurrency = Math.max(1, options.concurrency ?? DEFAULT_RANGE_CONCURRENCY)
  const signal = options.signal
  const fetchImpl = options.fetchImpl
  const temporary = `${destination}.partial`
  let preferRanges = true

  await withRetries(async () => {
    try {
      const actualSha256 = await transient(async () => {
        if (!preferRanges) {
          return downloadFullSequential(url, temporary, signal, fetchImpl)
        }
        try {
          return await downloadRangedAttempt(url, temporary, { chunkBytes, concurrency, signal, fetchImpl })
        } catch (error) {
          if (signal?.aborted || !isRecoverableRangeError(error)) throw error
          preferRanges = false
          await rm(temporary, { force: true })
          console.error(`${error.message}; falling back to sequential GET`)
          return downloadFullSequential(url, temporary, signal, fetchImpl)
        }
      }, signal)
      if (signal?.aborted) throw signal.reason ?? new Error('Download aborted')
      if (actualSha256 !== artifact.sha256) throw new Error('Package SHA-256 mismatch')
      await rename(temporary, destination)
    } catch (error) {
      await rm(temporary, { force: true })
      throw error
    }
  }, 3, signal)
}

export async function stageBundleInputs({ manifestUrl, platform, arch, out, expectedCommit, manifestSha256, chunkBytes, concurrency, fetchImpl }) {
  const validatedManifestUrl = artifactUrl(manifestUrl)
  const text = await withRetries(() => transient(async () => {
    const response = await fetchValidated(validatedManifestUrl, { signal: AbortSignal.timeout(60_000), fetchImpl })
    if (!response.ok) throw new Error(`Manifest download returned HTTP ${response.status}`)
    return response.text()
  }))
  if (text.length > 1024 * 1024) throw new Error('Bundle input manifest is too large')
  if (manifestSha256 && (!SHA256.test(manifestSha256) || createHash('sha256').update(text).digest('hex') !== manifestSha256)) {
    throw new Error('Transition manifest SHA-256 mismatch')
  }
  const manifest = validateBundleInputs(JSON.parse(text), platform, arch)
  if (expectedCommit && manifest.new.commit !== expectedCommit) {
    throw new Error('Candidate commit must equal the tested workflow SHA')
  }
  await mkdir(out, { recursive: true })
  const staged = { ...manifest }
  const slots = ['old', 'new']
  const destinations = Object.fromEntries(slots.map(slot => [slot, path.resolve(out, `${slot}${FORMATS[platform]}`)]))
  const stageAbort = new AbortController()
  const results = await Promise.allSettled(slots.map(async slot => {
    try {
      await downloadArtifact(manifest[slot].artifact, destinations[slot], { chunkBytes, concurrency, signal: stageAbort.signal, fetchImpl })
      staged[slot] = { ...manifest[slot], artifact: { ...manifest[slot].artifact, path: destinations[slot] } }
    } catch (error) {
      if (!stageAbort.signal.aborted) stageAbort.abort(error)
      throw error
    }
  }))
  const failed = results.find(result => result.status === 'rejected')
  if (failed) {
    await Promise.all(slots.map(slot => rm(destinations[slot], { force: true })))
    throw failed.reason
  }
  const filename = path.resolve(out, 'bundle-inputs.json')
  await writeFile(filename, JSON.stringify(staged, null, 2) + '\n', { encoding: 'utf8', flag: 'wx' })
  return filename
}

if (process.argv[1] && import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href) {
  const { values } = parseArgs({ options: {
    'manifest-url': { type: 'string' }, platform: { type: 'string' },
    arch: { type: 'string' }, out: { type: 'string' }
  } })
  if (!values['manifest-url'] || !values.platform || !values.arch || !values.out) {
    throw new Error('--manifest-url, --platform, --arch and --out are required')
  }
  console.log(await stageBundleInputs({ manifestUrl: values['manifest-url'], platform: values.platform, arch: values.arch, out: values.out,
    expectedCommit: process.env.GITHUB_ACTIONS === 'true' ? (process.env.HERMES_TESTED_COMMIT || process.env.GITHUB_SHA) : undefined,
    manifestSha256: process.env.BUNDLE_MANIFEST_SHA256 || undefined }))
}
