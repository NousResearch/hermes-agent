import crypto from 'node:crypto'
import fs from 'node:fs'
import fsp from 'node:fs/promises'
import type { OutgoingHttpHeaders } from 'node:http'
import path from 'node:path'
import { Writable } from 'node:stream'
import zlib from 'node:zlib'

import electronUpdater, { type ProgressInfo } from 'electron-updater'
import type { DownloadUpdateOptions } from 'electron-updater/out/AppUpdater'
import type { Logger, ResolvedUpdateFileInfo } from 'electron-updater/out/types'

import { canaryBuildStamp } from './canary-version'

type CancellationToken = DownloadUpdateOptions['cancellationToken']

// Keep multipart Range batches safely under Cloudflare's 499-range cap and Nginx's 8 KiB header limit.
export const MAX_RANGES_PER_MULTIPART_BATCH = 128
export const MAX_RANGE_HEADER_BYTES = 3500
// The single-range fallback buffers at most this many prefetched ranges of at most this size (12 MiB in all).
const SINGLE_RANGE_CONCURRENCY = 6
const MAX_PREFETCH_RANGE_BYTES = 2 * 1024 * 1024
const MAX_BLOCKMAP_DECOMPRESSED_BYTES = 32 * 1024 * 1024
const BLOCKMAP_CACHE_DEADLINE_MS = 60_000
const RANGE_IDLE_TIMEOUT_MS = 120_000
const MAX_REDIRECTS = 10
const COPY_CHUNK_BYTES = 256 * 1024

const TAG_SEGMENT_RE = /^(?:v|rc\.[1-9]\d*-v|canary\.20\d{6}T\d{6}Z-v)[0-9A-Za-z.+-]+$/
const SAFE_VERSION_RE = /^[0-9A-Za-z.+-]+$/
const TAG_PATH_RE = /^(.*\/releases\/tag\/)([^/]+)\/([^/]+)$/
const MULTIPART_BOUNDARY_RE = /^multipart\/.+?\s*;\s*boundary=(?:"([^"]+)"|([^\s";]+))(?:\s*;.*)?$/i
const CRLF_HEADER_END = Buffer.from('\r\n\r\n')
const LF_HEADER_END = Buffer.from('\n\n')
const SENSITIVE_REDIRECT_HEADERS = new Set([
  'authorization',
  'proxyauthorization',
  'privatetoken',
  'xapikey',
  'xauthtoken',
  'xaccesstoken',
  'xgitlabtoken',
  'cookie',
  'xcsrftoken'
])

export interface BlockMapFile {
  name: string
  offset: number
  checksums: string[]
  sizes: number[]
}

export interface BlockMap {
  version: string
  files: BlockMapFile[]
}

export type DiffOperationKind = 'copy' | 'download'

export interface DiffOperation {
  kind: DiffOperationKind
  start: number
  end: number
}

export interface MultipartBatch {
  startIndex: number
  endIndex: number
  downloadIndices: number[]
  rangeHeader: string
}

export interface RangeHttpRequest {
  on(event: string, listener: (...args: unknown[]) => void): unknown
  abort(): void
  end(): void
  followRedirect?(): void
}

export interface RangeHttpResponse {
  statusCode?: number
  statusMessage?: string
  headers: Record<string, string | string[] | undefined>
  on(event: string, listener: (...args: unknown[]) => void): unknown
  pipe<T extends NodeJS.WritableStream>(destination: T, options?: { end?: boolean }): T
  resume?(): void
  destroy?(): void
}

export interface RangeHttpRequestOptions {
  protocol?: string
  hostname?: string
  port?: string | number
  path?: string
  method?: string
  headers?: OutgoingHttpHeaders
}

export interface RangeHttpExecutor {
  createRequest(options: RangeHttpRequestOptions, callback: (response: RangeHttpResponse) => void): RangeHttpRequest
  addErrorAndTimeoutHandlers(request: RangeHttpRequest, reject: (error: Error) => void, timeout?: number): void
  downloadToBuffer(
    url: URL,
    options: { headers?: OutgoingHttpHeaders; cancellationToken: CancellationToken }
  ): Promise<Buffer>
}

export interface MacDifferentialDownloadParams {
  fileInfo: ResolvedUpdateFileInfo
  downloadUpdateOptions: DownloadUpdateOptions
  installerPath: string
  oldFilePath: string
  cacheDir: string
  pendingCacheDir: string
  appVersion: string
  previousBlockmapBaseUrlOverride: string | null
  isUseMultipleRangeRequest: boolean
  httpExecutor: RangeHttpExecutor
  logger: Logger
  onProgress?: (info: ProgressInfo) => void
}

class MultipartRejectedError extends Error {
  constructor(message: string) {
    super(message)
    this.name = 'MultipartRejectedError'
  }
}

function headerValue(headers: Record<string, string | string[] | undefined>, key: string): string | null {
  const value = headers[key] ?? headers[key.toLowerCase()]

  if (value == null) {
    return null
  }

  return Array.isArray(value) ? (value[value.length - 1] ?? null) : value
}

export function parseMultipartBoundary(contentType: string | null): string | null {
  if (!contentType) {
    return null
  }

  const match = MULTIPART_BOUNDARY_RE.exec(contentType)

  return match ? (match[1] ?? match[2] ?? null) : null
}

function isValidBlockMapFile(entry: unknown): entry is BlockMapFile {
  if (!entry || typeof entry !== 'object') {
    return false
  }

  const candidate = entry as Record<string, unknown>

  if (
    typeof candidate.name !== 'string' ||
    typeof candidate.offset !== 'number' ||
    !Number.isSafeInteger(candidate.offset) ||
    candidate.offset < 0 ||
    !Array.isArray(candidate.checksums) ||
    !Array.isArray(candidate.sizes) ||
    candidate.checksums.length !== candidate.sizes.length ||
    candidate.checksums.length === 0
  ) {
    return false
  }

  return (
    candidate.checksums.every(item => typeof item === 'string' && item.length > 0) &&
    candidate.sizes.every(size => typeof size === 'number' && Number.isSafeInteger(size) && size > 0)
  )
}

export function parseGzippedBlockMap(raw: Buffer): BlockMap {
  if (raw.length === 0) {
    throw new Error('Blockmap buffer is empty')
  }

  const inflated = zlib.gunzipSync(raw, { maxOutputLength: MAX_BLOCKMAP_DECOMPRESSED_BYTES })
  const parsed: unknown = JSON.parse(inflated.toString('utf8'))

  if (!parsed || typeof parsed !== 'object') {
    throw new Error('Invalid blockmap JSON root')
  }

  const record = parsed as Record<string, unknown>

  if (typeof record.version !== 'string' || !Array.isArray(record.files) || record.files.length === 0) {
    throw new Error('Invalid blockmap structure')
  }

  if (!record.files.every(isValidBlockMapFile)) {
    throw new Error('Invalid blockmap file entry')
  }

  return { version: record.version, files: record.files }
}

export function blockMapTotalSize(blockMap: BlockMap): number {
  const file = blockMap.files[0]
  let total = file.offset

  for (const size of file.sizes) {
    total += size
  }

  return total
}

function replaceVersionToken(text: string, fromVersion: string, toVersion: string): string {
  if (fromVersion && text.includes(fromVersion)) {
    return text.split(fromVersion).join(toVersion)
  }

  const encodedFrom = encodeURIComponent(fromVersion)

  if (encodedFrom && text.includes(encodedFrom)) {
    return text.split(encodedFrom).join(encodeURIComponent(toVersion))
  }

  return text
}

function resolveOldReleaseTag(
  oldVersion: string,
  previousTags?: Readonly<Record<string, string>> | null
): string | null {
  const mapped = previousTags?.[oldVersion]

  if (typeof mapped === 'string' && TAG_SEGMENT_RE.test(mapped)) {
    return mapped
  }

  const stamp = canaryBuildStamp(oldVersion)

  if (stamp) {
    const plusIndex = oldVersion.indexOf('+canary.')
    const baseVersion = plusIndex > 0 ? oldVersion.slice(0, plusIndex) : ''

    if (baseVersion && SAFE_VERSION_RE.test(baseVersion)) {
      return `canary.${stamp}-v${baseVersion}`
    }
  }

  if (SAFE_VERSION_RE.test(oldVersion)) {
    return `v${oldVersion}`
  }

  return null
}

function urlFromPathname(pathname: string, base: URL): URL {
  const resolved = new URL(pathname, base)

  if (base.search) {
    resolved.search = base.search
  }

  return resolved
}

export function resolveNewMacBlockMapUrl(newZipUrl: URL): URL {
  return urlFromPathname(`${newZipUrl.pathname}.blockmap`, newZipUrl)
}

export function resolveOldMacBlockMapUrl(
  newZipUrl: URL,
  oldVersion: string,
  newVersion: string,
  previousTags?: Readonly<Record<string, string>> | null,
  previousBlockmapBaseUrlOverride?: string | null
): URL {
  const base = previousBlockmapBaseUrlOverride ? new URL(previousBlockmapBaseUrlOverride) : newZipUrl
  const match = TAG_PATH_RE.exec(newZipUrl.pathname)

  if (match) {
    const [, prefix, newTag, newFileName] = match
    const oldTag = resolveOldReleaseTag(oldVersion, previousTags) ?? newTag
    const oldFileName = replaceVersionToken(newFileName, newVersion, oldVersion)
    const candidate = urlFromPathname(`${prefix}${oldTag}/${oldFileName}.blockmap`, base)

    if (!previousBlockmapBaseUrlOverride && candidate.origin !== newZipUrl.origin) {
      throw new Error('Refusing cross-origin old blockmap URL')
    }

    return candidate
  }

  const rewrittenPath = replaceVersionToken(newZipUrl.pathname, newVersion, oldVersion)

  return urlFromPathname(`${rewrittenPath}.blockmap`, base)
}

export function extractPreviousTags(updateInfo: unknown): Readonly<Record<string, string>> | null {
  if (!updateInfo || typeof updateInfo !== 'object' || !('previousTags' in updateInfo)) {
    return null
  }

  const raw = (updateInfo as { previousTags?: unknown }).previousTags

  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
    return null
  }

  const out: Record<string, string> = {}

  for (const [version, tag] of Object.entries(raw as Record<string, unknown>)) {
    if (typeof tag === 'string' && TAG_SEGMENT_RE.test(tag)) {
      out[version] = tag
    }
  }

  return Object.keys(out).length > 0 ? out : null
}

export function computeDifferentialOperations(
  oldBlockMap: BlockMap,
  newBlockMap: BlockMap,
  expectedNewSize: number
): { operations: DiffOperation[]; copyBytes: number; downloadBytes: number } {
  if (oldBlockMap.version !== newBlockMap.version) {
    throw new Error(`Blockmap version mismatch (${oldBlockMap.version} vs ${newBlockMap.version})`)
  }

  const newFile = newBlockMap.files[0]
  const oldFile = oldBlockMap.files.find(file => file.name === newFile.name)

  if (!oldFile) {
    throw new Error(`Old blockmap is missing entry "${newFile.name}"`)
  }

  const oldBlocks = new Map<string, { offset: number; size: number }>()
  let oldOffset = oldFile.offset

  for (let i = 0; i < oldFile.checksums.length; i++) {
    const checksum = oldFile.checksums[i]
    const size = oldFile.sizes[i]

    if (!oldBlocks.has(checksum)) {
      oldBlocks.set(checksum, { offset: oldOffset, size })
    }

    oldOffset += size
  }

  const operations: DiffOperation[] = []
  let last: DiffOperation | null = null
  let newOffset = newFile.offset
  let copyBytes = 0
  let downloadBytes = 0

  for (let i = 0; i < newFile.checksums.length; i++) {
    const size = newFile.sizes[i]
    const matched = oldBlocks.get(newFile.checksums[i])

    if (matched && matched.size === size) {
      copyBytes += size

      if (last && last.kind === 'copy' && last.end === matched.offset) {
        last.end += size
      } else {
        last = { kind: 'copy', start: matched.offset, end: matched.offset + size }
        operations.push(last)
      }
    } else {
      downloadBytes += size

      if (last && last.kind === 'download' && last.end === newOffset) {
        last.end += size
      } else {
        last = { kind: 'download', start: newOffset, end: newOffset + size }
        operations.push(last)
      }
    }

    newOffset += size
  }

  if (copyBytes + downloadBytes !== expectedNewSize) {
    throw new Error(
      `Differential plan size mismatch: copy=${copyBytes}, download=${downloadBytes}, expected=${expectedNewSize}`
    )
  }

  return { operations, copyBytes, downloadBytes }
}

export function partitionMultipartBatches(
  operations: readonly DiffOperation[],
  maxRanges: number = MAX_RANGES_PER_MULTIPART_BATCH,
  maxHeaderBytes: number = MAX_RANGE_HEADER_BYTES
): MultipartBatch[] {
  const batches: MultipartBatch[] = []
  let index = 0

  while (index < operations.length) {
    const startIndex = index
    const downloadIndices: number[] = []
    let rangeHeader = 'bytes='

    while (index < operations.length) {
      const op = operations[index]

      if (op.kind === 'download') {
        const segment = `${op.start}-${op.end - 1}`
        const separator = downloadIndices.length === 0 ? '' : ', '
        const nextLength = rangeHeader.length + separator.length + segment.length

        if (downloadIndices.length > 0 && (downloadIndices.length >= maxRanges || nextLength > maxHeaderBytes)) {
          break
        }

        rangeHeader += separator + segment
        downloadIndices.push(index)
      }

      index++
    }

    batches.push({
      startIndex,
      endIndex: index,
      downloadIndices,
      rangeHeader: downloadIndices.length > 0 ? rangeHeader : ''
    })
  }

  return batches
}

function isCrossOrigin(fromUrl: URL, toUrl: URL): boolean {
  return fromUrl.origin.toLowerCase() !== toUrl.origin.toLowerCase()
}

function buildRangeRequestOptions(
  url: URL,
  rangeHeader: string,
  baseHeaders: OutgoingHttpHeaders
): RangeHttpRequestOptions {
  const headers: OutgoingHttpHeaders = {
    'User-Agent': 'electron-builder',
    'Cache-Control': 'no-cache',
    ...baseHeaders,
    accept: '*/*',
    Range: rangeHeader
  }

  return {
    protocol: url.protocol,
    hostname: url.hostname,
    ...(url.port ? { port: url.port } : {}),
    path: `${url.pathname}${url.search}`,
    method: 'GET',
    headers
  }
}

function stripSensitiveHeaders(headers: OutgoingHttpHeaders): OutgoingHttpHeaders {
  const filtered: OutgoingHttpHeaders = {}

  for (const [key, value] of Object.entries(headers)) {
    const normalized = key.toLowerCase().replace(/[-_]/g, '')

    if (!SENSITIVE_REDIRECT_HEADERS.has(normalized)) {
      filtered[key] = value
    }
  }

  return filtered
}

function abortResponse(request: RangeHttpRequest, response?: RangeHttpResponse): void {
  try {
    request.abort()
  } catch {
    // Ignore double-abort on already closed sockets.
  }

  try {
    response?.destroy?.()
  } catch {
    // Electron IncomingMessage may not expose Node Readable.destroy().
  }
}

interface OpenedRangeResponse {
  request: RangeHttpRequest
  response: RangeHttpResponse
  statusCode: number
}

/**
 * Opens one range request and registers it in `activeRequests` from creation, so cleanup and cancellation also stop
 * requests still waiting for response headers. The caller removes a resolved request once it has read the body.
 */
function openRangeResponse(
  httpExecutor: RangeHttpExecutor,
  url: URL,
  rangeHeader: string,
  baseHeaders: OutgoingHttpHeaders,
  cancellationToken: CancellationToken,
  activeRequests: Set<RangeHttpRequest>,
  redirectCount = 0
): Promise<OpenedRangeResponse> {
  if (cancellationToken.cancelled) {
    return Promise.reject(new Error('Update download cancelled'))
  }

  return new Promise<OpenedRangeResponse>((resolve, reject) => {
    let settled = false
    const options = buildRangeRequestOptions(url, rangeHeader, baseHeaders)

    const request = httpExecutor.createRequest(options, response => {
      if (settled) {
        abortResponse(request, response)

        return
      }

      const statusCode = response.statusCode ?? 0
      const location = headerValue(response.headers, 'location')

      if (statusCode >= 300 && statusCode < 400 && location) {
        // Settle before aborting: this request's own abort event must not read as a failure of the redirect.
        if (redirectCount >= MAX_REDIRECTS) {
          fail(new Error(`Too many redirects (> ${MAX_REDIRECTS})`))
          abortResponse(request, response)

          return
        }

        // A throw here would escape this event callback as an uncaught exception and leave the open pending.
        if (!URL.canParse(location, url)) {
          fail(new Error('Refusing unparsable redirect Location header'))
          abortResponse(request, response)

          return
        }

        const nextUrl = new URL(location, url)

        if (nextUrl.protocol !== 'https:' && !(url.protocol === 'http:' && nextUrl.protocol === 'http:')) {
          fail(new Error(`Refusing redirect to disallowed protocol "${nextUrl.protocol}"`))
          abortResponse(request, response)

          return
        }

        const nextHeaders = isCrossOrigin(url, nextUrl) ? stripSensitiveHeaders(baseHeaders) : baseHeaders
        settled = true
        activeRequests.delete(request)
        abortResponse(request, response)
        openRangeResponse(
          httpExecutor,
          nextUrl,
          rangeHeader,
          nextHeaders,
          cancellationToken,
          activeRequests,
          redirectCount + 1
        ).then(resolve, reject)

        return
      }

      settled = true
      resolve({ request, response, statusCode })
    })

    const fail = (error: Error): void => {
      if (settled) {
        return
      }

      settled = true
      activeRequests.delete(request)
      reject(error)
    }

    activeRequests.add(request)
    // Electron's net requests report abort() only through this event, never as an error.
    request.on('abort', () => {
      fail(new Error(cancellationToken.cancelled ? 'Update download cancelled' : 'Range request aborted'))
    })
    request.on('redirect', () => {
      request.followRedirect?.()
    })

    httpExecutor.addErrorAndTimeoutHandlers(request, fail)
    request.end()
  })
}

async function copyFileRange(
  oldFd: fsp.FileHandle,
  start: number,
  end: number,
  writeOut: (chunk: Buffer) => Promise<void>
): Promise<void> {
  const total = end - start
  const buffer = Buffer.allocUnsafe(Math.min(COPY_CHUNK_BYTES, total))
  let position = start
  let remaining = total

  while (remaining > 0) {
    const toRead = Math.min(buffer.length, remaining)
    const { bytesRead } = await oldFd.read(buffer, 0, toRead, position)

    if (bytesRead === 0) {
      throw new Error(`Unexpected EOF reading cached archive at offset ${position}`)
    }

    await writeOut(bytesRead === buffer.length ? Buffer.from(buffer) : Buffer.from(buffer.subarray(0, bytesRead)))
    position += bytesRead
    remaining -= bytesRead
  }
}

function verifyContentRangeHeader(
  contentRange: string | null,
  expectedStart: number,
  expectedEndExclusive: number
): boolean {
  if (!contentRange) {
    return true
  }

  return contentRange.trim().startsWith(`bytes ${expectedStart}-${expectedEndExclusive - 1}/`)
}

function findHeaderEnd(buf: Buffer, from: number): { end: number; headerText: string } | null {
  if (from < buf.length && buf[from] === 0x0a) {
    return { end: from + 1, headerText: '' }
  }

  if (from + 1 < buf.length && buf[from] === 0x0d && buf[from + 1] === 0x0a) {
    return { end: from + 2, headerText: '' }
  }

  const crlf = buf.indexOf(CRLF_HEADER_END, from)
  const lf = buf.indexOf(LF_HEADER_END, from)

  if (lf !== -1 && (crlf === -1 || lf < crlf)) {
    return { end: lf + LF_HEADER_END.length, headerText: buf.subarray(from, lf).toString('latin1') }
  }

  if (crlf !== -1) {
    return { end: crlf + CRLF_HEADER_END.length, headerText: buf.subarray(from, crlf).toString('latin1') }
  }

  return null
}

function extractPartContentRange(headerText: string): string | null {
  for (const line of headerText.split(/\r?\n/)) {
    const colon = line.indexOf(':')

    if (colon > 0 && line.slice(0, colon).trim().toLowerCase() === 'content-range') {
      return line.slice(colon + 1).trim()
    }
  }

  return null
}

interface MultipartParserOptions {
  boundary: string
  operations: readonly DiffOperation[]
  batch: MultipartBatch
  oldFd: fsp.FileHandle
  writeOut: (chunk: Buffer) => Promise<void>
  recordProgress: (bytes: number) => void
}

type ParserState = 'boundary' | 'headers' | 'body' | 'done'

class MultipartRangeWriter extends Writable {
  private readonly marker: Buffer
  private readonly operations: readonly DiffOperation[]
  private readonly batch: MultipartBatch
  private readonly oldFd: fsp.FileHandle
  private readonly writeOut: (chunk: Buffer) => Promise<void>
  private readonly recordProgress: (bytes: number) => void

  private state: ParserState = 'boundary'
  private pending: Buffer = Buffer.alloc(0)
  private partCursor = 0
  private nextOpIndex: number
  private remainingBodyBytes = 0
  private bytesWrittenToOutput = false

  constructor(options: MultipartParserOptions) {
    super()
    this.marker = Buffer.from(`--${options.boundary}`)
    this.operations = options.operations
    this.batch = options.batch
    this.oldFd = options.oldFd
    this.writeOut = options.writeOut
    this.recordProgress = options.recordProgress
    this.nextOpIndex = options.batch.startIndex
  }

  get wroteAnyOutput(): boolean {
    return this.bytesWrittenToOutput
  }

  override _write(chunk: Buffer, _encoding: BufferEncoding, callback: (error?: Error | null) => void): void {
    this.consumeChunk(chunk).then(
      () => callback(),
      error => callback(error instanceof Error ? error : new Error(String(error)))
    )
  }

  override _final(callback: (error?: Error | null) => void): void {
    this.finish().then(
      () => callback(),
      error => callback(error instanceof Error ? error : new Error(String(error)))
    )
  }

  private async flushCopyOpsUntil(targetIndex: number): Promise<void> {
    while (this.nextOpIndex < targetIndex) {
      const op = this.operations[this.nextOpIndex]

      if (op.kind !== 'copy') {
        throw new Error(`Expected copy operation at index ${this.nextOpIndex}`)
      }

      this.bytesWrittenToOutput = true
      await copyFileRange(this.oldFd, op.start, op.end, this.writeOut)
      this.nextOpIndex++
    }
  }

  private isDone(): boolean {
    return this.state === 'done'
  }

  private async consumeChunk(chunk: Buffer): Promise<void> {
    if (this.isDone()) {
      return
    }

    this.pending = this.pending.length === 0 ? chunk : Buffer.concat([this.pending, chunk])

    while (this.pending.length > 0 && !this.isDone()) {
      if (this.state === 'boundary') {
        if (!this.advancePastBoundary()) {
          return
        }
      } else if (this.state === 'headers') {
        const progressed = await this.advancePastHeaders()

        if (!progressed) {
          return
        }
      } else {
        await this.advanceBody()
      }
    }
  }

  private advancePastBoundary(): boolean {
    const idx = this.pending.indexOf(this.marker)

    if (idx === -1) {
      const keep = Math.max(0, this.marker.length - 1)
      this.pending =
        keep > 0 && this.pending.length > keep ? this.pending.subarray(this.pending.length - keep) : this.pending

      return false
    }

    const afterMarker = idx + this.marker.length

    if (this.pending.length < afterMarker + 2) {
      this.pending = this.pending.subarray(idx)

      return false
    }

    if (this.pending[afterMarker] === 0x2d && this.pending[afterMarker + 1] === 0x2d) {
      throw new Error(
        `Multipart response closed early after ${this.partCursor}/${this.batch.downloadIndices.length} parts`
      )
    }

    let headerStart = afterMarker

    if (this.pending[headerStart] === 0x0d && this.pending[headerStart + 1] === 0x0a) {
      headerStart += 2
    } else if (this.pending[headerStart] === 0x0a) {
      headerStart += 1
    }

    this.pending = this.pending.subarray(headerStart)
    this.state = 'headers'

    return true
  }

  private async advancePastHeaders(): Promise<boolean> {
    const found = findHeaderEnd(this.pending, 0)

    if (!found) {
      if (this.pending.length > 16 * 1024) {
        throw new Error('Multipart part header exceeded 16 KiB')
      }

      return false
    }

    const downloadOpIndex = this.batch.downloadIndices[this.partCursor]
    const op = this.operations[downloadOpIndex]
    const contentRange = extractPartContentRange(found.headerText)

    if (!verifyContentRangeHeader(contentRange, op.start, op.end)) {
      const msg = `Multipart part ${this.partCursor} Content-Range mismatch: got "${contentRange}", expected bytes ${op.start}-${op.end - 1}`
      throw this.bytesWrittenToOutput ? new Error(msg) : new MultipartRejectedError(msg)
    }

    await this.flushCopyOpsUntil(downloadOpIndex)
    this.nextOpIndex = downloadOpIndex + 1
    this.remainingBodyBytes = op.end - op.start
    this.pending = this.pending.subarray(found.end)
    this.state = 'body'

    return true
  }

  private async advanceBody(): Promise<void> {
    const take = Math.min(this.remainingBodyBytes, this.pending.length)
    const slice = this.pending.subarray(0, take)
    this.bytesWrittenToOutput = true
    await this.writeOut(slice)
    this.recordProgress(take)
    this.remainingBodyBytes -= take
    this.pending = this.pending.subarray(take)

    if (this.remainingBodyBytes === 0) {
      this.partCursor++
      this.state = this.partCursor >= this.batch.downloadIndices.length ? 'done' : 'boundary'
    }
  }

  private async finish(): Promise<void> {
    if (this.partCursor !== this.batch.downloadIndices.length || this.remainingBodyBytes !== 0) {
      throw new Error(
        `Truncated multipart response: received ${this.partCursor}/${this.batch.downloadIndices.length} parts`
      )
    }

    await this.flushCopyOpsUntil(this.batch.endIndex)
  }
}

/**
 * A prefetched range: the same checks as streamSingleRangeDirect, collected in memory instead of written out.
 * `noteActivity` hears each arriving chunk; progress is recorded only when the buffer is written in order.
 */
async function fetchSingleRangeBuffer(
  httpExecutor: RangeHttpExecutor,
  url: URL,
  op: DiffOperation,
  baseHeaders: OutgoingHttpHeaders,
  noteActivity: () => void,
  cancellationToken: CancellationToken,
  activeRequests: Set<RangeHttpRequest>
): Promise<Buffer> {
  const chunks: Buffer[] = []

  await streamSingleRangeDirect(
    httpExecutor,
    url,
    op,
    baseHeaders,
    async chunk => {
      chunks.push(chunk)
    },
    noteActivity,
    cancellationToken,
    activeRequests
  )

  return chunks.length === 1 ? chunks[0] : Buffer.concat(chunks, op.end - op.start)
}

async function streamSingleRangeDirect(
  httpExecutor: RangeHttpExecutor,
  url: URL,
  op: DiffOperation,
  baseHeaders: OutgoingHttpHeaders,
  writeOut: (chunk: Buffer) => Promise<void>,
  recordProgress: (bytes: number) => void,
  cancellationToken: CancellationToken,
  activeRequests: Set<RangeHttpRequest>
): Promise<void> {
  const expected = op.end - op.start
  const opened = await openRangeResponse(
    httpExecutor,
    url,
    `bytes=${op.start}-${op.end - 1}`,
    baseHeaders,
    cancellationToken,
    activeRequests
  )

  try {
    if (opened.statusCode !== 206) {
      abortResponse(opened.request, opened.response)
      throw new Error(`Expected HTTP 206 for range ${op.start}-${op.end - 1}, got ${opened.statusCode}`)
    }

    const contentRange = headerValue(opened.response.headers, 'content-range')

    if (!verifyContentRangeHeader(contentRange, op.start, op.end)) {
      abortResponse(opened.request, opened.response)
      throw new Error(`Range Content-Range mismatch: got "${contentRange}", expected bytes ${op.start}-${op.end - 1}`)
    }

    let received = 0
    let overflow: Error | null = null

    const sink = new Writable({
      write(chunk: Buffer, _encoding, callback) {
        received += chunk.length

        if (received > expected) {
          // Named before the abort, whose own 'aborted' event would otherwise be reported instead.
          overflow = new Error(`Range response exceeded ${expected} bytes`)
          abortResponse(opened.request, opened.response)
          callback(overflow)

          return
        }

        writeOut(chunk).then(
          () => {
            recordProgress(chunk.length)
            callback()
          },
          err => callback(err instanceof Error ? err : new Error(String(err)))
        )
      }
    })

    await new Promise<void>((resolve, reject) => {
      opened.response.on('error', err => reject(err instanceof Error ? err : new Error(String(err))))
      opened.response.on('aborted', () => reject(overflow ?? new Error('Range response aborted')))
      sink.on('error', reject)
      sink.on('finish', () => {
        if (received !== expected) {
          reject(new Error(`Range response truncated: got ${received}/${expected} bytes`))

          return
        }

        resolve()
      })
      opened.response.pipe(sink)
    })
  } finally {
    activeRequests.delete(opened.request)
  }
}

async function executeMultipartBatch(
  httpExecutor: RangeHttpExecutor,
  url: URL,
  operations: readonly DiffOperation[],
  batch: MultipartBatch,
  baseHeaders: OutgoingHttpHeaders,
  oldFd: fsp.FileHandle,
  writeOut: (chunk: Buffer) => Promise<void>,
  recordProgress: (bytes: number) => void,
  cancellationToken: CancellationToken,
  activeRequests: Set<RangeHttpRequest>
): Promise<void> {
  if (batch.downloadIndices.length === 0) {
    for (let i = batch.startIndex; i < batch.endIndex; i++) {
      await copyFileRange(oldFd, operations[i].start, operations[i].end, writeOut)
    }

    return
  }

  if (batch.downloadIndices.length === 1) {
    for (let i = batch.startIndex; i < batch.endIndex; i++) {
      const op = operations[i]

      if (op.kind === 'copy') {
        await copyFileRange(oldFd, op.start, op.end, writeOut)
      } else {
        await streamSingleRangeDirect(
          httpExecutor,
          url,
          op,
          baseHeaders,
          writeOut,
          recordProgress,
          cancellationToken,
          activeRequests
        )
      }
    }

    return
  }

  const opened = await openRangeResponse(
    httpExecutor,
    url,
    batch.rangeHeader,
    baseHeaders,
    cancellationToken,
    activeRequests
  )

  try {
    const isRejectedStatus =
      opened.statusCode === 200 ||
      opened.statusCode === 400 ||
      opened.statusCode === 414 ||
      opened.statusCode === 431 ||
      opened.statusCode === 501

    if (isRejectedStatus) {
      abortResponse(opened.request, opened.response)
      throw new MultipartRejectedError(`Server returned HTTP ${opened.statusCode} to multipart Range request`)
    }

    if (opened.statusCode !== 206) {
      abortResponse(opened.request, opened.response)
      throw new Error(`Unexpected HTTP ${opened.statusCode} for multipart Range request`)
    }

    const boundary = parseMultipartBoundary(headerValue(opened.response.headers, 'content-type'))

    if (!boundary) {
      abortResponse(opened.request, opened.response)
      throw new MultipartRejectedError('Multipart Range response did not return multipart/byteranges Content-Type')
    }

    const writer = new MultipartRangeWriter({
      boundary,
      operations,
      batch,
      oldFd,
      writeOut,
      recordProgress
    })

    await new Promise<void>((resolve, reject) => {
      const fail = (err: Error): void => {
        abortResponse(opened.request, opened.response)
        writer.destroy()
        reject(err)
      }

      opened.response.on('error', err => fail(err instanceof Error ? err : new Error(String(err))))
      opened.response.on('aborted', () => fail(new Error('Multipart response aborted')))
      writer.on('error', fail)
      writer.on('finish', resolve)
      opened.response.pipe(writer)
    })
  } finally {
    activeRequests.delete(opened.request)
  }
}

async function executeRemainingSingleRange(
  httpExecutor: RangeHttpExecutor,
  url: URL,
  operations: readonly DiffOperation[],
  startIndex: number,
  baseHeaders: OutgoingHttpHeaders,
  oldFd: fsp.FileHandle,
  writeOut: (chunk: Buffer) => Promise<void>,
  recordProgress: (bytes: number) => void,
  noteActivity: () => void,
  cancellationToken: CancellationToken,
  activeRequests: Set<RangeHttpRequest>
): Promise<void> {
  const prefetched = new Map<number, Promise<Buffer>>()
  let prefetchCursor = startIndex

  const schedulePrefetches = (): void => {
    while (prefetchCursor < operations.length && prefetched.size < SINGLE_RANGE_CONCURRENCY) {
      const idx = prefetchCursor
      const op = operations[idx]

      if (op.kind !== 'download') {
        prefetchCursor++
        continue
      }

      if (op.end - op.start > MAX_PREFETCH_RANGE_BYTES) {
        // Large ranges stream directly in order to keep memory bounded.
        break
      }

      prefetchCursor++
      const promise = fetchSingleRangeBuffer(
        httpExecutor,
        url,
        op,
        baseHeaders,
        noteActivity,
        cancellationToken,
        activeRequests
      )
      // Attach a noop rejection handler so aborting mid-flight never surfaces an unhandled rejection.
      promise.catch(() => undefined)
      prefetched.set(idx, promise)
    }
  }

  try {
    schedulePrefetches()

    for (let i = startIndex; i < operations.length; i++) {
      if (cancellationToken.cancelled) {
        throw new Error('Update download cancelled')
      }

      const op = operations[i]

      if (op.kind === 'copy') {
        await copyFileRange(oldFd, op.start, op.end, writeOut)
        continue
      }

      const prefetch = prefetched.get(i)

      if (prefetch) {
        prefetched.delete(i)
        const buf = await prefetch
        await writeOut(buf)
        recordProgress(buf.length)
        schedulePrefetches()
      } else {
        if (prefetchCursor <= i) {
          prefetchCursor = i + 1
        }

        await streamSingleRangeDirect(
          httpExecutor,
          url,
          op,
          baseHeaders,
          writeOut,
          recordProgress,
          cancellationToken,
          activeRequests
        )
        schedulePrefetches()
      }
    }
  } finally {
    for (const req of activeRequests) {
      abortResponse(req)
    }
  }
}

function createProgressTracker(totalBytes: number, onProgress?: (info: ProgressInfo) => void): (bytes: number) => void {
  if (!onProgress || totalBytes <= 0) {
    return () => undefined
  }

  const startMs = Date.now()
  let nextEmitMs = startMs + 1000
  let transferred = 0
  let delta = 0

  return (bytes: number): void => {
    transferred += bytes
    delta += bytes
    const now = Date.now()

    if (now >= nextEmitMs || transferred >= totalBytes) {
      const elapsedSec = Math.max((now - startMs) / 1000, 0.001)
      nextEmitMs = now + 1000
      onProgress({
        total: totalBytes,
        delta,
        transferred,
        percent: Math.min((transferred / totalBytes) * 100, 100),
        bytesPerSecond: Math.round(transferred / elapsedSec)
      })
      delta = 0
    }
  }
}

async function loadCachedBlockMap(
  cacheDir: string,
  expectedFileSize: number,
  logger: Logger
): Promise<BlockMap | null> {
  const cachedPath = path.join(cacheDir, 'current.blockmap')

  try {
    const raw = await fsp.readFile(cachedPath)
    const parsed = parseGzippedBlockMap(raw)

    if (blockMapTotalSize(parsed) !== expectedFileSize) {
      logger.warn(
        `Cached blockmap size (${blockMapTotalSize(parsed)}) does not match cached archive (${expectedFileSize})`
      )

      return null
    }

    return parsed
  } catch {
    return null
  }
}

async function fetchBlockMap(
  url: URL,
  httpExecutor: RangeHttpExecutor,
  headers: OutgoingHttpHeaders,
  cancellationToken: CancellationToken
): Promise<{ raw: Buffer; parsed: BlockMap }> {
  const raw = await httpExecutor.downloadToBuffer(url, { headers, cancellationToken })
  const parsed = parseGzippedBlockMap(raw)

  return { raw, parsed }
}

export async function cachePendingBlockMap(params: {
  zipUrl: URL
  expectedSize?: number
  pendingCacheDir: string
  headers: OutgoingHttpHeaders
  cancellationToken: CancellationToken
  httpExecutor: RangeHttpExecutor
  logger: Logger
}): Promise<void> {
  const pendingPath = path.join(params.pendingCacheDir, 'current.blockmap')

  if (fs.existsSync(pendingPath)) {
    return
  }

  // Optional, and awaited after the archive is verified, so it gets a deadline: electron-updater's request timeout
  // listens for Node's 'socket' event, which Electron's net requests never emit.
  const fetchToken = new electronUpdater.CancellationToken(params.cancellationToken)
  const deadline = setTimeout(() => fetchToken.cancel(), BLOCKMAP_CACHE_DEADLINE_MS)

  try {
    const blockMapUrl = resolveNewMacBlockMapUrl(params.zipUrl)
    const { raw, parsed } = await fetchBlockMap(blockMapUrl, params.httpExecutor, params.headers, fetchToken)

    if (params.expectedSize != null && blockMapTotalSize(parsed) !== params.expectedSize) {
      params.logger.warn(`Ignoring blockmap "${blockMapUrl.href}": size mismatch`)

      return
    }

    await fsp.mkdir(params.pendingCacheDir, { recursive: true })
    await fsp.writeFile(pendingPath, raw)
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error)
    params.logger.warn(`Unable to cache macOS blockmap for next differential update: ${message}`)
  } finally {
    clearTimeout(deadline)
    fetchToken.dispose()
  }
}

async function writeWithBackpressure(stream: fs.WriteStream, chunk: Buffer): Promise<void> {
  if (stream.write(chunk)) {
    return
  }

  await new Promise<void>((resolve, reject) => {
    const onError = (err: Error): void => {
      stream.removeListener('drain', onDrain)
      reject(err)
    }

    const onDrain = (): void => {
      stream.removeListener('error', onError)
      resolve()
    }

    stream.once('error', onError)
    stream.once('drain', onDrain)
  })
}

async function assembleDifferentialFile(params: {
  operations: readonly DiffOperation[]
  downloadBytes: number
  expectedSha512?: string
  url: URL
  oldFilePath: string
  installerPath: string
  baseHeaders: OutgoingHttpHeaders
  isUseMultipleRangeRequest: boolean
  httpExecutor: RangeHttpExecutor
  cancellationToken: CancellationToken
  logger: Logger
  onProgress?: (info: ProgressInfo) => void
}): Promise<void> {
  const oldFd = await fsp.open(params.oldFilePath, 'r')
  const outStream = fs.createWriteStream(params.installerPath)
  const hash = crypto.createHash('sha512')
  const activeRequests = new Set<RangeHttpRequest>()
  const recordProgress = createProgressTracker(params.downloadBytes, params.onProgress)

  // electron-updater's request timeout never arms under Electron (it listens for Node's 'socket' event), so a range
  // that stops sending would otherwise hold the attempt forever instead of reaching the full-download fallback.
  let idleTimer: ReturnType<typeof setTimeout> | undefined
  let reportStall: (error: Error) => void = () => undefined
  const stalled = new Promise<never>((_resolve, reject) => {
    reportStall = reject
  })
  stalled.catch(() => undefined)

  const noteActivity = (): void => {
    clearTimeout(idleTimer)
    idleTimer = setTimeout(
      () => reportStall(new Error(`No differential download progress for ${RANGE_IDLE_TIMEOUT_MS / 1000} s`)),
      RANGE_IDLE_TIMEOUT_MS
    )
  }

  const writeOut = async (chunk: Buffer): Promise<void> => {
    noteActivity()
    hash.update(chunk)
    await writeWithBackpressure(outStream, chunk)
  }

  const streamError = new Promise<never>((_resolve, reject) => {
    outStream.once('error', reject)
  })
  streamError.catch(() => undefined)

  const onCancel = (): void => {
    for (const req of activeRequests) {
      abortResponse(req)
    }
  }

  params.cancellationToken.once('cancel', onCancel)

  try {
    const run = async (): Promise<void> => {
      if (!params.isUseMultipleRangeRequest) {
        await executeRemainingSingleRange(
          params.httpExecutor,
          params.url,
          params.operations,
          0,
          params.baseHeaders,
          oldFd,
          writeOut,
          recordProgress,
          noteActivity,
          params.cancellationToken,
          activeRequests
        )

        return
      }

      const batches = partitionMultipartBatches(params.operations)

      for (const batch of batches) {
        try {
          await executeMultipartBatch(
            params.httpExecutor,
            params.url,
            params.operations,
            batch,
            params.baseHeaders,
            oldFd,
            writeOut,
            recordProgress,
            params.cancellationToken,
            activeRequests
          )
        } catch (error) {
          if (error instanceof MultipartRejectedError) {
            params.logger.info(`Multipart Range rejected (${error.message}); switching to single-range differential`)
            await executeRemainingSingleRange(
              params.httpExecutor,
              params.url,
              params.operations,
              batch.startIndex,
              params.baseHeaders,
              oldFd,
              writeOut,
              recordProgress,
              noteActivity,
              params.cancellationToken,
              activeRequests
            )

            return
          }

          throw error
        }
      }
    }

    noteActivity()
    await Promise.race([run(), streamError, stalled])
    await new Promise<void>((resolve, reject) => {
      outStream.once('error', reject)
      outStream.end(() => resolve())
    })

    if (params.expectedSha512) {
      const actual = hash.digest('base64')

      if (actual !== params.expectedSha512) {
        throw Object.assign(new Error(`sha512 checksum mismatch, expected ${params.expectedSha512}, got ${actual}`), {
          code: 'ERR_CHECKSUM_MISMATCH'
        })
      }
    }
  } finally {
    clearTimeout(idleTimer)
    params.cancellationToken.removeListener('cancel', onCancel)

    for (const req of activeRequests) {
      abortResponse(req)
    }

    outStream.destroy()
    await oldFd.close().catch(() => undefined)
  }
}

export async function runMacDifferentialDownload(params: MacDifferentialDownloadParams): Promise<boolean> {
  const { fileInfo, downloadUpdateOptions, logger } = params
  const expectedNewSize = fileInfo.info.size

  if (!expectedNewSize || expectedNewSize <= 0) {
    logger.warn('Skipping macOS differential download: target file size missing from feed')

    return true
  }

  try {
    const oldStat = await fsp.stat(params.oldFilePath)
    const newBlockMapUrl = resolveNewMacBlockMapUrl(fileInfo.url)
    const newBlockMap = await fetchBlockMap(
      newBlockMapUrl,
      params.httpExecutor,
      downloadUpdateOptions.requestHeaders,
      downloadUpdateOptions.cancellationToken
    )

    if (blockMapTotalSize(newBlockMap.parsed) !== expectedNewSize) {
      logger.warn(
        `New blockmap size (${blockMapTotalSize(newBlockMap.parsed)}) does not match feed size (${expectedNewSize})`
      )

      return true
    }

    await fsp.mkdir(params.pendingCacheDir, { recursive: true })
    await fsp.writeFile(path.join(params.pendingCacheDir, 'current.blockmap'), newBlockMap.raw)

    let oldBlockMap = await loadCachedBlockMap(params.cacheDir, oldStat.size, logger)

    if (!oldBlockMap) {
      const previousTags = extractPreviousTags(downloadUpdateOptions.updateInfoAndProvider.info)
      const oldBlockMapUrl = resolveOldMacBlockMapUrl(
        fileInfo.url,
        params.appVersion,
        downloadUpdateOptions.updateInfoAndProvider.info.version,
        previousTags,
        params.previousBlockmapBaseUrlOverride
      )
      logger.info(`No cached macOS blockmap; fetching "${oldBlockMapUrl.href}"`)
      const fetchedOld = await fetchBlockMap(
        oldBlockMapUrl,
        params.httpExecutor,
        downloadUpdateOptions.requestHeaders,
        downloadUpdateOptions.cancellationToken
      )

      if (blockMapTotalSize(fetchedOld.parsed) !== oldStat.size) {
        logger.warn(
          `Old blockmap size (${blockMapTotalSize(fetchedOld.parsed)}) does not match cached update.zip (${oldStat.size})`
        )

        return true
      }

      oldBlockMap = fetchedOld.parsed
    }

    const { operations, copyBytes, downloadBytes } = computeDifferentialOperations(
      oldBlockMap,
      newBlockMap.parsed,
      expectedNewSize
    )

    if (copyBytes === 0) {
      logger.info('No reusable blocks in cached macOS archive; falling back to full download')

      return true
    }

    logger.info(
      `macOS differential plan: ${downloadBytes} / ${expectedNewSize} bytes (${Math.round((downloadBytes * 100) / expectedNewSize)}%)`
    )

    await assembleDifferentialFile({
      operations,
      downloadBytes,
      expectedSha512: fileInfo.info.sha512,
      url: fileInfo.url,
      oldFilePath: params.oldFilePath,
      installerPath: params.installerPath,
      baseHeaders: downloadUpdateOptions.requestHeaders,
      isUseMultipleRangeRequest: params.isUseMultipleRangeRequest,
      httpExecutor: params.httpExecutor,
      cancellationToken: downloadUpdateOptions.cancellationToken,
      logger,
      onProgress: params.onProgress
    })

    return false
  } catch (error) {
    if (downloadUpdateOptions.cancellationToken.cancelled) {
      throw error
    }

    const message = error instanceof Error ? (error.stack ?? error.message) : String(error)
    logger.error(`Cannot download macOS update differentially, falling back to full download: ${message}`)

    return true
  }
}
