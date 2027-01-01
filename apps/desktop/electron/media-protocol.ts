import { fileUrlToNativePath, isRootedPosixPath } from '../../shared/src/file-url'

import { httpStatusError, readStatusCode } from './api-transport'
import { isUrlOverrideBackend, type RegistryBackendRequestScope } from './connection-config'
import { isMissingFileError } from './hardening'
import { type GatewayEndpoint, nativeGatewayHttpHeaders } from './local-gateway'
import { requestWithOauthFallback } from './oauth-rest-request'

const STREAMABLE_MEDIA_EXTENSIONS = [
  '.avi',
  '.flac',
  '.m4a',
  '.mkv',
  '.mov',
  '.mp3',
  '.mp4',
  '.ogg',
  '.opus',
  '.wav',
  '.webm'
] as const

const FORWARDED_MEDIA_REQUEST_HEADERS = ['accept', 'if-modified-since', 'if-none-match', 'if-range', 'range'] as const

// A scheme or drive, a root, or a home prefix: resolvable without a session.
const ABSOLUTE_PATH_RE = /^(?:[a-z][a-z\d+.-]*:|[\\/~])/i

export const MEDIA_PROTOCOL = 'hermes-media'

/** The most of a remote clip one gateway request carries. */
export const REMOTE_MEDIA_CHUNK_BYTES = 2 * 1024 * 1024

const OPEN_OR_CLOSED_RANGE_RE = /^bytes=(\d+)-(\d*)$/
const CONTENT_RANGE_RE = /^bytes (\d+)-(\d+)\/(\d+)$/

type MediaProtocolMode = 'remote' | 'stream'

interface MediaProtocolTarget {
  connectionId?: string
  filePath: string
  mode: MediaProtocolMode
  profile?: string
  sessionId?: string
}

export interface MediaRemoteScope {
  connectionId?: string
  profile?: string
}

export interface MediaRemoteConnection extends RegistryBackendRequestScope {
  authMode?: 'native' | 'oauth' | 'token'
  baseUrl: string
  gatewayEndpoint?: GatewayEndpoint
  headers?: Record<string, string>
  mode?: 'local' | 'remote'
  token?: null | string
}

type MediaRequestMethod = 'GET' | 'HEAD'

export interface MediaProtocolDependencies {
  ensureRemoteBearer: (baseUrl: string) => Promise<null | string>
  fetchLocal: (resolvedPath: string, headers: Headers, method: MediaRequestMethod) => Promise<Response>
  fetchRemote: (url: string, headers: Headers, method: MediaRequestMethod) => Promise<Response>
  fetchRemoteWithCookies: (url: string, headers: Headers, method: MediaRequestMethod) => Promise<Response>
  resolveLocalFile: (filePath: string) => Promise<string>
  resolveRemoteConnection: (scope: MediaRemoteScope) => Promise<MediaRemoteConnection>
}

function parseMediaProtocolTarget(rawUrl: string): MediaProtocolTarget {
  const url = new URL(rawUrl)
  const mode = url.hostname as MediaProtocolMode

  if (mode !== 'remote' && mode !== 'stream') {
    throw new Error('Unsupported media protocol target')
  }

  const filePath = decodeURIComponent(url.pathname.replace(/^\/+/, ''))

  if (!filePath) {
    throw new Error('Missing media path')
  }

  const connectionId = url.searchParams.get('connectionId')?.trim() || undefined
  const profile = url.searchParams.get('profile')?.trim() || undefined
  const sessionId = url.searchParams.get('sessionId')?.trim() || undefined

  return { connectionId, filePath, mode, profile, sessionId }
}

/**
 * The file name a native save of a `hermes-media://` URL should offer. The
 * media path rides percent-encoded in the URL, so Chromium's own guess flattens
 * the whole path into the name (`C__Users_me_Videos_clip.mp4`). Returns null
 * for any other URL so ordinary downloads keep Chromium's name.
 */
export function mediaProtocolDownloadName(rawUrl: string): null | string {
  let target: MediaProtocolTarget

  try {
    if (new URL(rawUrl).protocol !== `${MEDIA_PROTOCOL}:`) {
      return null
    }

    target = parseMediaProtocolTarget(rawUrl)
  } catch {
    return null
  }

  // Media paths come from the agent's OS: split on both separators.
  return target.filePath.split(/[\\/]/).filter(Boolean).pop() || null
}

/**
 * The native path a media `file:` URL names. Agents write these URLs by hand, and a name may hold a
 * `%` that starts no escape (`100%.mp4`), which the gateway reads as written. That `%` is escaped
 * before the shared parser reads the URL, so the name plays while an encoded separator (`%2f`,
 * `%5c`, or one encoded twice) is still refused.
 */
function mediaFileUrlPath(fileUrl: string): null | string {
  return fileUrlToNativePath(fileUrl.replace(/%(?![0-9a-f]{2})/gi, '%25'))
}

function nativeMediaPath(filePath: string): null | string {
  return /^file:/i.test(filePath) ? mediaFileUrlPath(filePath) : filePath
}

export function isStreamableMediaPath(filePath: string): boolean {
  const mediaPath = nativeMediaPath(filePath)

  if (mediaPath === null) {
    return false
  }

  const lower = mediaPath.toLowerCase()

  return STREAMABLE_MEDIA_EXTENSIONS.some(extension => lower.endsWith(extension))
}

export function mediaRequestHeaders(source: Headers): Headers {
  const forwarded = new Headers()

  for (const name of FORWARDED_MEDIA_REQUEST_HEADERS) {
    const value = source.get(name)

    if (value) {
      forwarded.set(name, value)
    }
  }

  return forwarded
}

export function remoteMediaEndpoint(baseUrl: string, filePath: string, profile?: string, sessionId?: string): string {
  const normalizedBase = baseUrl.replace(/\/+$/, '')
  const url = new URL(`${normalizedBase}/api/files/stream`)

  if (url.protocol !== 'http:' && url.protocol !== 'https:') {
    throw new Error(`Unsupported Hermes backend URL protocol: ${url.protocol}`)
  }

  if (/^file:/i.test(filePath)) {
    const nativePath = mediaFileUrlPath(filePath)

    if (nativePath === null) {
      throw new Error('Invalid media file URL')
    }

    // Older gateways accept native POSIX paths, not file URIs. Keep that
    // lossless contract, but leave drive letters and UNC hosts (a native path
    // not starting with `/`) to the gateway.
    if (nativePath.startsWith('/')) {
      filePath = nativePath
    }
  }

  url.searchParams.set('path', filePath)

  if (profile) {
    url.searchParams.set('profile', profile)
  }

  // The gateway resolves a session-relative clip (`attachments/…`) only against its session.
  if (sessionId) {
    url.searchParams.set('session_id', sessionId)
  }

  return url.toString()
}

/** The gateway requests for a clip, in order. The first names the chat that owns it, for a file only
 *  that chat's Docker sandbox has. A gateway answers 404 for a chat it does not know (a new one, or one
 *  from before the profile's override), so an absolute path is then asked for without the chat. It still
 *  names the profile: the gateway's default profile can hold another file at that path. */
function clipEndpoints(connection: MediaRemoteConnection, target: MediaProtocolTarget): string[] {
  const { filePath, sessionId } = target
  const override = isUrlOverrideBackend(connection)
  // Shared backends and an override's gateway serve several profiles, so the clip names its owner's.
  const named = override || connection.mode !== 'remote' || connection.sharedRemote || connection.sharedPrimary
  const profile = named ? (override && connection.remoteProfile) || target.profile : undefined
  const endpoint = (chat?: string) => remoteMediaEndpoint(connection.baseUrl, filePath, profile, chat)
  const plain = endpoint(ABSOLUTE_PATH_RE.test(filePath) ? undefined : sessionId)

  return sessionId ? [...new Set([endpoint(sessionId), plain])] : [plain]
}

/** Whether only the local gateway can have a clip this disk does not: a Docker agent's container path
 *  (`/workspace/…`), which the gateway maps to the chat's sandbox (#174094). A refused read or a
 *  network share is not one. */
function isSandboxClip(target: MediaProtocolTarget, nativePath: null | string, error: unknown): boolean {
  return Boolean(target.sessionId && nativePath && isRootedPosixPath(nativePath) && isMissingFileError(error))
}

/** What `response` serves of the range `from`..`last`, or null when it is not a part of that range:
 *  another start, an end past `last` or before `from`, or no size to place it in. */
function servedRange(response: Response, from: number, last: number): null | { end: number; size: number } {
  const [start, end, size] = (CONTENT_RANGE_RE.exec(response.headers.get('content-range') ?? '') ?? [])
    .slice(1)
    .map(Number)

  return response.status === 206 && start === from && end >= from && end <= last && end < size ? { end, size } : null
}

/**
 * Answers a renderer's request for a remote clip from bounded gateway ranges.
 *
 * Chromium opens six HTTP/1.1 connections per host, and on a gateway signed in with cookies REST and
 * WS-ticket minting share them with remote media. A `<video>` stops reading once it has buffered enough
 * but keeps its request open, so a gateway stream piped straight through holds a connection until
 * Chromium gives the idle request up. Six paused clips held every one of them for 15 seconds, and a
 * ticket mint waits eight.
 *
 * The renderer still gets one response for the range it asked for: behind a custom scheme Chromium takes
 * a short 206 for a truncated file. Each gateway range is read to its end, which frees its connection,
 * and the next one is asked for only when the renderer reads on.
 */
async function remoteMediaInChunks(
  requestedRange: null | string,
  fetchRange: (range: null | string) => Promise<Response>
): Promise<Response> {
  const requested = OPEN_OR_CLOSED_RANGE_RE.exec(requestedRange ?? 'bytes=0-')

  // A suffix or multi-range request cannot be split without the file's size.
  if (!requested) {
    return await fetchRange(requestedRange)
  }

  const start = Number(requested[1])
  let last = requested[2] ? Number(requested[2]) : Infinity
  const chunkEnd = (from: number) => Math.min(last, from + REMOTE_MEDIA_CHUNK_BYTES - 1)
  const fetchChunk = (from: number) => fetchRange(`bytes=${from}-${chunkEnd(from)}`)

  const first = await fetchChunk(start)
  const served = servedRange(first, start, chunkEnd(start))

  // A refusal, or a gateway that ignored the range and sent the whole file: hand it on as it came.
  if (!served) {
    return first
  }

  const { size } = served
  const headers = new Headers(first.headers)
  let next = start

  last = Math.min(last, size - 1)
  headers.set('content-length', String(last - start + 1))

  if (requestedRange) {
    headers.set('content-range', `bytes ${start}-${last}/${size}`)
  } else {
    headers.delete('content-range')
  }

  type Controller = ReadableStreamDefaultController<Uint8Array>

  const deliver = async (controller: Controller, response: Response, end: number) => {
    controller.enqueue(new Uint8Array(await response.arrayBuffer()))
    next = end + 1

    if (next > last) {
      controller.close()
    }
  }

  const body = new ReadableStream<Uint8Array>(
    {
      start: controller => deliver(controller, first, served.end),
      async pull(controller) {
        const response = await fetchChunk(next)
        const chunk = servedRange(response, next, chunkEnd(next))

        // Bytes of another range, or of a file that changed size, would corrupt what was already sent.
        if (chunk?.size !== size) {
          await response.body?.cancel()
          throw new Error('Remote media range unavailable')
        }

        await deliver(controller, response, chunk.end)
      }
    },
    // Zero, so a chunk is fetched for a read and never ahead of one.
    { highWaterMark: 0 }
  )

  return new Response(body, { headers, status: requestedRange ? 206 : 200 })
}

/** One clip request with the credentials its gateway takes. */
async function fetchFromGateway(
  dependencies: MediaProtocolDependencies,
  connection: MediaRemoteConnection,
  endpoint: string,
  headers: Headers,
  method: MediaRequestMethod
): Promise<Response> {
  // The gateway's configured extra headers (access-proxy gates) travel on
  // every remote request; forwarded range/cache negotiation headers win.
  for (const [name, value] of Object.entries(connection.headers ?? {})) {
    if (!headers.has(name)) {
      headers.set(name, value)
    }
  }

  if (connection.authMode === 'oauth') {
    return await requestWithOauthFallback(connection.baseUrl, {
      ensureNativeAccessToken: dependencies.ensureRemoteBearer,
      requestWithBearer: bearer => {
        headers.set('authorization', `Bearer ${bearer}`)

        return dependencies.fetchRemote(endpoint, headers, method)
      },
      requestWithCookie: async () => {
        const response = await dependencies.fetchRemoteWithCookies(endpoint, headers, method)

        // Fetch resolves HTTP errors; translate only the auth verdict so
        // the shared fallback can preserve a failed native refresh.
        if (response.status === 401 || response.status === 403) {
          await response.body?.cancel()
          throw httpStatusError(response.status, 'Remote media authentication unavailable')
        }

        return response
      }
    })
  }

  if (connection.gatewayEndpoint) {
    // Attached host gateways mint a single-use grant per Range/HEAD request.
    const nativeHeaders = await nativeGatewayHttpHeaders(
      { baseUrl: connection.baseUrl, gatewayEndpoint: connection.gatewayEndpoint },
      endpoint,
      undefined,
      method
    )

    for (const [name, value] of Object.entries(nativeHeaders)) {
      headers.set(name, value)
    }

    return await dependencies.fetchRemote(endpoint, headers, method)
  }

  if (!connection.token) {
    return new Response('Remote media authentication unavailable', { status: 401 })
  }

  headers.set('x-hermes-session-token', connection.token)

  return await dependencies.fetchRemote(endpoint, headers, method)
}

/** Fetches one clip, the whole of it or a range at a time. The first answer settles which of the clip's
 *  endpoints has it, so the ranges of one response all come from the same file. */
function clipFetcher(
  dependencies: MediaProtocolDependencies,
  connection: MediaRemoteConnection,
  target: MediaProtocolTarget,
  forwarded: Headers,
  method: MediaRequestMethod
) {
  let endpoints = clipEndpoints(connection, target)

  return async function fetchClip(range: null | string): Promise<Response> {
    const [endpoint, ...others] = endpoints
    // `fetchFromGateway` writes credentials into the headers it is given. A copy per request keeps one
    // request's bearer or single-use ticket out of the next.
    const headers = new Headers(forwarded)

    if (range) {
      headers.set('range', range)
    }

    const response = await fetchFromGateway(dependencies, connection, endpoint, headers, method)

    if (response.status === 404 && others.length > 0) {
      await response.body?.cancel()
      endpoints = others

      return await fetchClip(range)
    }

    endpoints = [endpoint]

    return response
  }
}

export function createMediaProtocolHandler(dependencies: MediaProtocolDependencies) {
  return async (request: Pick<Request, 'headers' | 'method' | 'url'>): Promise<Response> => {
    if (request.method !== 'GET' && request.method !== 'HEAD') {
      return new Response('Method not allowed', {
        headers: { allow: 'GET, HEAD' },
        status: 405
      })
    }

    const method: MediaRequestMethod = request.method
    let target: MediaProtocolTarget

    try {
      target = parseMediaProtocolTarget(request.url)
    } catch {
      return new Response('Media not found', { status: 404 })
    }

    if (!isStreamableMediaPath(target.filePath)) {
      return new Response('Unsupported media type', { status: 415 })
    }

    const headers = mediaRequestHeaders(request.headers)

    // A local owner's clip may still be a `file:` URL; the WSL bridge and disk read native paths.
    const nativePath = nativeMediaPath(target.filePath)

    // Null when the local gateway must be asked. Disk first, so a real host file still wins.
    const streamLocal = async (): Promise<null | Response> => {
      try {
        const resolvedPath = await dependencies.resolveLocalFile(nativePath ?? '')

        if (!isStreamableMediaPath(resolvedPath)) {
          return new Response('Unsupported media type', { status: 415 })
        }

        return await dependencies.fetchLocal(resolvedPath, headers, method)
      } catch (error) {
        return isSandboxClip(target, nativePath, error) ? null : new Response('Media not found', { status: 404 })
      }
    }

    const local = target.mode === 'stream' ? await streamLocal() : null

    if (local) {
      return local
    }

    try {
      const connection = await dependencies.resolveRemoteConnection({
        connectionId: target.connectionId,
        profile: target.profile
      })

      // A `local` owner can still resolve to an SSH/URL profile override; only a backend that
      // resolves to this machine reads the clip from local disk.
      if (connection.mode !== 'remote' && target.mode !== 'stream') {
        const response = await streamLocal()

        if (response) {
          return response
        }
      }

      const fetchClip = clipFetcher(dependencies, connection, target, headers, method)

      return method === 'HEAD' ? await fetchClip(null) : await remoteMediaInChunks(headers.get('range'), fetchClip)
    } catch (error) {
      const status = readStatusCode(error)

      return new Response('Remote media unavailable', { status: status === 401 || status === 403 ? status : 502 })
    }
  }
}
