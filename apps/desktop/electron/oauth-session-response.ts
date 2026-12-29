import { Buffer } from 'node:buffer'

import {
  ConditionalCacheConflictError,
  headerValue,
  httpStatusError,
  type JsonCacheValue,
  type NotModifiedResolution
} from './api-transport'

// Response-stream extraction based on Bartok9's #99135 (original issue #72530).
export interface OauthResponseLike {
  on(event: 'data', cb: (chunk: Buffer) => void): void
  on(event: 'error', cb: (error: Error) => void): void
  on(event: 'end', cb: () => void): void
  statusCode?: number
  headers: Record<string, string | string[] | undefined>
}

export interface WireOauthResponseOptions {
  url: string
  isTimedOut: () => boolean
  clearTimer: () => void
  resolve: (value: unknown) => void
  reject: (error: Error) => void
  /** Observe the response's `Set-Cookie` header(s) at wire time (#61457). */
  onSetCookies?: (setCookie: string | string[] | undefined) => void
  /** Return cached JSON value on 304 Not Modified when conditional GET hit. */
  onNotModified?: (etag: string) => NotModifiedResolution
  /** Record an ETag + raw JSON payload on 200 OK for future conditional GETs. */
  onEtag?: (etag: string, rawJson: string) => void
}

export function wireOauthSessionResponse(res: OauthResponseLike, opts: WireOauthResponseOptions): void {
  const { url, isTimedOut, clearTimer, resolve, reject } = opts
  const chunks: Buffer[] = []
  let settled = false

  // Headers exist the moment the response event fires — capture before the
  // body drains so a fast body can't race the capture.
  try {
    opts.onSetCookies?.(res.headers['set-cookie'] as string | string[] | undefined)
  } catch {
    // observation must never affect the request
  }

  res.on('data', chunk => {
    if (!settled && !isTimedOut()) {
      chunks.push(Buffer.from(chunk))
    }
  })
  // Electron emits post-header loader failures on the response, not the request.
  // Keep the listener after settlement: a late error must not become uncaught.
  res.on('error', error => {
    if (settled || isTimedOut()) {
      return
    }

    settled = true
    chunks.length = 0
    clearTimer()
    reject(error)
  })
  res.on('end', () => {
    if (settled || isTimedOut()) {
      return
    }

    settled = true
    clearTimer()
    const text = Buffer.concat(chunks).toString('utf8')
    chunks.length = 0
    const statusCode = res.statusCode || 500
    const etag = headerValue(res.headers, 'etag')

    if (statusCode === 304) {
      const cached = opts.onNotModified?.(etag)

      if (cached?.status === 'hit') {
        resolve(cached.value)

        return
      }

      if (cached?.status === 'conflict') {
        reject(new ConditionalCacheConflictError(url))

        return
      }

      reject(httpStatusError(304, text || 'Not Modified'))

      return
    }

    if (statusCode >= 400) {
      reject(httpStatusError(statusCode, text))

      return
    }

    if (!text) {
      resolve(null)

      return
    }

    const looksHtml = /^\s*<(?:!doctype|html)/i.test(text)
    const contentType = String(res.headers['content-type'] || res.headers['Content-Type'] || '')

    if (looksHtml || contentType.includes('text/html')) {
      reject(new Error(`Expected JSON from ${url} but got HTML (status ${statusCode}).`))

      return
    }

    try {
      const parsed = JSON.parse(text) as JsonCacheValue

      if (statusCode === 200 && etag) {
        opts.onEtag?.(etag, text)
      }

      resolve(parsed)
    } catch {
      reject(new Error(`Invalid JSON from ${url} (status ${statusCode}): ${text.slice(0, 200)}`))
    }
  })
}
