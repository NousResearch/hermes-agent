/**
 * Unit + live-transport tests for the Electron main process's Hermes REST
 * retry policy (#92976 / PR #92977 salvage).
 *
 * The live tests run REAL node http servers that misbehave the way the
 * reported backend does (closing sockets under burst keep-alive traffic) and
 * prove two things end to end:
 *
 *  - idempotent GETs that die with ECONNRESET are retried and succeed, where
 *    a single bare attempt (pre-PR behavior) surfaces the raw reset;
 *  - a POST whose socket is reset AFTER the server processed it is NOT
 *    retried: the server-side hit counter stays at 1 and the error surfaces.
 */
import http from 'node:http'
import type { AddressInfo } from 'node:net'
import zlib from 'node:zlib'

import { afterAll, describe, expect, it, vi } from 'vitest'

import {
  ACCEPT_ENCODING_JSON,
  conditionalCacheScope,
  ConditionalJsonCache,
  decodeResponseBody,
  decodeResponseBodyAsync,
  destroyKeepaliveAgents,
  htmlResponseError,
  httpStatusError,
  isIdempotentMethod,
  isTransientTransportError,
  jsonAgentFor,
  type JsonCacheValue,
  prepareConditionalHeaders,
  readStatusCode,
  resolveNotModified,
  shouldRetryRequest,
  wantsCompressedJson,
  wireJsonHttpRequest,
  wireJsonHttpResponse,
  withConditionalConflictRetry,
  withRequestDeadline,
  withRetry
} from './api-transport'

function errWithCode(code: string, message = code): NodeJS.ErrnoException {
  const e: NodeJS.ErrnoException = new Error(message)
  e.code = code

  return e
}

afterAll(() => {
  destroyKeepaliveAgents()
})

describe('isTransientTransportError', () => {
  it('accepts transient socket-level codes and messages', () => {
    for (const code of ['ECONNRESET', 'ECONNREFUSED', 'EPIPE', 'ETIMEDOUT', 'ENOTFOUND', 'EAI_AGAIN']) {
      expect(isTransientTransportError(errWithCode(code))).toBe(true)
    }

    expect(isTransientTransportError(new Error('socket hang up'))).toBe(true)
    expect(isTransientTransportError(new Error('read ECONNRESET'))).toBe(true)
  })

  it('rejects non-transport errors', () => {
    expect(isTransientTransportError(new Error('404: not found'))).toBe(false)
    expect(isTransientTransportError(new Error('Invalid JSON from http://x'))).toBe(false)
    expect(isTransientTransportError(null)).toBe(false)
    expect(isTransientTransportError(undefined)).toBe(false)
  })
})

describe('isIdempotentMethod', () => {
  it.each([
    ['GET', true],
    ['get', true],
    ['HEAD', true],
    ['OPTIONS', true],
    ['POST', false],
    ['PUT', false],
    ['PATCH', false],
    ['DELETE', false],
    [undefined, true] // node http defaults omitted method to GET
  ])('%s -> %s', (method, expected) => {
    expect(isIdempotentMethod(method)).toBe(expected)
  })
})

describe('shouldRetryRequest truth table', () => {
  const reset = () => errWithCode('ECONNRESET', 'read ECONNRESET')
  const refused = () => errWithCode('ECONNREFUSED', 'connect ECONNREFUSED 127.0.0.1:1')
  const hangUp = () => new Error('socket hang up')

  it('GET: retries any transient error regardless of body state', () => {
    expect(shouldRetryRequest(reset(), 'GET', { bodySent: true })).toBe(true)
    expect(shouldRetryRequest(reset(), 'GET', { bodySent: false })).toBe(true)
    expect(shouldRetryRequest(hangUp(), 'HEAD', { bodySent: true })).toBe(true)
  })

  it('GET: never retries non-transport errors (HTTP 4xx/5xx surfaced as Error)', () => {
    expect(shouldRetryRequest(new Error('500: boom'), 'GET', { bodySent: true })).toBe(false)
  })

  it('POST: retries when the connection provably never happened', () => {
    expect(shouldRetryRequest(refused(), 'POST', { bodySent: false })).toBe(true)
    expect(shouldRetryRequest(refused(), 'POST', { bodySent: true })).toBe(true) // refused == nothing sent
    expect(shouldRetryRequest(errWithCode('ENOTFOUND'), 'PUT', { bodySent: false })).toBe(true)
  })

  it('POST: retries transient errors thrown before the body was flushed', () => {
    expect(shouldRetryRequest(reset(), 'POST', { bodySent: false })).toBe(true)
    expect(shouldRetryRequest(hangUp(), 'DELETE', { bodySent: false })).toBe(true)
  })

  it('POST: does NOT retry ambiguous resets after the body went out', () => {
    expect(shouldRetryRequest(reset(), 'POST', { bodySent: true })).toBe(false)
    expect(shouldRetryRequest(hangUp(), 'POST', { bodySent: true })).toBe(false)
    expect(shouldRetryRequest(errWithCode('EPIPE'), 'PUT', { bodySent: true })).toBe(false)
    expect(shouldRetryRequest(errWithCode('ETIMEDOUT'), 'DELETE', { bodySent: true })).toBe(false)
  })

  it('POST: conservative when request state is unknown', () => {
    // No bodySent flag at all — treat as "may have been sent", don't retry.
    expect(shouldRetryRequest(reset(), 'POST', {})).toBe(false)
    expect(shouldRetryRequest(reset(), 'POST')).toBe(false)
  })
})

describe('withRetry', () => {
  const noDelay = { delayFn: () => Promise.resolve() }

  it('retries a GET through transient failures and resolves', async () => {
    let attempts = 0

    const result = await withRetry(
      () => {
        attempts += 1

        if (attempts < 3) {
          return Promise.reject(errWithCode('ECONNRESET'))
        }

        return Promise.resolve('ok')
      },
      { method: 'GET', ...noDelay }
    )

    expect(result).toBe('ok')
    expect(attempts).toBe(3)
  })

  it('gives each attempt a fresh requestState', async () => {
    const seen: boolean[] = []
    let attempts = 0
    await withRetry(
      (state: any) => {
        seen.push(state.bodySent)
        state.bodySent = true
        attempts += 1

        if (attempts < 2) {
          return Promise.reject(errWithCode('ECONNREFUSED'))
        }

        return Promise.resolve(null)
      },
      { method: 'POST', ...noDelay }
    )
    expect(seen).toEqual([false, false])
  })

  it('does not retry a POST that failed after the body was flushed', async () => {
    let attempts = 0
    await expect(
      withRetry(
        (state: any) => {
          attempts += 1
          state.bodySent = true

          return Promise.reject(errWithCode('ECONNRESET', 'read ECONNRESET'))
        },
        { method: 'POST', ...noDelay }
      )
    ).rejects.toThrow('read ECONNRESET')
    expect(attempts).toBe(1)
  })

  it('retries a POST on ECONNREFUSED (never reached the server)', async () => {
    let attempts = 0
    await expect(
      withRetry(
        () => {
          attempts += 1

          return Promise.reject(errWithCode('ECONNREFUSED'))
        },
        { method: 'POST', maxRetries: 2, ...noDelay }
      )
    ).rejects.toThrow('ECONNREFUSED')
    expect(attempts).toBe(3)
  })

  it('bounds retries at maxRetries even for GET', async () => {
    let attempts = 0
    await expect(
      withRetry(
        () => {
          attempts += 1

          return Promise.reject(errWithCode('ECONNRESET'))
        },
        { method: 'GET', maxRetries: 2, ...noDelay }
      )
    ).rejects.toThrow()
    expect(attempts).toBe(3)
  })

  it('never retries non-transient errors', async () => {
    let attempts = 0
    await expect(
      withRetry(
        () => {
          attempts += 1

          return Promise.reject(new Error('500: internal'))
        },
        { method: 'GET', ...noDelay }
      )
    ).rejects.toThrow('500')
    expect(attempts).toBe(1)
  })
})

// ---------------------------------------------------------------------------
// LIVE transport tests against real misbehaving HTTP servers.
// ---------------------------------------------------------------------------

/** Minimal single-attempt GET mirroring the pre-PR fetchJson (no retry). */
function bareJsonGet(url: string): Promise<any> {
  return new Promise((resolve, reject) => {
    const req = http.request(new URL(url), { agent: jsonAgentFor('http:'), method: 'GET' }, res => {
      const chunks: Buffer[] = []
      res.on('error', reject)
      res.on('data', c => chunks.push(c))
      res.on('end', () => resolve(JSON.parse(Buffer.concat(chunks).toString('utf8'))))
    })

    req.on('error', reject)
    req.end()
  })
}

/** The head behavior: same request under the verb-gated retry policy. */
function retriedJsonGet(url: string): Promise<any> {
  return withRetry(() => bareJsonGet(url), { method: 'GET', delayFn: () => Promise.resolve() })
}

function listen(server: http.Server): Promise<string> {
  return new Promise(resolve => {
    server.listen(0, '127.0.0.1', () => {
      resolve(`http://127.0.0.1:${(server.address() as AddressInfo).port}`)
    })
  })
}

describe('live: GET burst against a server that resets keep-alive sockets', () => {
  it('bare attempts fail with ECONNRESET/hang-up; retried GETs all succeed', async () => {
    // Deterministic misbehavior: every other request gets its socket
    // destroyed instead of a response — the observable client-side effect of
    // a backend killing idle keep-alive sockets mid-burst.
    let hits = 0

    const server = http.createServer((req, res) => {
      hits += 1

      if (hits % 2 === 1) {
        req.socket.destroy()

        return
      }

      res.setHeader('content-type', 'application/json')
      res.end(JSON.stringify({ n: hits }))
    })

    const base = await listen(server)

    try {
      // BASE (pre-PR, single attempt): the burst surfaces raw transport errors.
      let baseFailures = 0

      for (let i = 0; i < 6; i++) {
        try {
          await bareJsonGet(`${base}/api/sessions`)
        } catch (error: any) {
          baseFailures += 1
          expect(isTransientTransportError(error)).toBe(true)
        }
      }

      expect(baseFailures).toBeGreaterThan(0)

      // HEAD (retry policy): the same burst fully succeeds. Sequential so the
      // server's alternating destroy/respond pattern is deterministic per
      // request (first attempt reset, retry served).
      for (let i = 0; i < 6; i++) {
        const r = await retriedJsonGet(`${base}/api/sessions`)
        expect(r).toHaveProperty('n')
      }
    } finally {
      server.close()
    }
  }, 20_000)
})

describe('live: liveness probe past a stalled keep-alive socket (#131765)', () => {
  it('a freshSocket agent reaches the healthy server a stalled pooled socket cannot', async () => {
    // An SSH forward channel that stalls mid-session: the socket stays open
    // but never answers again. Fresh connections are served normally.
    const seen = new Set<unknown>()

    const server = http.createServer((req, res) => {
      if (seen.has(req.socket)) {
        return
      }

      seen.add(req.socket)
      res.setHeader('content-type', 'application/json')
      res.end(JSON.stringify({ sockets: seen.size }))
    })

    const base = await listen(server)

    const probe = (agent: http.Agent) =>
      new Promise((resolve, reject) => {
        const req = http.get(new URL(`${base}/api/health`), { agent }, res => {
          const chunks: Buffer[] = []
          res.on('data', c => chunks.push(c))
          res.on('end', () => resolve(JSON.parse(Buffer.concat(chunks).toString('utf8'))))
        })

        req.on('error', reject)
        req.setTimeout(1_000, () => req.destroy(new Error('probe timed out')))
      })

    try {
      // Warm the shared pool: this socket now sits idle in it, stalled.
      await expect(bareJsonGet(`${base}/api/sessions`)).resolves.toEqual({ sockets: 1 })
      await expect(probe(jsonAgentFor('http:', true))).resolves.toEqual({ sockets: 2 })
    } finally {
      server.closeAllConnections()
      server.close()
    }
  }, 10_000)
})

describe('live: POST reset after server-side processing', () => {
  it('does not double-submit: server hit count stays 1, error surfaces', async () => {
    // The server fully receives and "processes" the POST (counter increments),
    // then RSTs the socket before responding — the dangerous ambiguous case.
    let posts = 0

    const server = http.createServer((req, res) => {
      const chunks: Buffer[] = []
      req.on('data', c => chunks.push(c))
      req.on('end', () => {
        posts += 1 // processed: prompt submitted / session created
        req.socket.resetAndDestroy()
        void res
      })
    })

    const base = await listen(server)

    const postOnce = () =>
      withRetry(
        (state: any) =>
          new Promise((resolve, reject) => {
            const body = Buffer.from(JSON.stringify({ prompt: 'hello' }))

            const req = http.request(
              new URL(`${base}/api/prompt`),
              {
                agent: jsonAgentFor('http:'),
                method: 'POST',
                headers: { 'content-type': 'application/json', 'content-length': String(body.length) }
              },
              res => {
                res.resume()
                res.on('end', () => resolve(null))
              }
            )

            req.on('error', reject)
            state.bodySent = true
            req.write(body)
            req.end()
          }),
        { method: 'POST', delayFn: () => Promise.resolve() }
      )

    try {
      await expect(postOnce()).rejects.toSatisfy((error: any) => isTransientTransportError(error))
      expect(posts).toBe(1) // exactly one server-side submission — no retry
    } finally {
      server.close()
    }
  }, 20_000)
})

describe('httpStatusError', () => {
  it('carries the integer statusCode downstream classifiers read, plus the legacy "<status>: <body>" message', () => {
    const err = httpStatusError(401, '{"error":"session_expired"}', 'Unauthorized')

    expect(err).toBeInstanceOf(Error)
    expect(err.statusCode).toBe(401)
    expect(err.message).toBe('401: {"error":"session_expired"}')
  })

  it('falls back to the status message, then to an empty detail, when the body is empty', () => {
    expect(httpStatusError(503, '', 'Service Unavailable').message).toBe('503: Service Unavailable')
    expect(httpStatusError(403, '', undefined).message).toBe('403: ')
    expect(httpStatusError(403, '', undefined).statusCode).toBe(403)
  })

  it('normalizes a missing/invalid status to 500 exactly like the `res.statusCode || 500` guard', () => {
    expect(httpStatusError(undefined, 'boom').statusCode).toBe(500)
    expect(httpStatusError(undefined, 'boom').message).toBe('500: boom')
    expect(httpStatusError(0, 'boom').statusCode).toBe(500)
  })
})

describe('htmlResponseError', () => {
  it('names an auth redirect with its Location for 3xx and keeps the endpoint-missing capability wording for 2xx HTML', () => {
    const redirected = htmlResponseError(
      'https://gateway.example.com/api/profiles',
      302,
      'https://sso.example.com/login?next=%2Fapi%2Fprofiles'
    ).message

    expect(redirected).toContain('status 302')
    expect(redirected).toContain('to https://sso.example.com/login?next=%2Fapi%2Fprofiles')
    expect(redirected).toMatch(/authentication proxy/)
    expect(redirected).not.toContain('endpoint is likely missing')
    expect(htmlResponseError('https://gateway.example.com/api/profiles', 307).message).toMatch(
      /redirected \(status 307\)\. This is usually/
    )
    expect(htmlResponseError('https://gateway.example.com/api/missing', 200).message).toContain(
      'endpoint is likely missing'
    )
  })

  it('does not blame credentials when the redirect only fixes the scheme or a trailing slash', () => {
    for (const [url, location] of [
      ['http://gateway.example.com/api/profiles', 'https://gateway.example.com/api/profiles'],
      ['https://gateway.example.com/api/profiles', '/api/profiles/'],
      ['https://gateway.example.com/hermes/api/health', 'https://gateway.example.com/hermes/api/health/']
    ]) {
      const message = htmlResponseError(url, 301, location).message

      expect(message).toContain(`to ${location}`)
      expect(message).toMatch(/scheme or trailing slash/)
      expect(message).not.toMatch(/authentication proxy/)
    }

    expect(
      htmlResponseError('https://gateway.example.com/api/profiles', 302, 'https://gateway.example.com/login').message
    ).toMatch(/authentication proxy/)
  })
})

describe('withRequestDeadline', () => {
  it('destroys and rejects a request whose socket never arrives, exactly once', async () => {
    vi.useFakeTimers()

    try {
      const destroyed: Error[] = []
      const request = {
        destroy(error?: Error) {
          destroyed.push(error as Error)
        }
      }
      const resolve = vi.fn()
      const reject = vi.fn()
      const settle = withRequestDeadline<unknown>(request, 250, resolve, reject)

      expect(vi.getTimerCount()).toBe(1)

      await vi.advanceTimersByTimeAsync(249)

      expect(destroyed).toEqual([])
      expect(reject).not.toHaveBeenCalled()

      await vi.advanceTimersByTimeAsync(1)

      expect(destroyed).toHaveLength(1)
      expect(destroyed[0].message).toBe('Timed out connecting to Hermes backend after 250ms')
      expect(reject).toHaveBeenCalledTimes(1)
      expect(reject).toHaveBeenCalledWith(destroyed[0])
      // Fired timer is gone, and the loser (a destroyed request's 'error'
      // event, a late response) cannot settle the promise again.
      expect(vi.getTimerCount()).toBe(0)

      settle.reject(new Error('socket hang up'))
      settle.resolve('late response')

      expect(reject).toHaveBeenCalledTimes(1)
      expect(resolve).not.toHaveBeenCalled()
    } finally {
      vi.useRealTimers()
    }
  })

  it('clears the timer when the request settles first', async () => {
    vi.useFakeTimers()

    try {
      const destroy = vi.fn()
      const resolve = vi.fn()
      const settle = withRequestDeadline<unknown>({ destroy }, 100, resolve, vi.fn())

      settle.resolve('fast')
      await vi.advanceTimersByTimeAsync(500)

      expect(resolve).toHaveBeenCalledWith('fast')
      expect(destroy).not.toHaveBeenCalled()
      expect(vi.getTimerCount()).toBe(0)
    } finally {
      vi.useRealTimers()
    }
  })

  it('rejects a request queued behind a stalled socket pool', async () => {
    // The reported shape: the pool's only socket is held by a stalled read, so
    // a later request never gets one — `req.setTimeout` never arms — and
    // pre-fix it waited forever.
    const server = http.createServer(() => {
      // Never respond: the first request holds the pool's only socket.
    })
    const base = await listen(server)
    const agent = new http.Agent({ keepAlive: true, maxSockets: 1 })
    const hung = http.request(new URL(`${base}/api/sessions`), { agent, method: 'GET' })

    hung.on('error', () => undefined)
    hung.end()

    const queued = (): Promise<unknown> =>
      new Promise((resolve, reject) => {
        const req = http.request(new URL(`${base}/api/sessions`), { agent, method: 'GET' })
        const { reject: fail, resolve: settle } = withRequestDeadline<unknown>(req, 100, resolve, reject)

        req.on('error', fail)
        req.on('response', res => {
          res.resume()
          res.on('end', () => settle('ok'))
        })
        req.end()
      })

    try {
      await expect(queued()).rejects.toThrow('Timed out connecting to Hermes backend after 100ms')
      // The deadline dropped the queued request, not the stalled one.
      expect(hung.destroyed).toBe(false)
    } finally {
      hung.destroy()
      agent.destroy()
      server.close()
    }
  }, 10_000)
})

describe('wantsCompressedJson', () => {
  it('skips a local loopback backend but compresses remote backends including SSH port forwards', () => {
    expect(wantsCompressedJson('http://127.0.0.1:9119/api/sessions')).toBe(false)
    expect(wantsCompressedJson('http://localhost:9119/api/sessions')).toBe(false)
    expect(wantsCompressedJson('http://[::1]:9119/api/sessions')).toBe(false)
    expect(wantsCompressedJson('http://127.0.0.1:9119/api/sessions', true)).toBe(true)
    expect(wantsCompressedJson('http://192.168.1.20:9119/api/sessions')).toBe(true)
  })
})

describe('decodeResponseBody', () => {
  const sample = JSON.stringify({ sessions: Array.from({ length: 40 }, (_, i) => ({ id: `s-${i}`, title: 'hello world' })) })
  const sampleBuf = Buffer.from(sample, 'utf8')

  it('decompresses gzip, br, deflate and passes identity through', () => {
    expect(decodeResponseBody(zlib.gzipSync(sampleBuf), 'gzip').toString('utf8')).toBe(sample)
    expect(decodeResponseBody(zlib.gzipSync(sampleBuf), 'x-gzip').toString('utf8')).toBe(sample)
    expect(decodeResponseBody(zlib.brotliCompressSync(sampleBuf), 'br').toString('utf8')).toBe(sample)
    expect(decodeResponseBody(zlib.deflateSync(sampleBuf), 'deflate').toString('utf8')).toBe(sample)
    expect(decodeResponseBody(sampleBuf, 'identity').toString('utf8')).toBe(sample)
    expect(decodeResponseBody(sampleBuf, undefined).toString('utf8')).toBe(sample)
    expect(decodeResponseBody(Buffer.alloc(0), 'gzip').length).toBe(0)
  })

  it('enforces maxOutputLength with a clear size error to reject decompression bombs', () => {
    const bomb = zlib.gzipSync(Buffer.alloc(64 * 1024, 'a'))

    expect(() => decodeResponseBody(bomb, 'gzip', 4096)).toThrow(/exceeded maximum JSON size/)
  })
})

describe('ConditionalJsonCache and conditional headers', () => {
  it('isolates cache entries across auth/profile scopes and never leaks mutations', () => {
    const cache = new ConditionalJsonCache({ maxEntries: 4, maxEntryBytes: 1024, maxTotalBytes: 4096 })
    const url = 'https://gw.example.com/api/profiles/sessions?profile=all'
    const scopeA = conditionalCacheScope('json', 'token-a', 'profile-a')
    const scopeB = conditionalCacheScope('json', 'token-b', 'profile-a')

    expect(scopeA).not.toBe(scopeB)
    cache.set(scopeA, url, '"etag-a"', JSON.stringify({ items: [1, 2] }))

    expect(cache.get(scopeB, url)).toBeUndefined()

    const first = cache.touch(scopeA, url) as { items: number[] }
    first.items.push(999)

    const second = cache.touch(scopeA, url) as { items: number[] }
    expect(second.items).toEqual([1, 2])
  })

  it('evicts least-recently-used entries by count and byte budget, and honors in-flight 304 fallback', () => {
    const cache = new ConditionalJsonCache({ maxEntries: 2, maxEntryBytes: 1024, maxTotalBytes: 2048 })
    const headersA: Record<string, string> = { Authorization: 'Bearer tok' }

    cache.set(conditionalCacheScope('json', 'Bearer tok', '', '', ''), 'http://h/a', '"ea"', '{"id":"a"}')
    const ctxA = prepareConditionalHeaders('GET', 'http://h/a', headersA, ['json'], { cache })
    expect(headersA['Accept-Encoding']).toBe(ACCEPT_ENCODING_JSON)
    expect(headersA['If-None-Match']).toBe('"ea"')

    // Evict /a while its conditional GET is in flight.
    cache.set(ctxA.scope, 'http://h/b', '"eb"', '{"id":"b"}')
    cache.set(ctxA.scope, 'http://h/c', '"ec"', '{"id":"c"}')
    expect(cache.get(ctxA.scope, 'http://h/a')).toBeUndefined()

    // 304 still resolves from the in-flight fallback snapshot and restores the cache entry.
    const res = resolveNotModified(ctxA, 'http://h/a', '"ea-new"', cache)
    expect(res).toEqual({ status: 'hit', value: { id: 'a' } })
    expect(cache.get(ctxA.scope, 'http://h/a')?.etag).toBe('"ea-new"')
  })

  it('signals conflict and refetches unconditionally when concurrent 304 collides with a changed cache (revert or delayed response)', async () => {
    const cache = new ConditionalJsonCache()
    let serverEtag = '"e1"'
    let serverBody = '{"pinned":false}'
    let reqCount = 0

    const server = http.createServer((req, res) => {
      reqCount += 1

      if (req.headers['if-none-match'] === serverEtag) {
        res.writeHead(304, { 'Cache-Control': 'no-cache', ETag: serverEtag })
        res.end()

        return
      }

      res.writeHead(200, { 'Cache-Control': 'no-cache', 'Content-Type': 'application/json', ETag: serverEtag })
      res.end(serverBody)
    })

    const base = await listen(server)
    const url = `${base}/api/sessions`
    const seedScope = conditionalCacheScope('json', 'Bearer tok', '', '', '')
    cache.set(seedScope, url, '"e1"', '{"pinned":false}')

    const doGet = (bypassConditional: boolean, preInjectConflict?: () => void): Promise<JsonCacheValue> =>
      new Promise((resolve, reject) => {
        const headers: Record<string, string> = { Authorization: 'Bearer tok' }
        const conditional = prepareConditionalHeaders('GET', url, headers, ['json'], {
          bypass: bypassConditional,
          cache
        })
        preInjectConflict?.()
        const req = http.request(new URL(url), { headers, method: 'GET' }, res => {
          wireJsonHttpResponse(res, { cache, conditional, fail: reject, settle: resolve, url })
        })
        req.on('error', reject)
        req.end()
      })

    try {
      // Case 1 (revert e1 -> e2 -> e1): request sends If-None-Match: "e1", overlapping request caches "e2",
      // server reverts to "e1" and answers 304. Conflict retry refetches without If-None-Match and restores "e1".
      const reverted = await withConditionalConflictRetry(bypass =>
        doGet(bypass, () => {
          if (!bypass) {
            cache.set(seedScope, url, '"e2"', '{"pinned":true}')
          }
        })
      )
      expect(reverted).toEqual({ pinned: false })
      expect(cache.get(seedScope, url)).toEqual({ body: '{"pinned":false}', etag: '"e1"' })
      expect(reqCount).toBe(2)

      // Case 2 (delayed v1 while server stayed on e2): request sends "e1", server has moved to "e2",
      // conflict retry refetches unconditionally and resolves {"pinned":true}.
      const ctx = prepareConditionalHeaders('GET', url, { Authorization: 'Bearer tok' }, ['json'], { cache })
      cache.set(seedScope, url, '"e2"', '{"pinned":true}')
      expect(resolveNotModified(ctx, url, '"e1"', cache)).toEqual({ status: 'conflict' })
      expect(cache.get(seedScope, url)).toEqual({ body: '{"pinned":true}', etag: '"e2"' })
    } finally {
      server.close()
    }
  })

  it('preserves HTTP status error when a >=400 response has malformed gzip bytes', async () => {
    const server = http.createServer((_req, res) => {
      res.writeHead(502, { 'Content-Encoding': 'gzip', 'Content-Type': 'text/plain' })
      res.end(Buffer.from('not-valid-gzip-gateway-error'))
    })
    const base = await listen(server)
    const url = `${base}/api/fail`

    try {
      const error = await new Promise<Error>((resolve, reject) => {
        const req = http.request(new URL(url), { method: 'GET' }, res => {
          wireJsonHttpResponse(res, {
            conditional: { enabled: false, scope: '' },
            fail: resolve,
            settle: () => reject(new Error('expected HTTP 502 error')),
            url
          })
        })
        req.on('error', reject)
        req.end()
      })
      expect(readStatusCode(error)).toBe(502)
    } finally {
      server.close()
    }
  })
  it('skips conditional caching for non-GET methods and caller-supplied If-None-Match', () => {
    const cache = new ConditionalJsonCache()
    const postHeaders: Record<string, string> = {}
    const postCtx = prepareConditionalHeaders('POST', 'http://h/x', postHeaders, ['json'], { cache })
    expect(postCtx.enabled).toBe(false)
    expect(postHeaders['Accept-Encoding']).toBe(ACCEPT_ENCODING_JSON)

    const customHeaders: Record<string, string> = { 'If-None-Match': '"manual"' }
    const customCtx = prepareConditionalHeaders('GET', 'http://h/x', customHeaders, ['json'], {
      addAcceptEncoding: false,
      cache
    })
    expect(customCtx.enabled).toBe(false)
    expect(customHeaders['Accept-Encoding']).toBeUndefined()
  })

  it('round-trips gzipped 200 and conditional 304 against a real HTTP server', async () => {
    const payload = JSON.stringify({ sessions: Array.from({ length: 50 }, (_, i) => ({ id: `s-${i}`, body: 'x'.repeat(40) })) })
    const etag = '"srv-etag-1"'
    let sentBytes = 0

    const server = http.createServer((req, res) => {
      if (req.headers['if-none-match'] === etag) {
        res.writeHead(304, { 'Cache-Control': 'no-cache', ETag: etag })
        res.end()

        return
      }

      const acceptsGzip = String(req.headers['accept-encoding'] || '').includes('gzip')
      const body = acceptsGzip ? zlib.gzipSync(Buffer.from(payload, 'utf8')) : Buffer.from(payload, 'utf8')
      sentBytes += body.length
      res.writeHead(200, {
        'Cache-Control': 'no-cache',
        ...(acceptsGzip ? { 'Content-Encoding': 'gzip' } : {}),
        'Content-Type': 'application/json',
        ETag: etag
      })
      res.end(body)
    })

    const base = await listen(server)
    const cache = new ConditionalJsonCache()
    const url = `${base}/api/profiles/sessions?profile=all`

    const doGet = (): Promise<{ status: number; value: JsonCacheValue }> =>
      new Promise((resolve, reject) => {
        const headers: Record<string, string> = { 'X-Hermes-Session-Token': 'secret' }
        const conditional = prepareConditionalHeaders('GET', url, headers, ['json'], { cache })
        const req = http.request(new URL(url), { headers, method: 'GET' }, res => {
          wireJsonHttpResponse(res, {
            cache,
            conditional,
            fail: reject,
            settle: value => resolve({ status: res.statusCode ?? 0, value }),
            url
          })
        })
        req.on('error', reject)
        req.end()
      })

    try {
      const first = await doGet()
      expect(first.status).toBe(200)
      expect(sentBytes).toBeLessThan(payload.length / 4)

      const second = await doGet()
      expect(second.status).toBe(304)
      expect(second.value).toEqual(first.value)
    } finally {
      server.close()
    }
  })

  it('offloads compressed responses >= 32 KiB off gunzipSync in wireJsonHttpResponse', async () => {
    // High-entropy base64 string ensures the compressed body itself exceeds 32 KiB.
    const { randomBytes } = await import('node:crypto')
    const blob = randomBytes(48 * 1024).toString('base64')
    const payload = JSON.stringify({ data: blob })
    const compressed = zlib.gzipSync(Buffer.from(payload, 'utf8'))
    expect(compressed.length).toBeGreaterThanOrEqual(32 * 1024)

    const { EventEmitter } = await import('node:events')
    const syncSpy = vi.spyOn(zlib, 'gunzipSync')
    try {
      const res = new EventEmitter() as http.IncomingMessage
      res.statusCode = 200
      res.headers = { 'content-encoding': 'gzip', 'content-type': 'application/json' }
      const decoded = await new Promise<JsonCacheValue>((resolve, reject) => {
        wireJsonHttpResponse(res, {
          conditional: { enabled: false, scope: '' },
          fail: reject,
          settle: resolve,
          url: 'http://127.0.0.1/large'
        })
        res.emit('data', compressed)
        res.emit('end')
      })
      expect(syncSpy).not.toHaveBeenCalled()
      expect(decoded).toEqual({ data: blob })

      // Malformed large >= 400 body still surfaces the HTTP status rather than a zlib error.
      const errRes = new EventEmitter() as http.IncomingMessage
      errRes.statusCode = 502
      errRes.statusMessage = 'Bad Gateway'
      errRes.headers = { 'content-encoding': 'gzip' }
      const badBody = Buffer.alloc(40 * 1024, 0x41)
      await expect(
        new Promise<JsonCacheValue>((resolve, reject) => {
          wireJsonHttpResponse(errRes, {
            conditional: { enabled: false, scope: '' },
            fail: reject,
            settle: resolve,
            url: 'http://127.0.0.1/err'
          })
          errRes.emit('data', badBody)
          errRes.emit('end')
        })
      ).rejects.toMatchObject({ statusCode: 502 })

      // decodeResponseBodyAsync enforces maxOutputLength with the same error message as sync.
      const repeated = zlib.gzipSync(Buffer.alloc(64 * 1024, 0x78))
      await expect(decodeResponseBodyAsync(repeated, 'gzip', 1024)).rejects.toThrow(
        'Response body exceeded maximum JSON size (1024 bytes)'
      )
    } finally {
      syncSpy.mockRestore()
    }
  })

  it('preserves FIFO settlement and cache order when a small or 304 response trails a large async decode', async () => {
    const { randomBytes } = await import('node:crypto')
    const { EventEmitter } = await import('node:events')
    const cache = new ConditionalJsonCache()
    const url = 'http://127.0.0.1/ordered'
    const sharedSocket = {} as http.IncomingMessage['socket']

    const bigBlob = randomBytes(48 * 1024).toString('base64')
    const bigCompressed = zlib.gzipSync(Buffer.from(JSON.stringify({ v: 1, bigBlob }), 'utf8'))
    const smallBody = Buffer.from(JSON.stringify({ v: 2 }), 'utf8')
    const otherUrlBody = Buffer.from(JSON.stringify({ other: true }), 'utf8')

    // Hold the first async gunzip callback so the small follow-up and 304 end strictly while it is in flight.
    const releaseGunzip = Promise.withResolvers<void>()
    const origGunzip = zlib.gunzip.bind(zlib)
    const gunzipSpy = vi.spyOn(zlib, 'gunzip').mockImplementation(((buf: any, opts: any, cb: any) => {
      void releaseGunzip.promise.then(() => origGunzip(buf, opts, cb))
    }) as typeof zlib.gunzip)

    const order: string[] = []
    const send = (
      targetUrl: string,
      statusCode: number,
      headers: http.IncomingHttpHeaders,
      body: Buffer | null,
      socket: http.IncomingMessage['socket'] | null,
      tag: string,
      conditional = { enabled: false, scope: '' }
    ) =>
      new Promise<JsonCacheValue>((resolve, reject) => {
        const res = new EventEmitter() as http.IncomingMessage
        res.statusCode = statusCode
        res.headers = headers
        Object.defineProperty(res, 'socket', { value: socket })
        wireJsonHttpResponse(res, {
          cache,
          conditional,
          fail: err => {
            order.push(`${tag}:err`)
            reject(err)
          },
          settle: val => {
            order.push(tag)
            resolve(val)
          },
          url: targetUrl
        })
        if (body) {
          res.emit('data', body)
        }
        res.emit('end')
      })

    try {
      const p1 = send(url, 200, { 'content-encoding': 'gzip', 'content-type': 'application/json', etag: '"e1"' }, bigCompressed, sharedSocket, 'big-1', { enabled: true, scope: 's' })
      // Same URL, different socket: must wait behind big-1 even though it is a 304.
      const p2 = send(url, 304, { etag: '"e1"' }, null, null, '304-2', { enabled: true, scope: 's' })
      // Same URL, small sync 200: must wait behind 304-2 so cache ends on "e2", not "e1".
      const p3 = send(url, 200, { 'content-type': 'application/json', etag: '"e2"' }, smallBody, null, 'small-3', { enabled: true, scope: 's' })
      // Different URL on the SAME socket: must wait behind big-1.
      const p4 = send('http://127.0.0.1/same-socket', 200, { 'content-type': 'application/json' }, otherUrlBody, sharedSocket, 'sock-4')
      // Different URL on a different socket: must NOT wait behind big-1.
      const p5 = send('http://127.0.0.1/unrelated', 200, { 'content-type': 'application/json' }, otherUrlBody, null, 'unrelated-5')

      await p5
      expect(order).toEqual(['unrelated-5'])

      releaseGunzip.resolve()
      const [v1, v2, v3, v4] = await Promise.all([p1, p2, p3, p4])
      expect(v1).toEqual({ v: 1, bigBlob })
      expect(v2).toEqual({ v: 1, bigBlob })
      expect(v3).toEqual({ v: 2 })
      expect(v4).toEqual({ other: true })
      expect(order.indexOf('big-1')).toBeLessThan(order.indexOf('304-2'))
      expect(order.indexOf('304-2')).toBeLessThan(order.indexOf('small-3'))
      expect(order.indexOf('big-1')).toBeLessThan(order.indexOf('sock-4'))
      expect(cache.get('s', url)?.etag).toBe('"e2"')
    } finally {
      gunzipSpy.mockRestore()
    }
  })

  it('captures res.socket before end so keep-alive responses that detach res.socket on end stay FIFO', async () => {
    const { EventEmitter } = await import('node:events')
    const cache = new ConditionalJsonCache()
    const bigBlob = Array.from({ length: 16_000 }, (_, i) => ((i * 2654435761) >>> 0).toString(36)).join('')
    const bigCompressed = zlib.gzipSync(Buffer.from(JSON.stringify({ bigBlob })))
    expect(bigCompressed.length).toBeGreaterThanOrEqual(32 * 1024)
    const smallBody = Buffer.from(JSON.stringify({ ok: true }))
    const sharedSocket = {} as http.IncomingMessage['socket']

    const realGunzip = zlib.gunzip.bind(zlib)
    let releaseGunzip!: () => void
    const gunzipGate = new Promise<void>(resolve => {
      releaseGunzip = resolve
    })
    const gunzipSpy = vi.spyOn(zlib, 'gunzip').mockImplementation(((buf: zlib.InputType, ...rest: unknown[]) => {
      const cb = rest[rest.length - 1] as zlib.CompressCallback
      const opts = rest.length > 1 ? (rest[0] as zlib.ZlibOptions) : undefined
      void gunzipGate.then(() => {
        if (opts) {
          realGunzip(buf, opts, cb)
        } else {
          realGunzip(buf, cb)
        }
      })
    }) as typeof zlib.gunzip)

    const order: string[] = []
    const sendKeepAlive = (targetUrl: string, headers: http.IncomingHttpHeaders, body: Buffer, tag: string) =>
      new Promise<JsonCacheValue>((resolve, reject) => {
        const res = new EventEmitter() as http.IncomingMessage
        res.statusCode = 200
        res.headers = headers
        Object.defineProperty(res, 'socket', { configurable: true, writable: true, value: sharedSocket })
        wireJsonHttpResponse(res, {
          cache,
          conditional: { enabled: false, scope: '' },
          fail: reject,
          settle: val => {
            order.push(tag)
            resolve(val)
          },
          url: targetUrl
        })
        res.emit('data', body)
        // Node detaches res.socket back to the keep-alive agent pool before 'end' fires.
        ;(res as { socket: http.IncomingMessage['socket'] | null }).socket = null
        res.emit('end')
      })

    try {
      const pLarge = sendKeepAlive('http://127.0.0.1/large', { 'content-encoding': 'gzip', 'content-type': 'application/json' }, bigCompressed, 'large')
      const pSmall = sendKeepAlive('http://127.0.0.1/small', { 'content-type': 'application/json' }, smallBody, 'small')
      await Promise.resolve()
      await Promise.resolve()
      releaseGunzip()
      await Promise.all([pLarge, pSmall])
      expect(order).toEqual(['large', 'small'])
    } finally {
      gunzipSpy.mockRestore()
    }
  })

  it('preserves redirect diagnostics when a 3xx carries a mislabeled Content-Encoding: gzip body (#2)', async () => {
    const server = http.createServer((_req, res) => {
      res.writeHead(302, { 'Content-Encoding': 'gzip', 'Content-Type': 'text/plain', Location: '/login' })
      res.end('login')
    })
    await new Promise<void>(resolve => server.listen(0, '127.0.0.1', resolve))
    const { port } = server.address() as AddressInfo
    const url = `http://127.0.0.1:${port}/api/sessions`
    try {
      const error = await new Promise<Error>((resolve, reject) => {
        const req = http.request(url, { method: 'GET' }, res => {
          wireJsonHttpResponse(res, {
            conditional: { enabled: false, scope: '' },
            fail: resolve,
            settle: () => reject(new Error('expected redirect error')),
            url
          })
        })
        req.on('error', reject)
        req.end()
      })
      expect(error.message).toContain('302')
      expect(error.message).toContain('/login')
    } finally {
      await new Promise<void>(resolve => server.close(() => resolve()))
    }
  })

  it('finishes a large delayed compressed POST and queued GET in FIFO order past deadline without retrying POST (#1)', async () => {
    const bigBlob = Array.from({ length: 16_000 }, (_, i) => ((i * 2654435761) >>> 0).toString(36)).join('')
    const bigCompressed = zlib.gzipSync(Buffer.from(JSON.stringify({ ok: 'post', bigBlob })))
    expect(bigCompressed.length).toBeGreaterThanOrEqual(32 * 1024)
    let postHits = 0
    const server = http.createServer((req, res) => {
      req.resume()
      if (req.method === 'POST') {
        postHits += 1
        res.writeHead(200, { 'Content-Encoding': 'gzip', 'Content-Length': String(bigCompressed.length), 'Content-Type': 'application/json' })
        res.end(bigCompressed)
      } else {
        const small = Buffer.from(JSON.stringify({ ok: 'get' }))
        res.writeHead(200, { 'Content-Length': String(small.length), 'Content-Type': 'application/json' })
        res.end(small)
      }
    })
    await new Promise<void>(resolve => server.listen(0, '127.0.0.1', resolve))
    const { port } = server.address() as AddressInfo
    const agent = new http.Agent({ keepAlive: true, maxSockets: 1 })
    const cache = new ConditionalJsonCache()
    const realGunzip = zlib.gunzip.bind(zlib)
    const gunzipSpy = vi.spyOn(zlib, 'gunzip').mockImplementation(((buf: zlib.InputType, ...rest: unknown[]) => {
      const cb = rest[rest.length - 1] as zlib.CompressCallback
      const opts = rest.length > 1 ? (rest[0] as zlib.ZlibOptions) : undefined
      setTimeout(() => (opts ? realGunzip(buf, opts, cb) : realGunzip(buf, cb)), 100)
    }) as typeof zlib.gunzip)
    const order: string[] = []
    const send = (method: 'GET' | 'POST', pathName: string) =>
      withRetry(
        state =>
          new Promise<JsonCacheValue>((resolve, reject) => {
            const url = `http://127.0.0.1:${port}${pathName}`
            const req = http.request(url, { agent, method })
            wireJsonHttpRequest<JsonCacheValue>(req, { cache, conditional: { enabled: false, scope: '' }, reject, resolve, timeoutMs: 40, url })
            state.bodySent = true
            req.end(method === 'POST' ? '{"x":1}' : undefined)
          }),
        { method }
      ).then(val => {
        order.push(method.toLowerCase())
        return val
      })
    try {
      const [postRes, getRes] = await Promise.all([send('POST', '/large'), send('GET', '/small')])
      expect((postRes as { ok: string }).ok).toBe('post')
      expect((getRes as { ok: string }).ok).toBe('get')
      expect(order).toEqual(['post', 'get'])
      expect(postHits).toBe(1)
    } finally {
      gunzipSpy.mockRestore()
      agent.destroy()
      await new Promise<void>(resolve => server.close(() => resolve()))
    }
  })

  it('ignores late req/res errors after end (preserving 413), still rejects pre-end timeouts/errors, and rejects zlib errors (#1)', async () => {
    const bigBlob = Array.from({ length: 16_000 }, (_, i) => ((i * 2654435761) >>> 0).toString(36)).join('')
    const big413 = zlib.gzipSync(Buffer.from(JSON.stringify({ detail: 'too large', bigBlob })))
    const corrupt = Buffer.alloc(36 * 1024, 0x41)
    let release!: () => void
    const gate = new Promise<void>(r => { release = r })
    const realGunzip = zlib.gunzip.bind(zlib)
    const gunzipSpy = vi.spyOn(zlib, 'gunzip').mockImplementation(((buf: zlib.InputType, ...rest: unknown[]) => {
      const cb = rest[rest.length - 1] as zlib.CompressCallback
      const opts = rest.length > 1 ? (rest[0] as zlib.ZlibOptions) : undefined
      void gate.then(() => (opts ? realGunzip(buf, opts, cb) : realGunzip(buf, cb)))
    }) as typeof zlib.gunzip)
    const server = http.createServer((req, res) => {
      req.resume()
      if (req.url === '/413') {
        res.writeHead(413, { 'Content-Encoding': 'gzip', 'Content-Length': String(big413.length) })
        res.end(big413)
      } else if (req.url === '/corrupt') {
        res.writeHead(200, { 'Content-Encoding': 'gzip', 'Content-Length': String(corrupt.length) })
        res.end(corrupt)
      } else if (req.url === '/small') {
        res.writeHead(200, { 'Content-Type': 'application/json' })
        res.end('{"ok":true}')
      } else if (req.url === '/hang') {
        res.writeHead(200)
        res.write('partial')
      } else if (req.url === '/reset') {
        res.socket?.destroy()
      }
    })
    await new Promise<void>(r => server.listen(0, '127.0.0.1', r))
    const { port } = server.address() as AddressInfo
    const agent = new http.Agent({ keepAlive: true, maxSockets: 1 })
    const cache = new ConditionalJsonCache()
    try {
      // 1) 413 followed by late req & res ECONNRESET after 'end' keeps 413 (no uncaught error).
      let capturedReq!: http.ClientRequest
      let capturedRes!: http.IncomingMessage
      let ended413!: () => void
      const onEnd413 = new Promise<void>(r => { ended413 = r })
      const p413 = new Promise<JsonCacheValue>((resolve, reject) => {
        const url = `http://127.0.0.1:${port}/413`
        capturedReq = http.request(url, { agent, method: 'POST' })
        wireJsonHttpRequest<JsonCacheValue>(capturedReq, { cache, conditional: { enabled: false, scope: '' }, reject, resolve, timeoutMs: 30, url })
        capturedReq.on('response', res => {
          capturedRes = res
          res.on('end', () => ended413())
        })
        capturedReq.end('x')
      })
      await onEnd413
      capturedReq.emit('error', Object.assign(new Error('socket hang up'), { code: 'ECONNRESET' }))
      capturedRes.emit('error', Object.assign(new Error('aborted'), { code: 'ECONNRESET' }))
      await new Promise(r => setTimeout(r, 45))
      release()
      const err413 = await p413.catch(e => e as Error & { status?: number })
      expect(readStatusCode(err413)).toBe(413)

      // 2) Corrupt compressed 200 past deadline still rejects with zlib error and unblocks queued GET.
      const pCorrupt = new Promise<JsonCacheValue>((resolve, reject) => {
        const url = `http://127.0.0.1:${port}/corrupt`
        const req = http.request(url, { agent, method: 'GET' })
        wireJsonHttpRequest<JsonCacheValue>(req, { cache, conditional: { enabled: false, scope: '' }, reject, resolve, timeoutMs: 30, url })
        req.end()
      })
      const pSmall = new Promise<JsonCacheValue>((resolve, reject) => {
        const url = `http://127.0.0.1:${port}/small`
        const req = http.request(url, { agent, method: 'GET' })
        wireJsonHttpRequest<JsonCacheValue>(req, { cache, conditional: { enabled: false, scope: '' }, reject, resolve, timeoutMs: 500, url })
        req.end()
      })
      await expect(pCorrupt).rejects.toMatchObject({ code: 'Z_DATA_ERROR' })
      await expect(pSmall).resolves.toEqual({ ok: true })

      // 3) Pre-end timeout and pre-end socket reset still reject.
      const pTimeout = new Promise<JsonCacheValue>((resolve, reject) => {
        const url = `http://127.0.0.1:${port}/hang`
        const req = http.request(url, { method: 'GET' })
        wireJsonHttpRequest<JsonCacheValue>(req, { cache, conditional: { enabled: false, scope: '' }, reject, resolve, timeoutMs: 30, url })
        req.end()
      })
      await expect(pTimeout).rejects.toThrow(/Timed out/)

      const pReset = new Promise<JsonCacheValue>((resolve, reject) => {
        const url = `http://127.0.0.1:${port}/reset`
        const req = http.request(url, { method: 'GET' })
        wireJsonHttpRequest<JsonCacheValue>(req, { cache, conditional: { enabled: false, scope: '' }, reject, resolve, timeoutMs: 500, url })
        req.end()
      })
      await expect(pReset).rejects.toMatchObject({ code: 'ECONNRESET' })
    } finally {
      release()
      gunzipSpy.mockRestore()
      agent.destroy()
      server.closeAllConnections()
      await new Promise<void>(r => server.close(() => r()))
    }
  })
})
