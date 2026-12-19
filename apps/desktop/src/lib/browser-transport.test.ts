// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest'

import { clearWebappSession, seedWebappSession } from '@/test/webapp-session'

import { ImportReplyLost, TransferTargetChanged } from './agent-transfer'
import { installBrowserDesktopBridge } from './browser-desktop-bridge'
import {
  browserApi,
  BrowserApiError,
  type BrowserBootstrap,
  browserFetch,
  browserFetchBlob,
  BrowserNetworkError,
  BrowserReauthRequiredError,
  BrowserTimeoutError,
  GATEWAY_TICKET_MINT_TIMEOUT_MS
} from './browser-transport'

type MutableWindow = Window & {
  __HERMES_AUTH_REQUIRED__?: boolean
  __HERMES_BASE_PATH__?: string
  __HERMES_UI_SURFACE__?: string
  hermesDesktop?: Window['hermesDesktop']
}

const mutableWindow = () => window as unknown as MutableWindow

const gatedBootstrap: BrowserBootstrap = {
  authRequired: true,
  basePath: '',
  privateSession: false,
  token: ''
}

function hangingFetch() {
  const signals: (AbortSignal | null | undefined)[] = []

  const fetchMock = vi.fn((_input: RequestInfo | URL, init?: RequestInit) => {
    signals.push(init?.signal)

    return new Promise<Response>((_resolve, reject) => {
      init?.signal?.addEventListener('abort', () => reject(new DOMException('aborted', 'AbortError')), { once: true })
    })
  })

  vi.stubGlobal('fetch', fetchMock)

  return { fetchMock, signals }
}

afterEach(() => {
  vi.useRealTimers()
  const win = mutableWindow()
  delete win.__HERMES_AUTH_REQUIRED__
  delete win.__HERMES_BASE_PATH__
  delete win.__HERMES_UI_SURFACE__
  clearWebappSession()
  Reflect.deleteProperty(win, 'hermesDesktop')
  document.documentElement.removeAttribute('data-hermes-desktop-host')
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

describe('browser transport typed errors', () => {
  it('pins a transfer only on its relay and recognizes the relay refusal', async () => {
    const request = {
      connectionId: 'one',
      expectedTransferUrl: 'https://one.example/',
      method: 'POST' as const,
      path: '/api/ops/import'
    }
    const send = vi.fn().mockResolvedValue(
      new Response('{}', {
        headers: { 'X-Hermes-Relay-Refusal': 'transfer_target_changed' },
        status: 409
      })
    )
    vi.stubGlobal('fetch', send)
    const relay = { ...gatedBootstrap, basePath: '/prefix/api/relay/one' }
    await expect(browserApi(relay, request)).rejects.toBeInstanceOf(TransferTargetChanged)
    expect(new Headers(send.mock.calls[0][1].headers).get('X-Hermes-Transfer-Url')).toBe(request.expectedTransferUrl)
    await expect(browserApi(gatedBootstrap, request)).rejects.toBeInstanceOf(TransferTargetChanged)
    expect(send).toHaveBeenCalledTimes(1)
  })

  it('tells a pinned import whose successful reply body was lost from one that never started', async () => {
    const lostBody = () =>
      new Response(new ReadableStream({ start: controller => controller.error(new TypeError('network')) }), {
        headers: { 'content-type': 'application/json' },
        status: 200
      })
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => lostBody())
    )
    const relay = { ...gatedBootstrap, basePath: '/prefix/api/relay/one' }
    const restore = { connectionId: 'one', method: 'POST' as const, path: '/api/ops/transfer/restore' }
    await expect(browserApi(relay, { ...restore, expectedTransferUrl: 'https://one.example/' })).rejects.toBeInstanceOf(
      ImportReplyLost
    )
    const unpinned = await browserApi(relay, restore).catch(error => error)
    expect(unpinned).not.toBeInstanceOf(ImportReplyLost)
  })

  it('throws BrowserApiError carrying numeric status while preserving "${status}: ..." text', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(new Response('Bad Gateway', { status: 502, statusText: 'Bad Gateway' }))
    )

    const error = await browserApi(gatedBootstrap, {
      method: 'POST',
      path: '/api/webapp/socket-ticket?socket=gateway'
    }).catch(err => err)

    expect(error).toBeInstanceOf(BrowserApiError)
    expect((error as BrowserApiError).status).toBe(502)
    expect((error as BrowserApiError).message).toBe('502: Bad Gateway')
  })

  it('wraps fetch network rejections in BrowserNetworkError while leaving URL validation errors untyped', async () => {
    vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new TypeError('Failed to fetch')))

    const networkErr = await browserApi(gatedBootstrap, { path: '/api/status' }).catch(err => err)
    expect(networkErr).toBeInstanceOf(BrowserNetworkError)
    expect((networkErr as BrowserNetworkError).cause).toBeInstanceOf(TypeError)

    const validationErr = await browserApi(gatedBootstrap, { path: '//attacker.example/collect' }).catch(err => err)
    expect(validationErr).toBeInstanceOf(Error)
    expect(validationErr).not.toBeInstanceOf(BrowserNetworkError)
  })

  it('distinguishes BrowserTimeoutError from caller AbortSignal cancellation', async () => {
    vi.useFakeTimers()
    hangingFetch()

    const timedOut = browserApi(gatedBootstrap, { path: '/api/status', timeoutMs: 2_000 }).catch(err => err)
    await vi.advanceTimersByTimeAsync(2_000)
    const timeoutErr = await timedOut
    expect(timeoutErr).toBeInstanceOf(BrowserTimeoutError)
    expect((timeoutErr as BrowserTimeoutError).timeoutMs).toBe(2_000)

    const caller = new AbortController()

    const cancelled = browserApi(
      gatedBootstrap,
      { path: '/api/status', timeoutMs: 2_000 },
      { signal: caller.signal }
    ).catch(err => err)

    caller.abort()
    const cancelErr = await cancelled
    expect(cancelErr).not.toBeInstanceOf(BrowserTimeoutError)
    expect(cancelErr).not.toBeInstanceOf(BrowserNetworkError)
    expect((cancelErr as { name?: string }).name).toBe('AbortError')
  })

  it('suppresses login redirect when caller aborts before response handling finishes', async () => {
    const caller = new AbortController()
    const reauthListener = vi.fn((event: Event) => event.preventDefault())
    window.addEventListener('hermes:browser-reauth-required', reauthListener)

    vi.stubGlobal(
      'fetch',
      vi.fn().mockImplementation(async () => {
        caller.abort()

        return new Response(JSON.stringify({ error: 'session_expired', login_url: '/login' }), { status: 401 })
      })
    )

    try {
      const err = await browserFetch(gatedBootstrap, { path: '/api/status', signal: caller.signal }).catch(e => e)
      expect(err).not.toBeInstanceOf(BrowserTimeoutError)
      expect(err).not.toBeInstanceOf(BrowserNetworkError)
      expect(reauthListener).not.toHaveBeenCalled()
    } finally {
      window.removeEventListener('hermes:browser-reauth-required', reauthListener)
    }
  })
})

describe('browser ticket-mint deadlines', () => {
  it('aborts the gateway ticket mint at 20s with BrowserTimeoutError rather than 30s', async () => {
    vi.useFakeTimers()
    seedWebappSession('served-token')
    const { signals } = hangingFetch()
    expect(installBrowserDesktopBridge()).toBe(true)

    const minted = mutableWindow().hermesDesktop!.getGatewayWsUrl()

    const rejected = minted.then(
      () => null,
      error => error
    )

    await vi.advanceTimersByTimeAsync(GATEWAY_TICKET_MINT_TIMEOUT_MS - 1)
    expect(signals[0]?.aborted).toBe(false)

    await vi.advanceTimersByTimeAsync(1)
    expect(signals[0]?.aborted).toBe(true)

    const error = await rejected
    expect(error).toBeInstanceOf(BrowserTimeoutError)
    expect((error as BrowserTimeoutError).timeoutMs).toBe(20_000)
  })

  it('keeps audio and host-terminal ticket mints on the 30s default timeout', async () => {
    vi.useFakeTimers()
    seedWebappSession('served-token')
    const { signals } = hangingFetch()
    expect(installBrowserDesktopBridge()).toBe(true)

    const audio = mutableWindow().hermesDesktop!.getAudioWsUrl!({ path: '/api/audio/speak-stream' })

    const audioErr = audio.then(
      () => null,
      error => error
    )

    const term = mutableWindow().hermesDesktop!.terminal.start({ cwd: '/work' })

    const termErr = term.then(
      () => null,
      error => error
    )

    await vi.advanceTimersByTimeAsync(GATEWAY_TICKET_MINT_TIMEOUT_MS)
    expect(signals).toHaveLength(2)
    expect(signals[0]?.aborted).toBe(false)
    expect(signals[1]?.aborted).toBe(false)

    await vi.advanceTimersByTimeAsync(10_000)
    expect(signals[0]?.aborted).toBe(true)
    expect(signals[1]?.aborted).toBe(true)
    expect(await audioErr).toBeInstanceOf(BrowserTimeoutError)
    expect(await termErr).toBeInstanceOf(BrowserTimeoutError)
  })
})

describe('browserFetchBlob shared sign-in policy', () => {
  it('applies gated 401 reauth redirect and loopback 401 sign-in policy identically to browserFetch', async () => {
    const reauthListener = vi.fn((event: Event) => event.preventDefault())
    window.addEventListener('hermes:browser-reauth-required', reauthListener)

    vi.stubGlobal(
      'fetch',
      vi.fn(
        async () =>
          new Response(
            JSON.stringify({ detail: 'Session expired', error: 'session_expired', login_url: '/auth/login' }),
            {
              headers: { 'content-type': 'application/json' },
              status: 401
            }
          )
      )
    )

    try {
      const gatedErr = await browserFetchBlob(gatedBootstrap, { path: '/api/ops/backup/download?archive=a.zip' }).catch(
        err => err
      )
      expect(gatedErr).toBeInstanceOf(BrowserReauthRequiredError)
      expect(reauthListener).toHaveBeenCalledTimes(1)

      const loopbackBootstrap: BrowserBootstrap = {
        authRequired: false,
        basePath: '',
        privateSession: true,
        token: 'loopback-token'
      }
      const loopbackErr = await browserFetchBlob(loopbackBootstrap, {
        path: '/api/ops/backup/download?archive=a.zip'
      }).catch(err => err)
      expect(loopbackErr).toBeInstanceOf(Error)
      expect((loopbackErr as Error).message).toMatch(/hermes webapp/i)
    } finally {
      window.removeEventListener('hermes:browser-reauth-required', reauthListener)
    }
  })
})
