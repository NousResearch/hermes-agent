import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { BootFailureOverlay } from '@/components/boot-failure-overlay'
import { installBrowserDesktopBridge } from '@/lib/browser-desktop-bridge'
import { UnservedProfileError } from '@/lib/browser-served-profiles'
import { $desktopBoot } from '@/store/boot'
import { closeSecondaryGateways } from '@/store/gateway'
import { $activeGatewayProfile } from '@/store/profile'
import { $connection, $gatewayState } from '@/store/session'
import { clearWebappSession, seedWebappSession } from '@/test/webapp-session'

import { FakeWebSocket } from '../../../test/fake-gateway-socket'

import { takeGatewaySurvivor } from './gateway-hmr-survivor'
import { useGatewayBoot } from './use-gateway-boot'

vi.mock(import('@/store/notifications'), async importOriginal => ({
  ...(await importOriginal()),
  notifyError: vi.fn()
}))

vi.mock(import('@/store/terminal-backend-warning'), () => ({
  warnIfTerminalBackendUnavailable: vi.fn(async () => false)
}))

type MutableWindow = Window & {
  __HERMES_AUTH_REQUIRED__?: boolean
  __HERMES_BASE_PATH__?: string
  __HERMES_DASHBOARD_PROFILE__?: string
  __HERMES_UI_SURFACE__?: string
  hermesDesktop?: Window['hermesDesktop']
}

function Harness() {
  useGatewayBoot({
    beforeConnectionSwitch: () => undefined,
    handleGatewayEvent: () => undefined,
    handleServerRequest: () => false,
    onConnectionReady: () => undefined,
    onGatewayReady: () => undefined,
    refreshHermesConfig: async () => undefined,
    refreshSessions: async () => undefined
  })

  return null
}

function closeSurvivor() {
  try {
    takeGatewaySurvivor()?.gateway.close()
  } catch {
    // ignore
  }
}

const originalWebSocket = globalThis.WebSocket

async function flush(ms = 0) {
  await act(async () => {
    await vi.advanceTimersByTimeAsync(ms)
  })
}

async function advanceWebappBackoff() {
  await flush(5_000)
}

function resetBootState() {
  $gatewayState.set('idle')
  $desktopBoot.set({
    error: null,
    fakeMode: false,
    message: '',
    phase: 'init',
    progress: 0,
    running: true,
    timestamp: Date.now(),
    visible: true
  })
}

function enableGatedWebapp() {
  const win = window as MutableWindow
  win.__HERMES_AUTH_REQUIRED__ = true
  win.__HERMES_UI_SURFACE__ = 'webapp'
  expect(installBrowserDesktopBridge()).toBe(true)
}

function enableTokenWebapp() {
  seedWebappSession('served-token')
  expect(installBrowserDesktopBridge()).toBe(true)
}

beforeEach(() => {
  closeSurvivor()
  closeSecondaryGateways()
  $activeGatewayProfile.set('default')
  $connection.set(null)
  vi.useFakeTimers()
  // Boot retries use full-jitter backoff: an unpinned Math.random near 0 schedules the retry at
  // ~0ms, so it fires inside the first flush() and every "one attempt so far" check sees two.
  vi.spyOn(Math, 'random').mockReturnValue(0.5)
  FakeWebSocket.mode = 'open'
  FakeWebSocket.instances = []
  FakeWebSocket.pingMode = 'pong'
  ;(globalThis as { WebSocket: unknown }).WebSocket = FakeWebSocket
  resetBootState()
})

afterEach(() => {
  cleanup()
  closeSurvivor()
  closeSecondaryGateways()
  $connection.set(null)
  $activeGatewayProfile.set('default')
  vi.useRealTimers()
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
  ;(globalThis as { WebSocket: unknown }).WebSocket = originalWebSocket
  const win = window as MutableWindow
  Reflect.deleteProperty(win, 'hermesDesktop')
  delete win.__HERMES_AUTH_REQUIRED__
  delete win.__HERMES_BASE_PATH__
  delete win.__HERMES_DASHBOARD_PROFILE__
  delete win.__HERMES_UI_SURFACE__
  globalThis.document.documentElement.removeAttribute('data-hermes-desktop-host')
  clearWebappSession()
  window.localStorage.clear()
  window.history.replaceState(null, '', '/#/')
})

describe('useGatewayBoot Webapp ticket-mint retries', () => {
  it.each([
    [502, 503],
    [504, 502]
  ])(
    'retries transient %i/%i ticket-mint failures on browser-hosted Webapp boot until ready',
    async (first, second) => {
      let mintAttempts = 0

      vi.stubGlobal(
        'fetch',
        vi.fn(async (input: RequestInfo | URL) => {
          const url = new URL(String(input))

          if (url.pathname.endsWith('/api/webapp/socket-ticket')) {
            mintAttempts += 1

            if (mintAttempts === 1) {
              return new Response('Bad Gateway', { status: first })
            }

            if (mintAttempts === 2) {
              return new Response('Service Unavailable', { status: second })
            }

            return new Response(JSON.stringify({ ticket: `ticket-${mintAttempts}` }), { status: 200 })
          }

          return new Response(JSON.stringify({}), { status: 200 })
        })
      )

      enableGatedWebapp()
      render(<Harness />)
      await flush()

      expect(mintAttempts).toBe(1)
      expect($desktopBoot.get().error).toBeNull()
      expect($desktopBoot.get().running).toBe(true)

      await flush(249)
      expect(mintAttempts).toBe(1)
      await flush(1)
      expect(mintAttempts).toBe(2)
      expect($desktopBoot.get().error).toBeNull()

      await flush(499)
      expect(mintAttempts).toBe(2)
      await flush(1)
      await flush(10)
      expect(mintAttempts).toBe(3)
      expect($gatewayState.get()).toBe('open')
      expect($desktopBoot.get().error).toBeNull()
      expect($desktopBoot.get().running).toBe(false)
    }
  )

  it('retries fetch network rejection during Webapp ticket mint', async () => {
    let mintAttempts = 0

    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL) => {
        const url = new URL(String(input))

        if (url.pathname.endsWith('/api/webapp/socket-ticket')) {
          mintAttempts += 1

          if (mintAttempts === 1) {
            throw new TypeError('Failed to fetch')
          }

          return new Response(JSON.stringify({ ticket: 'recovered-ticket' }), { status: 200 })
        }

        return new Response(JSON.stringify({}), { status: 200 })
      })
    )

    enableGatedWebapp()
    render(<Harness />)
    await flush()

    expect(mintAttempts).toBe(1)
    expect($desktopBoot.get().error).toBeNull()

    await advanceWebappBackoff()
    expect(mintAttempts).toBe(2)
    expect($gatewayState.get()).toBe('open')
    expect($desktopBoot.get().error).toBeNull()
  })

  it('aborts a stalled ticket-mint POST at 20s and retries without overlapping fetches', async () => {
    let mintAttempts = 0
    let inFlight = 0
    let maxConcurrent = 0
    const signals: (AbortSignal | null | undefined)[] = []

    vi.stubGlobal(
      'fetch',
      vi.fn((input: RequestInfo | URL, init?: RequestInit) => {
        const url = new URL(String(input))

        if (!url.pathname.endsWith('/api/webapp/socket-ticket')) {
          return Promise.resolve(new Response(JSON.stringify({}), { status: 200 }))
        }

        mintAttempts += 1
        inFlight += 1
        maxConcurrent = Math.max(maxConcurrent, inFlight)
        signals.push(init?.signal)

        if (mintAttempts === 1) {
          return new Promise<Response>((_resolve, reject) => {
            init?.signal?.addEventListener(
              'abort',
              () => {
                inFlight -= 1
                reject(new DOMException('aborted', 'AbortError'))
              },
              { once: true }
            )
          })
        }

        inFlight -= 1

        return Promise.resolve(new Response(JSON.stringify({ ticket: 'ticket-2' }), { status: 200 }))
      })
    )

    enableGatedWebapp()
    render(<Harness />)
    await flush()

    expect(mintAttempts).toBe(1)
    expect(inFlight).toBe(1)
    expect(signals[0]?.aborted).toBe(false)

    await flush(19_999)
    expect(mintAttempts).toBe(1)
    expect(signals[0]?.aborted).toBe(false)

    await flush(1)
    expect(signals[0]?.aborted).toBe(true)
    expect(inFlight).toBe(0)
    expect($desktopBoot.get().error).toBeNull()

    await advanceWebappBackoff()
    expect(mintAttempts).toBe(2)
    expect(maxConcurrent).toBe(1)
    expect(inFlight).toBe(0)
    expect($gatewayState.get()).toBe('open')
    expect($desktopBoot.get().error).toBeNull()
  })

  it('stops after 5 retries on persistent 502s and surfaces the recovery overlay', async () => {
    let mintAttempts = 0

    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL) => {
        const url = new URL(String(input))

        if (url.pathname.endsWith('/api/webapp/socket-ticket')) {
          mintAttempts += 1

          return new Response('Bad Gateway', { status: 502 })
        }

        return new Response(JSON.stringify({}), { status: 200 })
      })
    )

    enableGatedWebapp()
    render(<Harness />)
    await flush()

    for (let i = 0; i < 8; i += 1) {
      await advanceWebappBackoff()
    }

    expect(mintAttempts).toBe(6)
    expect($desktopBoot.get().error).toContain('502: Bad Gateway')
    expect($desktopBoot.get().running).toBe(false)

    await flush(30_000)
    expect(mintAttempts).toBe(6)
  })

  it('bounds repeated 20s stalled ticket-mint timeouts by total elapsed budget', async () => {
    let mintAttempts = 0
    let maxConcurrent = 0
    let inFlight = 0

    vi.stubGlobal(
      'fetch',
      vi.fn((input: RequestInfo | URL, init?: RequestInit) => {
        const url = new URL(String(input))

        if (!url.pathname.endsWith('/api/webapp/socket-ticket')) {
          return Promise.resolve(new Response(JSON.stringify({}), { status: 200 }))
        }

        mintAttempts += 1
        inFlight += 1
        maxConcurrent = Math.max(maxConcurrent, inFlight)

        return new Promise<Response>((_resolve, reject) => {
          init?.signal?.addEventListener(
            'abort',
            () => {
              inFlight -= 1
              reject(new DOMException('aborted', 'AbortError'))
            },
            { once: true }
          )
        })
      })
    )

    enableGatedWebapp()
    render(<Harness />)
    await flush()

    for (let i = 0; i < 6; i += 1) {
      await flush(25_000)
    }

    expect(maxConcurrent).toBe(1)
    expect(inFlight).toBe(0)
    expect(mintAttempts).toBeGreaterThanOrEqual(2)
    expect(mintAttempts).toBeLessThan(6)
    expect($desktopBoot.get().error).toBeTruthy()
    expect($desktopBoot.get().running).toBe(false)
  })

  it.each([
    ['401 reauth', 401, JSON.stringify({ error: 'session_expired', login_url: '/login' })],
    ['403 forbidden', 403, '{"detail":"forbidden"}'],
    ['400 bad request', 400, '{"detail":"bad_request"}'],
    ['404 not found', 404, '{"detail":"not_found"}'],
    ['500 server error', 500, '{"detail":"internal"}'],
    ['malformed HTML body', 200, '<!doctype html><html><body>proxy</body></html>'],
    ['empty ticket payload', 200, JSON.stringify({})],
    ['invalid JSON', 200, '{not-json']
  ])('does not retry %s during Webapp ticket mint', async (_label, status, body) => {
    let mintAttempts = 0
    const preventReauth = (event: Event) => event.preventDefault()
    window.addEventListener('hermes:browser-reauth-required', preventReauth)

    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL) => {
        const url = new URL(String(input))

        if (url.pathname.endsWith('/api/webapp/socket-ticket')) {
          mintAttempts += 1

          return new Response(body, { status })
        }

        return new Response(JSON.stringify({}), { status: 200 })
      })
    )

    try {
      enableGatedWebapp()
      render(<Harness />)
      await flush()

      expect(mintAttempts).toBe(1)
      expect($desktopBoot.get().error).toBeTruthy()
      expect($desktopBoot.get().running).toBe(false)

      await flush(30_000)
      expect(mintAttempts).toBe(1)
    } finally {
      window.removeEventListener('hermes:browser-reauth-required', preventReauth)
    }
  })

  it('does not retry private token-session 401 (webappSignInRequired)', async () => {
    let mintAttempts = 0

    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL) => {
        const url = new URL(String(input))

        if (url.pathname.endsWith('/api/webapp/socket-ticket')) {
          mintAttempts += 1

          return new Response('Unauthorized', { status: 401 })
        }

        return new Response(JSON.stringify({}), { status: 200 })
      })
    )

    enableTokenWebapp()
    render(<Harness />)
    await flush()

    expect(mintAttempts).toBe(1)
    expect($desktopBoot.get().error).toContain('hermes webapp')

    await flush(30_000)
    expect(mintAttempts).toBe(1)
  })

  it('does not retry UnservedProfileError or arbitrary programming TypeError during Webapp mint', async () => {
    // The mint itself is mocked below, but boot still reads the saved-connections registry over
    // fetch; unstubbed, that is a real request to the jsdom origin (localhost:3000).
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => new Response(JSON.stringify({}), { status: 200 }))
    )

    for (const error of [
      new UnservedProfileError('solo'),
      new TypeError("Cannot read properties of undefined (reading 'ticket')")
    ]) {
      cleanup()
      resetBootState()
      const win = window as MutableWindow
      Reflect.deleteProperty(win, 'hermesDesktop')
      globalThis.document.documentElement.removeAttribute('data-hermes-desktop-host')
      enableGatedWebapp()

      const mintSpy = vi.spyOn(win.hermesDesktop!, 'getGatewayWsUrl').mockRejectedValue(error)

      render(<Harness />)
      await flush()

      expect(mintSpy).toHaveBeenCalledTimes(1)
      expect($desktopBoot.get().error).toBeTruthy()

      await flush(30_000)
      expect(mintSpy).toHaveBeenCalledTimes(1)
    }
  })

  it('aborts in-flight mint POST on unmount and never schedules a retry', async () => {
    let mintAttempts = 0
    let signal: AbortSignal | null | undefined

    vi.stubGlobal(
      'fetch',
      vi.fn((input: RequestInfo | URL, init?: RequestInit) => {
        const url = new URL(String(input))

        if (!url.pathname.endsWith('/api/webapp/socket-ticket')) {
          return Promise.resolve(new Response(JSON.stringify({}), { status: 200 }))
        }

        mintAttempts += 1
        signal = init?.signal

        return new Promise<Response>((_resolve, reject) => {
          init?.signal?.addEventListener('abort', () => reject(new DOMException('aborted', 'AbortError')), {
            once: true
          })
        })
      })
    )

    enableGatedWebapp()
    const view = render(<Harness />)
    await flush()

    expect(mintAttempts).toBe(1)
    expect(signal?.aborted).toBe(false)

    view.unmount()
    await flush()

    expect(signal?.aborted).toBe(true)

    await flush(30_000)
    expect(mintAttempts).toBe(1)
  })

  it('leaves native Electron remoteKind: "url" mint failures untouched when main reports non-retryable', async () => {
    const getGatewayWsUrl = vi.fn().mockRejectedValue(new Error('503: Service Unavailable'))

    const nativeDesktop = {
      getBootProgress: vi.fn(async () => ({
        error: null,
        fakeMode: false,
        message: 'ready',
        phase: 'backend.ready',
        progress: 100,
        retryable: false,
        running: false,
        timestamp: 1
      })),
      getConnection: vi.fn(async () => ({
        authMode: 'oauth' as const,
        baseUrl: 'https://remote.example',
        isFullscreen: false,
        logs: [],
        mode: 'remote' as const,
        nativeOverlayWidth: 0,
        remoteHost: 'remote.example',
        remoteKind: 'url' as const,
        source: 'settings' as const,
        token: '',
        windowButtonPosition: null,
        wsUrl: 'wss://remote.example/api/ws'
      })),
      getGatewayWsUrl,
      onBackendExit: vi.fn(() => () => undefined),
      onBootProgress: vi.fn(() => () => undefined),
      profile: {
        get: vi.fn(async () => ({ profile: 'default' })),
        getDefault: vi.fn(async () => null),
        onDefaultChanged: vi.fn(() => () => undefined),
        remember: vi.fn(async () => ({ profile: 'default' })),
        set: vi.fn(async () => ({ profile: 'default' })),
        setDefault: vi.fn(async () => ({ connectionId: null, profile: 'default' }))
      },
      revalidateConnection: vi.fn(async () => ({ ok: true, rebuilt: false })),
      sanitizeWorkspaceCwd: vi.fn(async (cwd?: null | string) => ({ cwd: cwd || '', sanitized: false }))
    }

    ;(window as MutableWindow).hermesDesktop = nativeDesktop as unknown as Window['hermesDesktop']

    render(<Harness />)
    await flush()

    expect(getGatewayWsUrl).toHaveBeenCalledTimes(1)
    expect($desktopBoot.get().error).toContain('503: Service Unavailable')

    await flush(30_000)
    expect(getGatewayWsUrl).toHaveBeenCalledTimes(1)
  })

  it('restarts Webapp boot in place when clicking Retry on BootFailureOverlay without reloading the page', async () => {
    const reload = vi.fn()
    const originalLocation = Object.getOwnPropertyDescriptor(window, 'location')!
    Object.defineProperty(window, 'location', {
      configurable: true,
      value: { ...window.location, reload }
    })

    let mintAttempts = 0
    let recover = false

    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL) => {
        const url = new URL(String(input))

        if (url.pathname.endsWith('/api/webapp/socket-ticket')) {
          mintAttempts += 1

          if (!recover) {
            return new Response('Bad Gateway', { status: 502 })
          }

          return new Response(JSON.stringify({ ticket: `ticket-${mintAttempts}` }), { status: 200 })
        }

        return new Response(JSON.stringify({}), { status: 200 })
      })
    )

    try {
      enableGatedWebapp()
      render(
        <>
          <Harness />
          <BootFailureOverlay />
        </>
      )
      await flush()

      for (let i = 0; i < 8; i += 1) {
        await advanceWebappBackoff()
      }

      expect(mintAttempts).toBe(6)
      expect($desktopBoot.get().error).toContain('502: Bad Gateway')

      const retryButton = screen.getByRole('button', { name: /retry/i })
      recover = true
      fireEvent.click(retryButton)
      await flush(10)

      expect(reload).not.toHaveBeenCalled()
      expect(mintAttempts).toBe(7)
      expect($gatewayState.get()).toBe('open')
      expect($desktopBoot.get().error).toBeNull()
      expect($desktopBoot.get().running).toBe(false)
    } finally {
      Object.defineProperty(window, 'location', originalLocation)
    }
  })
})
