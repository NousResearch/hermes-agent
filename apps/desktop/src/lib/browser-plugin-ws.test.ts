// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest'

import { pluginSocket } from '@/api/plugins'
import { setApiRequestConnection, setApiRequestProfile } from '@/hermes'
import { clearWebappSession, seedWebappSession } from '@/test/webapp-session'

import { installBrowserDesktopBridge } from './browser-desktop-bridge'

type MutableWindow = Window & {
  __HERMES_AUTH_REQUIRED__?: boolean
  __HERMES_BASE_PATH__?: string
  __HERMES_UI_SURFACE__?: string
  hermesDesktop?: Window['hermesDesktop']
}

const mutableWindow = () => window as unknown as MutableWindow

class FakeWebSocket {
  static all: FakeWebSocket[] = []
  closed = false
  onclose: (() => void) | null = null
  onmessage: ((event: { data: unknown }) => void) | null = null
  onopen: (() => void) | null = null
  constructor(
    readonly url: string,
    readonly protocols?: string | string[]
  ) {
    FakeWebSocket.all.push(this)
  }
  close() {
    this.closed = true
    this.onclose?.()
  }
}

afterEach(() => {
  FakeWebSocket.all = []
  const win = mutableWindow()
  delete win.__HERMES_AUTH_REQUIRED__
  delete win.__HERMES_BASE_PATH__
  delete win.__HERMES_UI_SURFACE__
  clearWebappSession()
  Reflect.deleteProperty(win, 'hermesDesktop')
  document.documentElement.removeAttribute('data-hermes-desktop-host')
  setApiRequestConnection(null)
  setApiRequestProfile(null)
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
  vi.useRealTimers()
})

describe('browser-hosted Desktop plugin WebSockets (HADESK-149)', () => {
  it('mints a single-use plugin ticket and connects via subprotocol on loopback Webapp without URL tokens', async () => {
    vi.useFakeTimers()
    vi.stubGlobal('WebSocket', FakeWebSocket)
    const token = 's'.repeat(43)
    const win = mutableWindow()
    win.__HERMES_UI_SURFACE__ = 'webapp'
    win.__HERMES_BASE_PATH__ = '/hermes'
    seedWebappSession(token)

    let mintCount = 0

    const fetchMock = vi.fn(async (input: RequestInfo | URL, _init?: RequestInit) => {
      const url = new URL(String(input))

      if (url.pathname === '/hermes/api/webapp/socket-ticket') {
        mintCount += 1

        return new Response(JSON.stringify({ ticket: `plg-ticket-${mintCount}`, ttl_seconds: 30 }), {
          headers: { 'content-type': 'application/json' },
          status: 200
        })
      }

      return new Response('Not Found', { status: 404 })
    })

    vi.stubGlobal('fetch', fetchMock)
    expect(installBrowserDesktopBridge()).toBe(true)

    const frames: unknown[] = []
    const dispose = pluginSocket('kanban', '/events?board=main&since=7', frame => frames.push(frame))
    await vi.advanceTimersByTimeAsync(0)

    expect(fetchMock).toHaveBeenCalledTimes(1)
    const [mintUrl, mintInit] = fetchMock.mock.calls[0] as [URL, RequestInit]
    expect(mintUrl.pathname).toBe('/hermes/api/webapp/socket-ticket')
    expect(mintUrl.searchParams.get('socket')).toBe('plugin')
    expect(mintUrl.searchParams.get('plugin')).toBe('kanban')
    expect(mintInit.method).toBe('POST')
    expect(new Headers(mintInit.headers).get('X-Hermes-Session-Token')).toBe(token)

    expect(FakeWebSocket.all).toHaveLength(1)
    const socket = FakeWebSocket.all[0]
    const dialed = new URL(socket.url)
    expect(dialed.pathname).toBe('/hermes/api/plugins/kanban/events')
    expect(dialed.searchParams.get('board')).toBe('main')
    expect(dialed.searchParams.get('since')).toBe('7')
    expect(dialed.searchParams.has('token')).toBe(false)
    expect(dialed.searchParams.has('ticket')).toBe(false)
    expect(socket.url).not.toContain(token)
    expect(socket.url).not.toContain('plg-ticket-1')
    expect(socket.protocols).toEqual(['hermes-plugin-v1', 'hermes-plugin-ticket.plg-ticket-1'])

    socket.onopen?.()
    socket.onmessage?.({ data: '{"events":[{"kind":"task_updated"}],"cursor":8}' })
    expect(frames).toEqual([{ cursor: 8, events: [{ kind: 'task_updated' }] }])

    // Reconnect mints a fresh single-use ticket rather than replaying the first one.
    socket.onclose?.()
    await vi.advanceTimersByTimeAsync(31_000)
    expect(FakeWebSocket.all).toHaveLength(2)
    expect(FakeWebSocket.all[1].protocols).toEqual(['hermes-plugin-v1', 'hermes-plugin-ticket.plg-ticket-2'])
    dispose()
  })

  it('connects via cookie-minted ticket subprotocol on a gated OAuth Webapp', async () => {
    vi.useFakeTimers()
    vi.stubGlobal('WebSocket', FakeWebSocket)
    const win = mutableWindow()
    win.__HERMES_AUTH_REQUIRED__ = true
    win.__HERMES_UI_SURFACE__ = 'webapp'

    const fetchMock = vi.fn(
      async (_input: RequestInfo | URL, _init?: RequestInit) =>
        new Response(JSON.stringify({ ticket: 'gated-ticket', ttl_seconds: 30 }), {
          headers: { 'content-type': 'application/json' },
          status: 200
        })
    )

    vi.stubGlobal('fetch', fetchMock)
    expect(installBrowserDesktopBridge()).toBe(true)
    setApiRequestProfile('worker-b')

    const frames: unknown[] = []
    const dispose = pluginSocket('kanban', '/events?board=ops', frame => frames.push(frame))
    await vi.advanceTimersByTimeAsync(0)

    const [mintUrl, mintInit] = fetchMock.mock.calls[0] as [URL, RequestInit]
    expect(mintUrl.pathname).toBe('/api/webapp/socket-ticket')
    expect(mintUrl.searchParams.get('socket')).toBe('plugin')
    expect(mintUrl.searchParams.get('plugin')).toBe('kanban')
    expect(mintUrl.searchParams.get('profile')).toBe('worker-b')
    expect(mintInit.credentials).toBe('same-origin')
    expect(new Headers(mintInit.headers).has('X-Hermes-Session-Token')).toBe(false)

    expect(FakeWebSocket.all).toHaveLength(1)
    const dialed = new URL(FakeWebSocket.all[0].url)
    expect(dialed.pathname).toBe('/api/plugins/kanban/events')
    expect(dialed.searchParams.get('board')).toBe('ops')
    expect(dialed.searchParams.get('profile')).toBe('worker-b')
    expect(dialed.searchParams.has('token')).toBe(false)
    expect(dialed.searchParams.has('ticket')).toBe(false)
    expect(FakeWebSocket.all[0].protocols).toEqual(['hermes-plugin-v1', 'hermes-plugin-ticket.gated-ticket'])

    FakeWebSocket.all[0].onopen?.()
    FakeWebSocket.all[0].onmessage?.({ data: '{"ok":true}' })
    expect(frames).toEqual([{ ok: true }])
    dispose()
  })

  it('mints a plugin-scoped relay ticket for a saved remote connection on the Webapp', async () => {
    vi.useFakeTimers()
    vi.stubGlobal('WebSocket', FakeWebSocket)
    const win = mutableWindow()
    win.__HERMES_AUTH_REQUIRED__ = true
    win.__HERMES_UI_SURFACE__ = 'webapp'
    win.__HERMES_BASE_PATH__ = '/hermes'

    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = new URL(String(input))

      if (url.pathname === '/hermes/api/gateway-connections') {
        return new Response(
          JSON.stringify({
            connections: [
              { id: 'local', kind: 'local', label: 'Hub' },
              { authMode: 'token', id: 'mini', kind: 'remote', label: 'Mini', url: 'https://mini.example' }
            ],
            lastUsed: 'local',
            launchMode: 'primary',
            primary: 'local'
          }),
          { headers: { 'content-type': 'application/json' }, status: 200 }
        )
      }

      if (url.pathname === '/hermes/api/webapp/socket-ticket') {
        return new Response(
          JSON.stringify({ connection_id: 'mini', plugin: 'kanban', ticket: 'relay-plg-ticket', ttl_seconds: 30 }),
          {
            headers: { 'content-type': 'application/json' },
            status: 200
          }
        )
      }

      return new Response('Not Found', { status: 404 })
    })

    vi.stubGlobal('fetch', fetchMock)
    expect(installBrowserDesktopBridge()).toBe(true)
    await window.hermesDesktop.connections!.list()
    setApiRequestConnection('mini')
    setApiRequestProfile('research')

    const dispose = pluginSocket('kanban', '/events?board=main', () => undefined)
    await vi.advanceTimersByTimeAsync(0)

    const mintCall = fetchMock.mock.calls.find(([u]) =>
      new URL(String(u)).pathname.endsWith('/api/webapp/socket-ticket')
    )!
    const mintUrl = new URL(String(mintCall[0]))
    expect(mintUrl.searchParams.get('socket')).toBe('relay')
    expect(mintUrl.searchParams.get('plugin')).toBe('kanban')
    expect(mintUrl.searchParams.get('connection_id')).toBe('mini')
    expect(mintUrl.searchParams.get('profile')).toBe('research')

    expect(FakeWebSocket.all).toHaveLength(1)
    const dialed = new URL(FakeWebSocket.all[0].url)
    expect(dialed.pathname).toBe('/hermes/api/relay/mini/api/plugins/kanban/events')
    expect(dialed.searchParams.get('board')).toBe('main')
    expect(dialed.searchParams.get('profile')).toBe('research')
    expect(dialed.searchParams.has('relay_ticket')).toBe(false)
    expect(dialed.searchParams.has('token')).toBe(false)
    expect(dialed.searchParams.has('ticket')).toBe(false)
    expect(FakeWebSocket.all[0].protocols).toEqual(['hermes-plugin-v1', 'hermes-plugin-ticket.relay-plg-ticket'])
    dispose()
  })

  it.each([
    [400, 'Unknown socket'],
    [404, 'Webapp plugin tickets are unavailable on this surface'],
    [405, 'Method Not Allowed']
  ])('falls back cleanly to HTTP polling without dialing when gateway answers %d', async (status, body) => {
    vi.useFakeTimers()
    vi.stubGlobal('WebSocket', FakeWebSocket)
    const win = mutableWindow()
    win.__HERMES_AUTH_REQUIRED__ = true
    win.__HERMES_UI_SURFACE__ = 'webapp'

    const fetchMock = vi.fn(async () => new Response(JSON.stringify({ detail: body }), { status }))
    vi.stubGlobal('fetch', fetchMock)
    expect(installBrowserDesktopBridge()).toBe(true)

    const dispose = pluginSocket('kanban', '/events', () => undefined)

    try {
      await vi.advanceTimersByTimeAsync(120_000)

      expect(fetchMock).toHaveBeenCalledTimes(1)
      expect(FakeWebSocket.all).toHaveLength(0)
    } finally {
      dispose()
    }
  })

  it('stops retrying when a private loopback Webapp session returns 401 after sign-out', async () => {
    vi.useFakeTimers()
    vi.stubGlobal('WebSocket', FakeWebSocket)
    const win = mutableWindow()
    win.__HERMES_AUTH_REQUIRED__ = false
    win.__HERMES_UI_SURFACE__ = 'webapp'
    seedWebappSession('r'.repeat(43))

    const fetchMock = vi.fn(async () => new Response(JSON.stringify({ detail: 'Unauthorized' }), { status: 401 }))
    vi.stubGlobal('fetch', fetchMock)
    expect(installBrowserDesktopBridge()).toBe(true)

    const dispose = pluginSocket('kanban', '/events', () => undefined)

    try {
      await vi.advanceTimersByTimeAsync(120_000)

      expect(fetchMock).toHaveBeenCalledTimes(1)
      expect(FakeWebSocket.all).toHaveLength(0)
    } finally {
      dispose()
    }
  })

  it('stops after bounded refusals when ticket mint returns 403 and leaves polling fallback active', async () => {
    vi.useFakeTimers()
    vi.stubGlobal('WebSocket', FakeWebSocket)
    const win = mutableWindow()
    win.__HERMES_AUTH_REQUIRED__ = true
    win.__HERMES_UI_SURFACE__ = 'webapp'

    const fetchMock = vi.fn(async () => new Response(JSON.stringify({ detail: 'Forbidden' }), { status: 403 }))
    vi.stubGlobal('fetch', fetchMock)
    expect(installBrowserDesktopBridge()).toBe(true)

    const dispose = pluginSocket('kanban', '/events', () => undefined)
    await vi.advanceTimersByTimeAsync(600_000)

    expect(fetchMock).toHaveBeenCalledTimes(5)
    expect(FakeWebSocket.all).toHaveLength(0)
    dispose()
  })

  it('rejects path traversal and encoded dot segments before minting any ticket', async () => {
    const win = mutableWindow()
    win.__HERMES_AUTH_REQUIRED__ = true
    win.__HERMES_UI_SURFACE__ = 'webapp'

    const fetchMock = vi.fn()
    vi.stubGlobal('fetch', fetchMock)
    expect(installBrowserDesktopBridge()).toBe(true)

    for (const bad of ['/%2e%2e/other/events', '/a%2fb', '/%5c..%5cother', '/./events']) {
      await expect(window.hermesDesktop.getPluginWsUrl!({ path: bad, pluginId: 'kanban' })).rejects.toThrow(
        'Invalid plugin socket path'
      )
    }

    await expect(window.hermesDesktop.getPluginWsUrl!({ path: '/events', pluginId: '../ws' })).rejects.toThrow(
      'Invalid plugin id'
    )
    expect(fetchMock).not.toHaveBeenCalled()
  })

  it('strips caller-supplied URL credential and conflicting profile params via endpointUrl', async () => {
    const win = mutableWindow()
    win.__HERMES_AUTH_REQUIRED__ = true
    win.__HERMES_UI_SURFACE__ = 'webapp'
    win.__HERMES_BASE_PATH__ = '/hermes'

    const fetchMock = vi.fn(
      async () =>
        new Response(JSON.stringify({ plugin: 'kanban', ticket: 'clean-ticket', ttl_seconds: 30 }), {
          headers: { 'content-type': 'application/json' },
          status: 200
        })
    )

    vi.stubGlobal('fetch', fetchMock)
    expect(installBrowserDesktopBridge()).toBe(true)

    const reply = await window.hermesDesktop.getPluginWsUrl!({
      path: '/events?board=main&profile=stale&token=leak1&ticket=leak2&relay_ticket=leak3',
      pluginId: 'kanban',
      profile: 'worker-b'
    })

    expect(reply).not.toBeNull()
    expect(reply).toMatchObject({ protocols: ['hermes-plugin-v1', 'hermes-plugin-ticket.clean-ticket'] })
    const dialed = new URL((reply as { url: string }).url)
    expect(dialed.protocol).toBe('ws:')
    expect(dialed.pathname).toBe('/hermes/api/plugins/kanban/events')
    expect(dialed.searchParams.get('board')).toBe('main')
    expect(dialed.searchParams.getAll('profile')).toEqual(['worker-b'])
    expect(dialed.searchParams.has('token')).toBe(false)
    expect(dialed.searchParams.has('ticket')).toBe(false)
    expect(dialed.searchParams.has('relay_ticket')).toBe(false)

    // Launch-profile mint (no payload.profile) must strip any caller-supplied ?profile= too.
    const launchReply = await window.hermesDesktop.getPluginWsUrl!({
      path: '/events?board=main&profile=stale',
      pluginId: 'kanban'
    })
    const launchDialed = new URL((launchReply as { url: string }).url)
    expect(launchDialed.searchParams.get('board')).toBe('main')
    expect(launchDialed.searchParams.has('profile')).toBe(false)
  })

  it('falls back cleanly to HTTP polling when an older hub returns an unscoped relay ticket', async () => {
    vi.useFakeTimers()
    vi.stubGlobal('WebSocket', FakeWebSocket)
    const win = mutableWindow()
    win.__HERMES_AUTH_REQUIRED__ = true
    win.__HERMES_UI_SURFACE__ = 'webapp'

    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = new URL(String(input))

      if (url.pathname === '/api/gateway-connections') {
        return new Response(
          JSON.stringify({
            connections: [
              { id: 'local', kind: 'local', label: 'Hub' },
              { authMode: 'token', id: 'mini', kind: 'remote', label: 'Mini', url: 'https://mini.example' }
            ],
            lastUsed: 'local',
            launchMode: 'primary',
            primary: 'local'
          }),
          { headers: { 'content-type': 'application/json' }, status: 200 }
        )
      }

      if (url.pathname === '/api/webapp/socket-ticket') {
        // Pre-change hub ignores `plugin` and `connection_id` on `socket=relay` and returns an unscoped ticket.
        return new Response(JSON.stringify({ ticket: 'legacy-unscoped-relay', ttl_seconds: 30 }), {
          headers: { 'content-type': 'application/json' },
          status: 200
        })
      }

      return new Response('Not Found', { status: 404 })
    })

    vi.stubGlobal('fetch', fetchMock)
    expect(installBrowserDesktopBridge()).toBe(true)
    await window.hermesDesktop.connections!.list()
    setApiRequestConnection('mini')

    const dispose = pluginSocket('kanban', '/events', () => undefined)

    try {
      await vi.advanceTimersByTimeAsync(120_000)

      const mintCalls = fetchMock.mock.calls.filter(([u]) =>
        new URL(String(u)).pathname.endsWith('/api/webapp/socket-ticket')
      )
      expect(mintCalls).toHaveLength(1)
      expect(FakeWebSocket.all).toHaveLength(0)
    } finally {
      dispose()
    }
  })

  it('retries transient 503 mint failures with backoff and connects once the gateway recovers', async () => {
    vi.useFakeTimers()
    vi.stubGlobal('WebSocket', FakeWebSocket)
    const win = mutableWindow()
    win.__HERMES_AUTH_REQUIRED__ = true
    win.__HERMES_UI_SURFACE__ = 'webapp'

    let calls = 0

    const fetchMock = vi.fn(async () => {
      calls += 1

      return calls < 3
        ? new Response('Service Unavailable', { status: 503 })
        : new Response(JSON.stringify({ ticket: 'recovered-ticket', ttl_seconds: 30 }), { status: 200 })
    })

    vi.stubGlobal('fetch', fetchMock)
    expect(installBrowserDesktopBridge()).toBe(true)

    const frames: unknown[] = []
    const dispose = pluginSocket('kanban', '/events', frame => frames.push(frame))
    await vi.advanceTimersByTimeAsync(90_000)

    expect(calls).toBe(3)
    expect(FakeWebSocket.all).toHaveLength(1)
    expect(FakeWebSocket.all[0].protocols).toEqual(['hermes-plugin-v1', 'hermes-plugin-ticket.recovered-ticket'])
    FakeWebSocket.all[0].onopen?.()
    FakeWebSocket.all[0].onmessage?.({ data: '{"recovered":true}' })
    expect(frames).toEqual([{ recovered: true }])
    dispose()
  })

  it('falls back to polling for relayed connections off the Webapp surface and re-mints on profile switch', async () => {
    vi.useFakeTimers()
    vi.stubGlobal('WebSocket', FakeWebSocket)
    const win = mutableWindow()
    win.__HERMES_AUTH_REQUIRED__ = true
    // Standalone dashboard (no __HERMES_UI_SURFACE__ = 'webapp'): relayed connections stay on polling.
    let counter = 0

    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = new URL(String(input))

      if (url.pathname === '/api/webapp/socket-ticket') {
        counter += 1

        return new Response(JSON.stringify({ ticket: `t-${counter}`, ttl_seconds: 30 }), { status: 200 })
      }

      return new Response('Not Found', { status: 404 })
    })

    vi.stubGlobal('fetch', fetchMock)
    expect(installBrowserDesktopBridge()).toBe(true)

    await expect(
      window.hermesDesktop.getPluginWsUrl!({ connectionId: 'mini', path: '/events', pluginId: 'kanban' })
    ).resolves.toBeNull()
    expect(fetchMock).not.toHaveBeenCalled()

    // Profile switch closes the old socket and mints a fresh ticket scoped to the new profile.
    setApiRequestProfile('alpha')
    const dispose = pluginSocket('kanban', '/events', () => undefined)
    await vi.advanceTimersByTimeAsync(0)
    expect(FakeWebSocket.all).toHaveLength(1)
    expect(new URL(FakeWebSocket.all[0].url).searchParams.get('profile')).toBe('alpha')
    FakeWebSocket.all[0].onopen?.()

    setApiRequestProfile('beta')
    await vi.advanceTimersByTimeAsync(0)
    expect(FakeWebSocket.all[0].closed).toBe(true)
    expect(FakeWebSocket.all).toHaveLength(2)
    expect(new URL(FakeWebSocket.all[1].url).searchParams.get('profile')).toBe('beta')
    expect(FakeWebSocket.all[1].protocols).toEqual(['hermes-plugin-v1', 'hermes-plugin-ticket.t-2'])
    dispose()
  })
})
