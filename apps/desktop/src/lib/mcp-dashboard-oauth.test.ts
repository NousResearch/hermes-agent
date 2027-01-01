// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest'

import { setApiRequestConnection, setApiRequestProfile } from '@/api/client'
import { requestGatewayForAgent } from '@/store/gateway'

import { completeMcpDesktopOAuth, McpOAuthCancelled } from './mcp-dashboard-oauth'

vi.mock('@/store/gateway', () => ({ requestGatewayForAgent: vi.fn() }))

const redirectUri = 'http://127.0.0.1:49152/callback'
const authUrl = `https://idp.example/authorize?state=expected&redirect_uri=${encodeURIComponent(redirectUri)}`
const started = { ok: true, session_id: 'flow-1', auth_url: authUrl, flow: 'pkce' }
const tools = [{ name: 'list_reports', description: 'List reports' }]

function deferred<T>() {
  let resolve!: (value: T) => void
  let reject!: (error: Error) => void

  const promise = new Promise<T>((res, rej) => {
    resolve = res
    reject = rej
  })

  return { promise, resolve, reject }
}

function harness() {
  const callback = deferred<{ code: string | null; state: string | null; error: string | null }>()

  const bridge = {
    listen: vi.fn().mockResolvedValue({ id: 'listener-1', redirectUri }),
    wait: vi.fn(() => callback.promise),
    cancel: vi.fn(async () => {
      callback.resolve({ code: null, state: null, error: 'cancelled' })

      return true
    })
  }

  const api = vi.fn().mockRejectedValue(new Error('Desktop OAuth must not use the remote REST callback'))

  const openExternal = vi.fn(async () => {
    callback.resolve({ code: 'code-1', state: 'expected', error: null })
  })

  Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { mcpOauth: bridge, api, openExternal } })
  let relayed = false
  const rpc = vi.mocked(requestGatewayForAgent)
  rpc.mockImplementation(async (_connection, _profile, method) => {
    if (method.endsWith('.start')) {
      return started
    }

    if (method.endsWith('.callback')) {
      relayed = true

      return { ok: true }
    }

    if (method.endsWith('.cancel')) {
      return { ok: true, status: 'error' }
    }

    return { ok: true, status: relayed ? 'approved' : 'pending', tools }
  })

  return { bridge, callback, api, openExternal, rpc }
}

afterEach(() => {
  vi.resetAllMocks()
  setApiRequestConnection(null)
  setApiRequestProfile(null)
})

describe('Desktop MCP client callback lifecycle', () => {
  it.each(['local', 'remote-gateway'])(
    'relays through the native listener and keeps the %s owner after foreground changes',
    async connectionId => {
      const { bridge, api, openExternal, rpc } = harness()
      setApiRequestConnection(connectionId)
      setApiRequestProfile('origin-profile')
      const callbackResult = { code: 'code-1', state: 'expected', error: null }
      bridge.wait.mockResolvedValue(callbackResult)
      openExternal.mockImplementation(async () => {
        setApiRequestConnection('other-gateway')
        setApiRequestProfile('other-profile')
      })
      const result = await completeMcpDesktopOAuth({ serverName: 'reports', sleep: async () => {} })
      expect(result).toMatchObject({ status: 'approved', tools })
      expect(rpc).toHaveBeenCalledWith(
        connectionId,
        'origin-profile',
        'mcp.servers.oauth.start',
        { name: 'reports', client_redirect_uri: redirectUri },
        60_000
      )
      expect(rpc).toHaveBeenCalledWith(
        connectionId,
        'origin-profile',
        'mcp.servers.oauth.callback',
        { name: 'reports', session_id: 'flow-1', ...callbackResult },
        60_000
      )
      expect(rpc.mock.calls.every(call => call[0] === connectionId && call[1] === 'origin-profile')).toBe(true)
      expect(bridge.cancel).toHaveBeenCalledWith('listener-1')
      expect(api).not.toHaveBeenCalled()
    }
  )

  // A provider that takes only `localhost` moves the sign-in to that name of the same listener.
  it.each([
    ['http://localhost:49152/callback', true],
    ['http://localhost:49153/callback', false],
    ['http://localhost:49152/other', false],
    ['https://localhost:49152/callback', false],
    ['http://localhost.evil.test:49152/callback', false]
  ])('relays the redirect %s on a remote gateway: %s', async (moved, accepted) => {
    const { bridge, openExternal, rpc } = harness()
    const answer = rpc.getMockImplementation()!
    setApiRequestConnection('remote-gateway')
    rpc.mockImplementation(async (...call) =>
      call[2].endsWith('.start')
        ? { ...started, auth_url: `https://idp.example/authorize?redirect_uri=${encodeURIComponent(moved)}` }
        : answer(...call)
    )

    const outcome = await completeMcpDesktopOAuth({ serverName: 'reports', sleep: async () => {} }).then(
      flow => flow.status,
      () => 'refused'
    )

    expect(outcome).toBe(accepted ? 'approved' : 'refused')
    expect(openExternal).toHaveBeenCalledTimes(accepted ? 1 : 0)
    expect(bridge.wait).toHaveBeenCalledTimes(accepted ? 1 : 0)
  })

  it.each(['cancel', 'legacy'])('cleans up the owner before opening an unsafe authorization on %s', async outcome => {
    const { rpc, bridge, openExternal, api } = harness()
    setApiRequestConnection('remote-gateway')
    setApiRequestProfile('origin-profile')
    let cancelled = false
    rpc.mockImplementation(async (_connection, _profile, method) => {
      if (method.endsWith('.start')) {
        setApiRequestConnection('other-gateway')
        setApiRequestProfile('other-profile')
        cancelled = outcome === 'cancel'

        return outcome === 'legacy'
          ? { ...started, auth_url: 'https://idp.example/authorize?redirect_uri=http://remote/callback' }
          : started
      }

      return { ok: true }
    })
    const action = completeMcpDesktopOAuth({ serverName: 'reports', cancelled: () => cancelled })

    if (outcome === 'cancel') {
      await expect(action).rejects.toBeInstanceOf(McpOAuthCancelled)
    } else {
      await expect(action).rejects.toThrow('Update the Hermes backend')
    }

    expect(openExternal).not.toHaveBeenCalled()
    expect(bridge.cancel).toHaveBeenCalledWith('listener-1')
    expect(rpc).toHaveBeenCalledWith(
      'remote-gateway',
      'origin-profile',
      'mcp.servers.oauth.cancel',
      { name: 'reports', session_id: 'flow-1' },
      60_000
    )
    expect(rpc.mock.calls.every(call => call[0] === 'remote-gateway' && call[1] === 'origin-profile')).toBe(true)
    expect(api).not.toHaveBeenCalled()
  })

  // openExternal would reveal a file or start a mail draft for these.
  it.each(['file:///tmp/reports', 'mailto:someone@example.test'])(
    'opens nothing when the sign-in address is %s',
    async address => {
      const { rpc, bridge, openExternal } = harness()
      setApiRequestConnection('remote-gateway')
      rpc.mockImplementation(async (_connection, _profile, method) =>
        method.endsWith('.start')
          ? { ...started, auth_url: `${address}?state=expected&redirect_uri=${encodeURIComponent(redirectUri)}` }
          : { ok: true, status: 'approved', tools }
      )

      await expect(completeMcpDesktopOAuth({ serverName: 'reports', sleep: async () => {} })).rejects.toThrow(
        'invalid authorization URL'
      )

      expect(openExternal).not.toHaveBeenCalled()
      expect(bridge.cancel).toHaveBeenCalledWith('listener-1')
      expect(rpc.mock.calls.some(call => call[2].endsWith('.cancel'))).toBe(true)
    }
  )

  it('uses a local backend-owned pinned loopback callback without relaying to the native listener', async () => {
    const { bridge, openExternal, rpc } = harness()
    const pinnedRedirectUri = 'http://localhost:8765/callback'
    setApiRequestConnection('local')
    rpc.mockImplementation(async (_connection, _profile, method) => {
      if (method.endsWith('.start')) {
        return {
          ...started,
          auth_url: `https://idp.example/authorize?state=expected&redirect_uri=${encodeURIComponent(pinnedRedirectUri)}`
        }
      }

      if (method.endsWith('.poll')) {
        return { ok: true, status: 'approved', tools }
      }

      return { ok: true }
    })

    await expect(completeMcpDesktopOAuth({ serverName: 'reports', sleep: async () => {} })).resolves.toMatchObject({
      status: 'approved',
      tools
    })

    expect(openExternal).toHaveBeenCalledOnce()
    expect(bridge.wait).not.toHaveBeenCalled()
    expect(bridge.cancel).toHaveBeenCalledWith('listener-1')
    expect(bridge.cancel.mock.invocationCallOrder[0]).toBeLessThan(openExternal.mock.invocationCallOrder[0])
  })

  it('opens no browser when the pinned sign-in is cancelled while the unused listener is released', async () => {
    const { bridge, openExternal, rpc } = harness()
    let cancelled = false
    setApiRequestConnection('local')
    setApiRequestProfile('origin-profile')
    bridge.cancel.mockImplementation(async () => {
      cancelled = true

      return true
    })
    rpc.mockImplementation(async (_connection, _profile, method) => {
      if (method.endsWith('.start')) {
        return { ...started, auth_url: 'https://idp.example/authorize?redirect_uri=http://localhost:8765/callback' }
      }

      return { ok: true }
    })

    const action = completeMcpDesktopOAuth({ serverName: 'reports', cancelled: () => cancelled })

    await expect(action).rejects.toBeInstanceOf(McpOAuthCancelled)
    expect(openExternal).not.toHaveBeenCalled()
    expect(rpc).toHaveBeenCalledWith(
      'local',
      'origin-profile',
      'mcp.servers.oauth.cancel',
      { name: 'reports', session_id: 'flow-1' },
      60_000
    )
  })

  it.each([
    ['remote-gateway', undefined],
    ['local', 'remote']
  ])(
    'names the backend-host login for a pinned callback on a %s connection whose profile routes %s',
    async (connectionId, profileMode) => {
      const { bridge, openExternal, rpc } = harness()
      const getConnectionConfig = vi.fn(async () => ({ mode: profileMode ?? 'local' }))
      Object.assign(window.hermesDesktop, { getConnectionConfig })
      setApiRequestConnection(connectionId)
      setApiRequestProfile('research')
      rpc.mockImplementation(async (_connection, _profile, method) => {
        if (method.endsWith('.start')) {
          return { ...started, auth_url: 'https://idp.example/authorize?redirect_uri=http://localhost:8765/callback' }
        }

        return { ok: true }
      })

      const action = completeMcpDesktopOAuth({ serverName: 'reports', sleep: async () => {} })

      await expect(action).rejects.toThrow('Run `hermes --profile research mcp login reports` on that machine')
      expect(openExternal).not.toHaveBeenCalled()
      expect(bridge.cancel).toHaveBeenCalledWith('listener-1')
      expect(rpc).toHaveBeenCalledWith(
        connectionId,
        'research',
        'mcp.servers.oauth.cancel',
        { name: 'reports', session_id: 'flow-1' },
        60_000
      )
    }
  )

  it('HADESK-136: reports browser-accurate copy in Webapp mode and keeps Desktop copy natively when mcpOauth is absent', async () => {
    Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: {} })
    setApiRequestConnection('remote-gateway')

    await expect(completeMcpDesktopOAuth({ serverName: 'reports', sleep: async () => {} })).rejects.toThrow(
      'Update Hermes Desktop to support MCP OAuth callbacks.'
    )

    document.documentElement.dataset.hermesDesktopHost = 'browser'

    try {
      await expect(completeMcpDesktopOAuth({ serverName: 'reports', sleep: async () => {} })).rejects.toThrow(
        'MCP sign-in from a browser on another device is not supported yet.'
      )
    } finally {
      delete document.documentElement.dataset.hermesDesktopHost
    }
  })
})
