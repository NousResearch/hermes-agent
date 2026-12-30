// @vitest-environment jsdom
import { JsonRpcGatewayError } from '@hermes/shared'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { type ConnectionRequest, type ConnectionTarget, setConnectionRequest } from '@/store/connection-request'
import { requestGatewayForAgent } from '@/store/gateway'

import { signInFromCard } from './mcp-card-sign-in'
import { McpOAuthCancelled } from './mcp-dashboard-oauth'
import { completeMcpOAuth } from './mcp-oauth-host'
import type { BrowserHostGlobals } from './platform'

vi.mock('@/store/gateway', async original => ({
  ...(await original<Record<string, unknown>>()),
  requestGatewayForAgent: vi.fn()
}))

const defaultCallback = 'https://chat.example.com/api/mcp/oauth/callback/reports'
const defaultAuthUrl = `https://idp.example/authorize?state=s1&redirect_uri=${encodeURIComponent(defaultCallback)}`
const tools = [{ name: 'list_reports', description: 'List reports' }]

const originalLocation = window.location

function setBrowserLocation(url: string, basePath = '') {
  const parsed = new URL(url)

  Object.defineProperty(window, 'location', {
    configurable: true,
    value: {
      hash: parsed.hash,
      host: parsed.host,
      hostname: parsed.hostname,
      href: parsed.href,
      origin: parsed.origin,
      pathname: parsed.pathname,
      port: parsed.port,
      protocol: parsed.protocol,
      search: parsed.search
    }
  })
  ;(window as Window & BrowserHostGlobals).__HERMES_BASE_PATH__ = basePath
}

interface HarnessOptions {
  authorizationUrl?: string
  connections?: { id: string; kind: 'cloud' | 'local' | 'remote' | 'ssh'; label: string; url?: string }[]
  listConnections?: () => Promise<unknown>
  serverName?: string
  statuses?: string[]
}

function harness({
  authorizationUrl = defaultAuthUrl,
  connections,
  listConnections,
  serverName = 'reports',
  statuses = ['authorization_required', 'approved']
}: HarnessOptions = {}) {
  const popup = { closed: false, close: vi.fn(), location: { href: '' }, opener: {} as unknown }
  const open = vi.spyOn(window, 'open').mockReturnValue(popup as unknown as Window)
  const openExternal = vi.fn(async () => {})
  const expectedStartPath = `/api/mcp/servers/${encodeURIComponent(serverName)}/auth`
  let polls = 0

  const api = vi.fn(async (request: { connectionId?: string; method?: string; path: string; profile?: string }) => {
    if (request.path === expectedStartPath && request.method === 'POST') {
      return {
        authorization_url: authorizationUrl,
        error: null,
        flow_id: 'f1',
        server_name: serverName,
        status: 'authorization_required'
      }
    }

    if (request.path === '/api/mcp/oauth/flows/f1' && request.method === 'DELETE') {
      return { ok: true }
    }

    if (request.path === '/api/mcp/oauth/flows/f1') {
      const status = statuses[Math.min(polls++, statuses.length - 1)]

      return {
        authorization_url: authorizationUrl,
        error: status === 'error' ? 'denied' : null,
        flow_id: 'f1',
        server_name: serverName,
        status,
        tools
      }
    }

    throw new Error(`unexpected ${request.method ?? 'GET'} ${request.path}`)
  })

  const bridge: Record<string, unknown> = { api, openExternal }

  if (listConnections) {
    bridge.connections = { list: vi.fn(listConnections) }
  } else if (connections) {
    bridge.connections = {
      list: vi.fn(async () => ({ connections, primary: 'local', secureTokenStorage: true, version: 2 }))
    }
  }

  Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: bridge })

  return { api, open, openExternal, popup }
}

beforeEach(() => {
  document.documentElement.dataset.hermesDesktopHost = 'browser'
  setBrowserLocation('https://chat.example.com/')
})

afterEach(() => {
  delete document.documentElement.dataset.hermesDesktopHost
  delete (window as Window & BrowserHostGlobals).__HERMES_BASE_PATH__
  Object.defineProperty(window, 'location', { configurable: true, value: originalLocation })
  vi.restoreAllMocks()
  vi.resetAllMocks()
})

describe('browser-hosted MCP OAuth', () => {
  it('uses the gateway public callback flow, not a loopback listener', async () => {
    const { api, open, popup } = harness({ statuses: ['authorization_required', 'approved'] })

    const result = await completeMcpOAuth({ serverName: 'reports', profile: 'work', sleep: async () => {} })

    expect(result).toMatchObject({ status: 'approved', flow_id: 'f1', tools })
    expect(api).toHaveBeenCalledWith(
      expect.objectContaining({ path: '/api/mcp/servers/reports/auth', method: 'POST', profile: 'work' })
    )
    expect(open).toHaveBeenCalledWith('', '_blank')
    expect(popup.location.href).toBe(defaultAuthUrl)
    expect(popup.opener).toBeNull()
    expect(vi.mocked(requestGatewayForAgent)).not.toHaveBeenCalled()
    expect(api).not.toHaveBeenCalledWith(expect.objectContaining({ method: 'DELETE' }))
  })

  it('detaches popup.opener synchronously before the async auth start resolves', async () => {
    let openerDuringStart: unknown = 'unread'
    const popup = { closed: false, close: vi.fn(), location: { href: '' }, opener: { sensitive: true } as unknown }

    vi.spyOn(window, 'open').mockReturnValue(popup as unknown as Window)

    const api = vi.fn(async (request: { method?: string; path: string }) => {
      if (request.method === 'POST') {
        openerDuringStart = popup.opener

        return {
          authorization_url: defaultAuthUrl,
          error: null,
          flow_id: 'f1',
          server_name: 'reports',
          status: 'authorization_required'
        }
      }

      return {
        authorization_url: defaultAuthUrl,
        error: null,
        flow_id: 'f1',
        server_name: 'reports',
        status: 'approved',
        tools
      }
    })

    Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { api, openExternal: vi.fn() } })

    await completeMcpOAuth({ serverName: 'reports', sleep: async () => {} })

    expect(openerDuringStart).toBeNull()
  })

  it('accepts reverse-proxy path prefixes and Python-quoted special characters in server names', async () => {
    setBrowserLocation('https://chat.example.com/my%20hermes/settings', '/my%20hermes')
    const serverName = "org/my!server'(1)*"
    // Python's urllib.parse.quote(name, safe='') escapes `! ' ( ) * /`, whereas encodeURIComponent leaves `! ' ( ) *`.
    const pyQuoted = 'org%2Fmy%21server%27%281%29%2A'
    const callback = `https://chat.example.com/my%20hermes/api/mcp/oauth/callback/${pyQuoted}`
    const authUrl = `https://idp.example/authorize?state=s1&redirect_uri=${encodeURIComponent(callback)}`
    const { popup } = harness({ authorizationUrl: authUrl, serverName, statuses: ['approved'] })

    const result = await completeMcpOAuth({ serverName, sleep: async () => {} })

    expect(result.status).toBe('approved')
    expect(popup.location.href).toBe(authUrl)
  })

  it('rejects a reverse-proxy prefix mismatch before navigating the popup and cancels the server flow', async () => {
    setBrowserLocation('https://chat.example.com/hermes/', '/hermes')
    const wrongPrefixCallback = 'https://chat.example.com/api/mcp/oauth/callback/reports'
    const authUrl = `https://idp.example/authorize?state=s1&redirect_uri=${encodeURIComponent(wrongPrefixCallback)}`
    const { api, popup } = harness({ authorizationUrl: authUrl, statuses: ['approved'] })

    await expect(completeMcpOAuth({ serverName: 'reports', sleep: async () => {} })).rejects.toThrow(
      'unexpected OAuth callback URL'
    )
    expect(popup.location.href).toBe('')
    expect(popup.close).toHaveBeenCalled()
    expect(api).toHaveBeenCalledWith(expect.objectContaining({ method: 'DELETE', path: '/api/mcp/oauth/flows/f1' }))
  })

  it.each([
    ['javascript:alert(document.domain)', 'invalid authorization URL'],
    ['data:text/html,<script>alert(1)</script>', 'invalid authorization URL'],
    ['mailto:oauth@example.com', 'invalid authorization URL'],
    [
      `https://idp.example/authorize?redirect_uri=${encodeURIComponent('https://evil.example/api/mcp/oauth/callback/reports')}&redirect_uri=${encodeURIComponent(defaultCallback)}`,
      'valid callback URL'
    ]
  ])('refuses unsafe authorization URL %s before navigating the popup', async (badUrl, expectedMessage) => {
    const { api, openExternal, popup } = harness({ authorizationUrl: badUrl, statuses: ['approved'] })

    await expect(completeMcpOAuth({ serverName: 'reports', sleep: async () => {} })).rejects.toThrow(expectedMessage)
    expect(popup.location.href).toBe('')
    expect(openExternal).not.toHaveBeenCalled()
    expect(popup.close).toHaveBeenCalled()
    expect(api).toHaveBeenCalledWith(expect.objectContaining({ method: 'DELETE', path: '/api/mcp/oauth/flows/f1' }))
  })

  it('surfaces CLI guidance instead of opening a doomed tab for a pinned loopback callback from a remote browser', async () => {
    const pinnedAuthUrl = `https://idp.example/authorize?state=s1&redirect_uri=${encodeURIComponent('http://127.0.0.1:8765/callback')}`
    const { api, popup } = harness({ authorizationUrl: pinnedAuthUrl, statuses: ['approved'] })

    await expect(completeMcpOAuth({ serverName: 'reports', profile: 'work', sleep: async () => {} })).rejects.toThrow(
      'hermes --profile work mcp login reports'
    )
    expect(popup.location.href).toBe('')
    expect(popup.close).toHaveBeenCalled()
    expect(api).toHaveBeenCalledWith(
      expect.objectContaining({ method: 'DELETE', path: '/api/mcp/oauth/flows/f1', profile: 'work' })
    )
  })

  it('explains webapp.public_url when a remote browser receives a local gateway callback', async () => {
    const localGatewayCallback = 'http://127.0.0.1:9120/api/mcp/oauth/callback/reports'
    const authUrl = `https://idp.example/authorize?state=s1&redirect_uri=${encodeURIComponent(localGatewayCallback)}`
    const { api, popup } = harness({ authorizationUrl: authUrl, statuses: ['approved'] })

    await expect(completeMcpOAuth({ serverName: 'reports', sleep: async () => {} })).rejects.toThrow(
      'Set webapp.public_url to https://chat.example.com'
    )
    expect(popup.location.href).toBe('')
    expect(popup.close).toHaveBeenCalled()
    expect(api).toHaveBeenCalledWith(expect.objectContaining({ method: 'DELETE', path: '/api/mcp/oauth/flows/f1' }))
  })

  it('allows same-machine loopback callbacks and public_url callbacks when browsing on localhost', async () => {
    setBrowserLocation('http://127.0.0.1:9120/')
    const localCallback = 'http://127.0.0.1:9120/api/mcp/oauth/callback/reports'
    const localAuth = `https://idp.example/authorize?state=s1&redirect_uri=${encodeURIComponent(localCallback)}`
    const first = harness({ authorizationUrl: localAuth, statuses: ['approved'] })

    await expect(completeMcpOAuth({ serverName: 'reports', sleep: async () => {} })).resolves.toMatchObject({
      status: 'approved'
    })
    expect(first.popup.location.href).toBe(localAuth)

    const pinnedAuth = `https://idp.example/authorize?state=s2&redirect_uri=${encodeURIComponent('http://127.0.0.1:8765/callback')}`
    const second = harness({ authorizationUrl: pinnedAuth, statuses: ['approved'] })

    await expect(completeMcpOAuth({ serverName: 'reports', sleep: async () => {} })).resolves.toMatchObject({
      status: 'approved'
    })
    expect(second.popup.location.href).toBe(pinnedAuth)

    const publicFromLocalhost = harness({ authorizationUrl: defaultAuthUrl, statuses: ['approved'] })

    await expect(completeMcpOAuth({ serverName: 'reports', sleep: async () => {} })).resolves.toMatchObject({
      status: 'approved'
    })
    expect(publicFromLocalhost.popup.location.href).toBe(defaultAuthUrl)
  })

  it('preserves connectionId and validates Gateway B callback for a relayed saved connection', async () => {
    const remoteCallback = 'https://b.example.com/sub/api/mcp/oauth/callback/reports'
    const remoteAuthUrl = `https://idp.example/authorize?state=s1&redirect_uri=${encodeURIComponent(remoteCallback)}`
    const { api, popup } = harness({
      authorizationUrl: remoteAuthUrl,
      connections: [
        { id: 'local', kind: 'local', label: 'This Machine' },
        { id: 'cloud-b', kind: 'cloud', label: 'Cloud B', url: 'https://b.example.com/sub' }
      ],
      statuses: ['authorization_required', 'approved']
    })

    const result = await completeMcpOAuth({
      profile: { connectionId: 'cloud-b', profile: 'work' },
      serverName: 'reports',
      sleep: async () => {}
    })

    expect(result.status).toBe('approved')
    expect(popup.location.href).toBe(remoteAuthUrl)
    expect(api).toHaveBeenNthCalledWith(
      1,
      expect.objectContaining({
        connectionId: 'cloud-b',
        method: 'POST',
        path: '/api/mcp/servers/reports/auth',
        profile: 'work'
      })
    )
    expect(api).toHaveBeenNthCalledWith(
      2,
      expect.objectContaining({
        connectionId: 'cloud-b',
        path: '/api/mcp/oauth/flows/f1',
        profile: 'work'
      })
    )
  })

  it('rejects loopback and mismatched callbacks from a relayed saved connection and cancels on that gateway', async () => {
    // Even when the browser is on loopback talking to Gateway A, Gateway B's loopback is another machine.
    setBrowserLocation('http://127.0.0.1:9120/')
    const connections = [{ id: 'cloud-b', kind: 'cloud' as const, label: 'Cloud B', url: 'https://b.example.com' }]

    const remoteLoopbackAuth = `https://idp.example/authorize?state=s1&redirect_uri=${encodeURIComponent('http://127.0.0.1:9120/api/mcp/oauth/callback/reports')}`
    const first = harness({ authorizationUrl: remoteLoopbackAuth, connections, statuses: ['approved'] })

    await expect(
      completeMcpOAuth({
        profile: { connectionId: 'cloud-b', profile: 'work' },
        serverName: 'reports',
        sleep: async () => {}
      })
    ).rejects.toThrow('Cloud B')
    expect(first.popup.location.href).toBe('')
    expect(first.api).toHaveBeenCalledWith(
      expect.objectContaining({
        connectionId: 'cloud-b',
        method: 'DELETE',
        path: '/api/mcp/oauth/flows/f1',
        profile: 'work'
      })
    )

    const wrongOriginAuth = `https://idp.example/authorize?state=s2&redirect_uri=${encodeURIComponent('https://evil.example/api/mcp/oauth/callback/reports')}`
    const second = harness({ authorizationUrl: wrongOriginAuth, connections, statuses: ['approved'] })

    await expect(
      completeMcpOAuth({
        profile: { connectionId: 'cloud-b', profile: 'work' },
        serverName: 'reports',
        sleep: async () => {}
      })
    ).rejects.toThrow('unexpected OAuth callback URL')
    expect(second.popup.location.href).toBe('')
    expect(second.api).toHaveBeenCalledWith(
      expect.objectContaining({
        connectionId: 'cloud-b',
        method: 'DELETE',
        path: '/api/mcp/oauth/flows/f1',
        profile: 'work'
      })
    )
  })

  it('accepts a public callback for a relayed connection saved without a public URL', async () => {
    const publicCallback = 'https://b-public.example/api/mcp/oauth/callback/reports'
    const authUrl = `https://idp.example/authorize?state=s1&redirect_uri=${encodeURIComponent(publicCallback)}`
    const { popup } = harness({
      authorizationUrl: authUrl,
      connections: [{ id: 'ssh-b', kind: 'ssh', label: 'SSH B', url: 'http://127.0.0.1:9333' }],
      statuses: ['approved']
    })

    await expect(
      completeMcpOAuth({ profile: { connectionId: 'ssh-b' }, serverName: 'reports', sleep: async () => {} })
    ).resolves.toMatchObject({ status: 'approved' })
    expect(popup.location.href).toBe(authUrl)
  })

  it.each<[string, HarnessOptions]>([
    [
      'the saved-connection read fails',
      {
        listConnections: async () => {
          throw new Error('offline')
        }
      }
    ],
    [
      'the connection is missing from the list',
      { connections: [{ id: 'local', kind: 'local', label: 'This Machine' }] }
    ],
    ['this host has no saved-connection list', {}]
  ])('stops a relayed sign-in when %s instead of loosening the callback check', async (_case, options) => {
    const strayCallback = 'https://evil.example/api/mcp/oauth/callback/reports'
    const authUrl = `https://idp.example/authorize?state=s1&redirect_uri=${encodeURIComponent(strayCallback)}`
    const { api, openExternal, popup } = harness({ ...options, authorizationUrl: authUrl, statuses: ['approved'] })

    await expect(
      completeMcpOAuth({
        profile: { connectionId: 'cloud-b', profile: 'work' },
        serverName: 'reports',
        sleep: async () => {}
      })
    ).rejects.toThrow("Couldn't read saved connection cloud-b")
    expect(popup.location.href).toBe('')
    expect(openExternal).not.toHaveBeenCalled()
    expect(popup.close).toHaveBeenCalled()
    expect(api).toHaveBeenCalledWith(
      expect.objectContaining({ connectionId: 'cloud-b', method: 'DELETE', path: '/api/mcp/oauth/flows/f1' })
    )
  })

  it('surfaces a provider error and cancels the flow', async () => {
    const { api } = harness({ statuses: ['error'] })

    await expect(completeMcpOAuth({ serverName: 'reports', sleep: async () => {} })).rejects.toThrow('denied')
    expect(api).toHaveBeenCalledWith(expect.objectContaining({ path: '/api/mcp/oauth/flows/f1', method: 'DELETE' }))
  })

  it('cancels the server flow and closes the tab when the user cancels', async () => {
    const { api, popup } = harness({ statuses: ['authorization_required'] })
    let cancelled = false

    const action = completeMcpOAuth({
      serverName: 'reports',
      cancelled: () => cancelled,
      sleep: async () => {
        cancelled = true
      }
    })

    await expect(action).rejects.toBeInstanceOf(McpOAuthCancelled)
    expect(api).toHaveBeenCalledWith(expect.objectContaining({ path: '/api/mcp/oauth/flows/f1', method: 'DELETE' }))
    expect(popup.close).toHaveBeenCalled()
  })

  it('throws the cancel when the user cancels while the approving poll is pending', async () => {
    const { api } = harness({ statuses: ['approved'] })
    const polled = () =>
      api.mock.calls.some(([request]) => request.path === '/api/mcp/oauth/flows/f1' && !request.method)

    await expect(
      completeMcpOAuth({ serverName: 'reports', cancelled: polled, sleep: async () => {} })
    ).rejects.toBeInstanceOf(McpOAuthCancelled)
  })

  it('does not open the provider when the user cancels while the saved-connection read is pending', async () => {
    const remoteCallback = 'https://b.example.com/api/mcp/oauth/callback/reports'
    const authUrl = `https://idp.example/authorize?state=s1&redirect_uri=${encodeURIComponent(remoteCallback)}`
    const connections = [{ id: 'cloud-b', kind: 'cloud', label: 'Cloud B', url: 'https://b.example.com' }]
    let cancelled = false

    const { api, openExternal, popup } = harness({
      authorizationUrl: authUrl,
      listConnections: async () => {
        cancelled = true

        return { connections, primary: 'local', secureTokenStorage: true, version: 2 }
      },
      statuses: ['approved']
    })

    await expect(
      completeMcpOAuth({
        cancelled: () => cancelled,
        profile: { connectionId: 'cloud-b', profile: 'work' },
        serverName: 'reports',
        sleep: async () => {}
      })
    ).rejects.toBeInstanceOf(McpOAuthCancelled)
    expect(popup.location.href).toBe('')
    expect(openExternal).not.toHaveBeenCalled()
    expect(api).toHaveBeenCalledWith(
      expect.objectContaining({ connectionId: 'cloud-b', method: 'DELETE', path: '/api/mcp/oauth/flows/f1' })
    )
  })

  it('reports a blocked sign-in tab right away instead of starting a flow nothing can open', async () => {
    const { api, open, openExternal } = harness({ statuses: ['approved'] })
    open.mockReturnValue(null)

    await expect(completeMcpOAuth({ serverName: 'reports', sleep: async () => {} })).rejects.toThrow(
      'Allow pop-ups for this site'
    )
    expect(api).not.toHaveBeenCalled()
    expect(openExternal).not.toHaveBeenCalled()
  })

  it('treats a sign-in tab the user closed during startup as a cancel, not a reopen', async () => {
    const { api, openExternal, popup } = harness({ statuses: ['approved'] })

    api.mockImplementationOnce(async () => {
      popup.closed = true

      return {
        authorization_url: defaultAuthUrl,
        error: null,
        flow_id: 'f1',
        server_name: 'reports',
        status: 'authorization_required'
      }
    })

    await expect(completeMcpOAuth({ serverName: 'reports', sleep: async () => {} })).rejects.toBeInstanceOf(
      McpOAuthCancelled
    )
    expect(popup.location.href).toBe('')
    expect(openExternal).not.toHaveBeenCalled()
    expect(api).toHaveBeenCalledWith(expect.objectContaining({ method: 'DELETE', path: '/api/mcp/oauth/flows/f1' }))
  })

  describe('from a chat card', () => {
    const ownLink = `https://idp.example/authorize?state=s0&redirect_uri=${encodeURIComponent('http://127.0.0.1:9001/callback')}`

    const target: ConnectionTarget = {
      action: 'install',
      connectionId: '',
      connectUrl: ownLink,
      detail: '',
      discoveryError: null,
      instructions: null,
      kind: 'mcp',
      name: 'reports',
      requiredEnv: [],
      state: 'initiated',
      tools: []
    }

    const request: ConnectionRequest = {
      deadlineAt: 1_800_000_000,
      opId: 'op-1',
      seq: 1,
      sessionId: 's1',
      settled: false,
      settledBy: null,
      targets: [target],
      toolCallId: 'call-1'
    }

    const noAddress = () => {
      throw new JsonRpcGatewayError('no address', { code: 4002, data: { reason: 'NO_PUBLIC_ADDRESS' } })
    }

    function card(signIn: () => unknown) {
      const page = harness()
      setConnectionRequest(request)
      vi.mocked(requestGatewayForAgent).mockImplementation(async (_connection, _profile, method) =>
        method === 'connection.sign_in' ? signIn() : { ok: true, status: 'approved' }
      )

      return page
    }

    it("returns through the gateway's public address, with no address chosen by the page", async () => {
      const { api, popup } = card(() => ({ connect_url: defaultAuthUrl, flow_id: 'flow-1' }))

      await expect(signInFromCard({ connectionId: null, profile: 'work' }, request, target)).resolves.toBeNull()
      expect(popup.location.href).toBe(defaultAuthUrl)
      expect(vi.mocked(requestGatewayForAgent).mock.calls[0]).toEqual([
        null,
        'work',
        'connection.sign_in',
        { name: 'reports', op_id: 'op-1', owner: { session_id: 's1', type: 'session' } },
        60_000
      ])
      expect(api).not.toHaveBeenCalled()
    })

    it('says so when the gateway has no address this browser can return to', async () => {
      const { popup } = card(noAddress)

      await expect(signInFromCard({ connectionId: null, profile: 'work' }, request, target)).resolves.toContain(
        'webapp.public_url'
      )
      expect(popup.location.href).toBe('')
      expect(popup.close).toHaveBeenCalled()
    })

    // `localhost` is the gateway's own machine or one end of an SSH port forward: the page cannot tell.
    it("never opens the card's own link, which returns to a port this browser may not reach", async () => {
      setBrowserLocation('http://localhost:19120/')
      const { popup } = card(noAddress)

      await expect(signInFromCard({ connectionId: null, profile: 'work' }, request, target)).resolves.toContain(
        'webapp.public_url'
      )
      expect(popup.location.href).toBe('')
      expect(popup.close).toHaveBeenCalled()
    })

    it('opens the link that returns to the address this page is open at', async () => {
      setBrowserLocation('http://localhost:19120/')

      const forwarded = `https://idp.example/authorize?state=s1&redirect_uri=${encodeURIComponent('http://localhost:19120/api/mcp/oauth/callback/reports')}`
      const { popup } = card(() => ({ connect_url: forwarded, flow_id: 'flow-1' }))

      await expect(signInFromCard({ connectionId: null, profile: 'work' }, request, target)).resolves.toBeNull()
      expect(popup.location.href).toBe(forwarded)
    })
  })
})
