import { EventEmitter } from 'node:events'

import { describe, expect, it, vi } from 'vitest'

import {
  applyProxyTokenChange,
  clearOauthSessionPartition,
  hasLiveProxySession,
  isAllowedProxyWebSocketUrl,
  isAppTopLevelWebSocketRequest,
  probeProxyJson,
  proxyCookieHeadersForRendererRequest,
  refreshProxyCookieMirror,
  updateProxyTokenInConfig,
  updateProxyTokenInRegistry,
  verifyProxyAuthentication,
  verifyProxyConnectionTestToken,
  withResolvedRendererWebContents
} from './proxy-auth'
import { cookiePathMatches, RemoteSessionCookieStore } from './remote-session-cookies'

interface FakeCookie {
  domain?: string
  hostOnly?: boolean
  name: string
  path?: string
  secure?: boolean
  value: string
}

function fakeSession(initial: FakeCookie[] = [], options: { clearStorageData?: boolean } = {}) {
  let cookies: FakeCookie[] = initial.map(cookie => ({ domain: 'gw.example', path: '/', ...cookie }))
  const removed: Array<{ name: string; url: string }> = []
  const cleared: unknown[] = []
  const getCalls: unknown[] = []
  const session: any = {
    cookies: {
      get: async (filter: any = {}) => {
        getCalls.push(filter)

        if (filter.url) {
          const url = new URL(filter.url)
          const host = url.hostname.toLowerCase()

          return cookies.filter(cookie => {
            const domain = String(cookie.domain || '').replace(/^\./, '').toLowerCase()
            const hostMatches = host === domain || host.endsWith(`.${domain}`)

            return hostMatches && cookiePathMatches(String(cookie.path || '/'), url.pathname)
          })
        }

        if (filter.domain) {
          return cookies.filter(cookie => String(cookie.domain || '').replace(/^\./, '') === filter.domain)
        }

        return [...cookies]
      },
      remove: async (url: string, name: string) => {
        removed.push({ name, url })
        cookies = cookies.filter(cookie => cookie.name !== name)
      }
    }
  }

  if (options.clearStorageData !== false) {
    session.clearStorageData = async (dataOptions?: unknown) => {
      cleared.push(dataOptions)
      cookies = []
    }
  }

  return {
    getState: () => ({ cleared, cookies, getCalls, removed }),
    session
  }
}

function fakeResponse(statusCode: number, headers: Record<string, string> = {}) {
  const response = Object.assign(new EventEmitter(), { headers, statusCode })

  queueMicrotask(() => {
    response.emit('data', Buffer.from(''))
    response.emit('end')
  })

  return response
}

function fakeNetRequest(handler: (request: any, options: any) => void) {
  return (options: any) => {
    const request: any = Object.assign(new EventEmitter(), {
      aborted: false,
      ended: false,
      headers: {} as Record<string, string>,
      abort() {
        this.aborted = true
      },
      end() {
        this.ended = true
        handler(this, options)
      },
      setHeader(name: string, value: string) {
        this.headers[name.toLowerCase()] = value
      }
    })

    return request
  }
}

function requestDetails(url: string, overrides: Record<string, unknown> = {}) {
  const frame = { parent: null, url: 'file:///app/index.html' }
  const webContents = { mainFrame: frame }

  return {
    frame,
    resourceType: 'webSocket',
    url,
    webContents,
    ...overrides
  } as any
}

const PROXY_REGISTRY = {
  connections: [{ authMode: 'proxy', id: 'gw', kind: 'remote', label: 'GW', url: 'https://gw.example' }],
  primary: 'local'
}
const EMPTY_CONFIG = { mode: 'local', profiles: {}, remote: {} }

function headersFor(details: any, options: { isAppUrl?: (url: string) => boolean; issued?: string[] } = {}) {
  const issued = new Set(options.issued || [])

  return proxyCookieHeadersForRendererRequest(details, {
    config: EMPTY_CONFIG,
    cookieHeaderForUrl: () => 'ProxySession=abc',
    headersForUrl: () => ({ 'X-Gateway': '1' }),
    isAppUrl: options.isAppUrl,
    isIssuedWsUrl: url => issued.has(url),
    registry: PROXY_REGISTRY
  })
}

describe('proxy Cookie injection for renderer requests', () => {
  const issuedUrl = 'wss://gw.example/api/ws?token=t'

  it('injects the Cookie only on a top-frame app WebSocket to an issued /api/ws URL', () => {
    expect(headersFor(requestDetails(issuedUrl), { issued: [issuedUrl] })).toEqual({
      Cookie: 'ProxySession=abc',
      'X-Gateway': '1'
    })
  })

  it('does not inject for a guessed /api/ws URL, a subframe artifact, or a non-WebSocket request', () => {
    const guessed = 'wss://gw.example/api/ws?token=guess'

    expect(headersFor(requestDetails(guessed), { issued: [issuedUrl] })).toEqual({ 'X-Gateway': '1' })

    const mainFrame = { parent: null, url: 'file:///app/index.html' }
    const artifactFrame = { parent: mainFrame, url: 'about:srcdoc' }

    expect(
      headersFor(
        requestDetails(issuedUrl, { frame: artifactFrame, webContents: { mainFrame } }),
        { issued: [issuedUrl] }
      )
    ).toEqual({ 'X-Gateway': '1' })

    expect(
      headersFor(requestDetails('https://gw.example/api/ws?token=t', { resourceType: 'xhr' }), {
        issued: [issuedUrl]
      })
    ).toEqual({ 'X-Gateway': '1' })
  })

  it('allows top-frame plugin and sibling gateway WebSocket paths under the gateway base path', () => {
    const registry = {
      connections: [{ authMode: 'proxy', id: 'gw', kind: 'remote', label: 'GW', url: 'https://gw.example/hermes' }],
      primary: 'local'
    }
    const paths = [
      '/api/plugins/kanban/events?profile=default',
      '/api/audio/speak-stream',
      '/api/audio/transcribe-stream',
      '/api/display/ws',
      '/api/host-terminal'
    ]

    for (const path of paths) {
      const result = proxyCookieHeadersForRendererRequest(
        requestDetails(`wss://gw.example/hermes${path}`),
        {
          config: EMPTY_CONFIG,
          cookieHeaderForUrl: () => 'ProxySession=abc',
          headersForUrl: () => ({}),
          isIssuedWsUrl: () => false,
          registry
        }
      )

      expect(result).toEqual({ Cookie: 'ProxySession=abc' })
    }

    expect(
      isAllowedProxyWebSocketUrl('wss://gw.example/api/plugins/kanban/events', {
        config: EMPTY_CONFIG,
        isIssuedWsUrl: () => false,
        registry
      })
    ).toBe(false)
  })

  it('requires an app-entry top-level frame and preserves an existing Cookie header', () => {
    const appUrl = (url: string) => url === 'file:///app/index.html'

    expect(headersFor(requestDetails(issuedUrl), { isAppUrl: appUrl, issued: [issuedUrl] }).Cookie).toBe(
      'ProxySession=abc'
    )

    const external = requestDetails(issuedUrl, {
      frame: { parent: null, url: 'https://other.example/' },
      webContents: { mainFrame: { parent: null, url: 'https://other.example/' } }
    })

    expect(headersFor(external, { isAppUrl: appUrl, issued: [issuedUrl] }).Cookie).toBeUndefined()

    const result = proxyCookieHeadersForRendererRequest(requestDetails(issuedUrl), {
      config: EMPTY_CONFIG,
      cookieHeaderForUrl: () => 'ProxySession=abc',
      headersForUrl: () => ({ Cookie: 'existing=1' }),
      isIssuedWsUrl: () => true,
      registry: PROXY_REGISTRY
    })

    expect(result).toEqual({ Cookie: 'existing=1' })
  })
})

describe('proxy cookie mirror and liveness', () => {
  it('replaces stale mirrored cookies with the jar state on refresh', async () => {
    const mirror = new RemoteSessionCookieStore()
    mirror.record('persist:hermes-remote-oauth', 'https://gw.example', '_oauth2_proxy_1=stale; Path=/')
    mirror.record('persist:hermes-remote-oauth', 'https://gw.example', 'old=gone; Path=/')

    const { session } = fakeSession([{ name: 'ProxySession', path: '/', value: 'fresh' }])

    await refreshProxyCookieMirror('https://gw.example', {}, {
      getSessionForUrl: () => session,
      log: vi.fn(),
      mirror,
      resolvePartitionForUrl: () => 'persist:hermes-remote-oauth'
    })

    expect(mirror.cookieHeaderFor('persist:hermes-remote-oauth', 'https://gw.example/api/ws')).toBe(
      'ProxySession=fresh'
    )
  })

  it('probes /api/health without following redirects and falls back to /api/status only on 404', async () => {
    const session = fakeSession().session
    const urls: string[] = []
    const request = fakeNetRequest((req, options) => {
      urls.push(options.url)

      if (options.url.endsWith('/api/health')) {
        req.emit('response', fakeResponse(404, { 'content-type': 'application/json' }))
      } else {
        req.emit('response', fakeResponse(200, { 'content-type': 'application/json' }))
      }
    })

    await expect(
      verifyProxyAuthentication('https://gw.example', session, 'persist:hermes-remote-oauth', {
        mirror: new RemoteSessionCookieStore(),
        request
      })
    ).resolves.toBe(true)
    expect(urls).toEqual(['https://gw.example/api/health', 'https://gw.example/api/status'])

    const unauthorizedUrls: string[] = []
    const unauthorized = fakeNetRequest((req, options) => {
      unauthorizedUrls.push(options.url)
      req.emit('response', fakeResponse(401, { 'content-type': 'application/json' }))
    })

    await expect(
      verifyProxyAuthentication('https://gw.example', session, 'persist:hermes-remote-oauth', {
        mirror: new RemoteSessionCookieStore(),
        request: unauthorized
      })
    ).resolves.toBe(false)
    expect(unauthorizedUrls).toEqual(['https://gw.example/api/health'])
  })

  it('treats a valid proxy cookie as signed in but a state-only cookie as signed out', async () => {
    const request = fakeNetRequest((req) => {
      if (String(req.headers.cookie || '').includes('ProxySession=ok')) {
        req.emit('response', fakeResponse(200, { 'content-type': 'application/json' }))
      } else {
        req.emit('redirect', 302)
      }
    })
    const depsFor = (session: any) => ({
      getSessionForUrl: () => session,
      mirror: new RemoteSessionCookieStore(),
      request,
      resolvePartitionForUrl: () => 'persist:hermes-remote-oauth'
    })
    const valid = fakeSession([{ name: 'ProxySession', value: 'ok' }]).session
    const stateOnly = fakeSession([{ name: 'oauth_state', value: 'csrf' }]).session

    await expect(hasLiveProxySession('https://gw.example', {}, depsFor(valid))).resolves.toBe(true)
    await expect(hasLiveProxySession('https://gw.example', {}, depsFor(stateOnly))).resolves.toBe(false)
  })

  it('requests manual redirects on the probe', async () => {
    const { session } = fakeSession()
    let seen: any = null
    const request = fakeNetRequest((req, options) => {
      seen = options
      req.emit('response', fakeResponse(401))
    })

    await probeProxyJson('https://gw.example/api/health', session, 'persist:hermes-remote-oauth', {
      mirror: new RemoteSessionCookieStore(),
      request
    })

    expect(seen).toMatchObject({
      method: 'GET',
      redirect: 'manual',
      session,
      useSessionCookies: true,
      url: 'https://gw.example/api/health'
    })
  })
})

describe('clearOauthSessionPartition', () => {
  it('wipes an entire connection-owned partition (including IdP cookies) and its mirror', async () => {
    const mirror = new RemoteSessionCookieStore()
    mirror.record('persist:conn-a', 'https://gw.example', 'ProxySession=1; Path=/')
    mirror.record('persist:conn-a', 'https://idp.example', 'idp_session=1; Path=/')

    const { session, getState } = fakeSession([
      { domain: 'gw.example', name: 'ProxySession', value: '1' },
      { domain: 'idp.example', name: 'idp_session', value: '1' }
    ])

    await expect(
      clearOauthSessionPartition({
        baseUrl: 'https://gw.example',
        mirror,
        partition: 'persist:conn-a',
        session
      })
    ).resolves.toBe(true)

    expect(getState().cleared).toEqual([undefined])
    expect(getState().cookies).toEqual([])
    expect(mirror.cookieHeaderFor('persist:conn-a', 'https://gw.example')).toBeNull()
    expect(mirror.cookieHeaderFor('persist:conn-a', 'https://idp.example')).toBeNull()
  })

  it('clears gateway host/path-scoped cookies in the shared legacy jar without touching other hosts or paths', async () => {
    const { session, getState } = fakeSession([
      { domain: 'gw.example.com', name: 'root', path: '/', value: '1' },
      { domain: 'gw.example.com', name: 'scoped', path: '/hermes/api', value: '1' },
      { domain: 'gw.example.com', name: 'otherPath', path: '/other', value: '1' },
      { domain: '.example.com', name: 'parent', path: '/', value: '1' },
      { domain: 'other.example.com', name: 'unrelated', path: '/', value: '1' }
    ])
    const mirror = new RemoteSessionCookieStore()
    mirror.record('persist:hermes-remote-oauth', 'https://gw.example.com/hermes', 'root=1; Path=/')

    await clearOauthSessionPartition({
      baseUrl: 'https://gw.example.com/hermes',
      mirror,
      partition: 'persist:hermes-remote-oauth',
      session
    })

    expect(getState().removed.map(item => item.name).sort()).toEqual(['parent', 'root', 'scoped'])
    expect(getState().cookies.map(cookie => cookie.name).sort()).toEqual(['otherPath', 'unrelated'])
    expect(mirror.cookieHeaderFor('persist:hermes-remote-oauth', 'https://gw.example.com/hermes')).toBeNull()
  })
})

describe('captured proxy token persistence', () => {
  it('updates/clears only the targeted proxy entry and preserves explicit token semantics', () => {
    const registry = {
      connections: [
        { authMode: 'proxy', id: 'proxy-a', kind: 'remote', label: 'A', token: { value: 'old' }, url: 'https://a.example' },
        { authMode: 'proxy', id: 'proxy-b', kind: 'remote', label: 'B', token: { value: 'other' }, url: 'https://a.example' },
        { authMode: 'token', id: 'tok', kind: 'remote', label: 'T', token: { value: 'tok' }, url: 'https://a.example' }
      ],
      primary: 'local'
    }
    const options = {
      baseUrl: 'https://a.example',
      connectionId: 'proxy-a',
      decrypt: (secret: any) => String(secret?.value || '').replace(/^enc:/, ''),
      encrypt: (token: string) => ({ value: `enc:${token}` }),
      token: 'new'
    }

    const updated = updateProxyTokenInRegistry(registry, options)

    expect(updated.changed.map(item => item.after.id)).toEqual(['proxy-a'])
    expect(updated.registry.connections[0].token).toEqual({ value: 'enc:new' })
    expect(updated.registry.connections[1].token).toEqual({ value: 'other' })

    const cleared = updateProxyTokenInRegistry(updated.registry, { ...options, token: null })

    expect(cleared.registry.connections[0].token).toBeUndefined()
    expect('token' in cleared.registry.connections[0]).toBe(false)

    const same = updateProxyTokenInRegistry(updated.registry, { ...options, token: 'new' })

    expect(same.changed).toEqual([])
    expect(same.registry).toBe(updated.registry)
  })

  it('updates matching global/profile proxy config blocks and leaves other URLs alone', () => {
    const config = {
      mode: 'remote',
      profiles: {
        other: { authMode: 'proxy', mode: 'remote', token: { value: 'b' }, url: 'https://b.example' },
        worker: { authMode: 'proxy', mode: 'remote', token: { value: 'old' }, url: 'https://a.example' }
      },
      remote: { authMode: 'proxy', token: { value: 'old' }, url: 'https://a.example' }
    }
    const options = {
      baseUrl: 'https://a.example',
      decrypt: (secret: any) => String(secret?.value || '').replace(/^enc:/, ''),
      encrypt: (token: string) => ({ value: `enc:${token}` }),
      token: 'new'
    }

    const updated = updateProxyTokenInConfig(config, options)

    expect(updated.changed).toEqual({ profiles: ['worker'], remote: true })
    expect(updated.config.remote.token).toEqual({ value: 'enc:new' })
    expect(updated.config.profiles.worker.token).toEqual({ value: 'enc:new' })
    expect(updated.config.profiles.other.token).toEqual({ value: 'b' })

    const cleared = updateProxyTokenInConfig(updated.config, { ...options, token: null })

    expect(cleared.changed).toEqual({ profiles: ['worker'], remote: true })
    expect(cleared.config.remote.token).toBeUndefined()
    expect(cleared.config.profiles.worker.token).toBeUndefined()
    expect(cleared.config.profiles.other.token).toEqual({ value: 'b' })
  })

  it('recycles only the changed registry connection and invalidates the corresponding config backend', async () => {
    const writeRegistry = vi.fn()
    const writeConfig = vi.fn()
    const recycleConnection = vi.fn()
    const stopPool = vi.fn()
    const invalidatePrimary = vi.fn()
    const deps = {
      connectionDialFieldsChanged: (before: any, after: any) => before.token !== after.token,
      decrypt: (secret: any) => String(secret?.value || '').replace(/^enc:/, ''),
      encrypt: (token: string) => ({ value: `enc:${token}` }),
      invalidatePrimary,
      isPrimaryProfile: (profile: string) => profile === 'default',
      log: vi.fn(),
      readConfig: () => ({
        mode: 'local',
        profiles: { worker: { authMode: 'proxy', mode: 'remote', token: { value: 'old' }, url: 'https://a.example' } },
        remote: {}
      }),
      readRegistry: () => ({
        connections: [
          { authMode: 'proxy', id: 'proxy-a', kind: 'remote', label: 'A', token: { value: 'old' }, url: 'https://a.example' },
          { authMode: 'proxy', id: 'proxy-b', kind: 'remote', label: 'B', token: { value: 'other' }, url: 'https://a.example' }
        ],
        primary: 'local'
      }),
      recycleConnection,
      stopPool,
      writeConfig,
      writeRegistry
    }

    await applyProxyTokenChange('https://a.example', 'new', 'proxy-a', deps)

    expect(writeRegistry).toHaveBeenCalledOnce()
    expect(recycleConnection).toHaveBeenCalledExactlyOnceWith('proxy-a')
    expect(stopPool).toHaveBeenCalledExactlyOnceWith('worker')
    expect(writeConfig).toHaveBeenCalledOnce()
    expect(invalidatePrimary).not.toHaveBeenCalled()
  })

  it('verifies a captured token against a gated endpoint and skips when absent', async () => {
    const fetchForBackend = vi.fn(async () => ({}))

    await verifyProxyConnectionTestToken(fetchForBackend, {
      baseUrl: 'https://gw.example',
      headers: { Cookie: 'ProxySession=1' },
      token: 'tok'
    })

    expect(fetchForBackend).toHaveBeenCalledExactlyOnceWith(
      { authMode: 'proxy', baseUrl: 'https://gw.example', headers: { Cookie: 'ProxySession=1' }, token: 'tok' },
      '/api/sessions?limit=1',
      { timeoutMs: 8_000 }
    )

    fetchForBackend.mockClear()

    await verifyProxyConnectionTestToken(fetchForBackend, { baseUrl: 'https://gw.example', token: null })
    expect(fetchForBackend).not.toHaveBeenCalled()
  })
})

describe('proxy-auth hardening', () => {
  it('resolves frame-less WebSocket details via webContents and initiatorOrigin', () => {
    const mainFrame = {
      frames: [],
      origin: 'https://gw.example',
      parent: null,
      url: 'file:///app/index.html'
    }
    const details = {
      frame: null,
      initiatorOrigin: 'https://gw.example',
      resourceType: 'webSocket',
      url: 'wss://gw.example/api/ws?token=t',
      webContentsId: 7
    }
    const resolved = withResolvedRendererWebContents(details, id =>
      id === 7 ? { id, isDestroyed: () => false, mainFrame } : null
    )
    const appUrl = (url: string) => url === 'file:///app/index.html'

    expect(resolved.webContents).toBeDefined()
    expect(isAppTopLevelWebSocketRequest(resolved, appUrl, () => true)).toBe(true)
    expect(
      proxyCookieHeadersForRendererRequest(resolved, {
        config: EMPTY_CONFIG,
        cookieHeaderForUrl: () => 'ProxySession=abc',
        headersForUrl: () => ({}),
        isAppUrl: appUrl,
        isIssuedWsUrl: url => url === details.url,
        registry: PROXY_REGISTRY
      })
    ).toEqual({ Cookie: 'ProxySession=abc' })
  })

  it('requires top-level frame identity when Electron supplies details.frame', () => {
    const appUrl = (url: string) => url === 'file:///app/index.html'
    const mainFrame: any = {
      frames: [],
      origin: 'file://',
      parent: null,
      url: 'file:///app/index.html'
    }
    mainFrame.top = mainFrame
    const webContents = { id: 7, isDestroyed: () => false, mainFrame }
    const details = {
      frame: mainFrame,
      initiatorOrigin: 'file://',
      resourceType: 'webSocket',
      url: 'wss://gw.example/api/ws?token=t',
      webContents,
      webContentsId: 7
    }

    expect(isAppTopLevelWebSocketRequest(details, appUrl, () => false)).toBe(true)

    const childFrame = { parent: mainFrame, top: mainFrame, url: 'about:srcdoc' }

    expect(
      isAppTopLevelWebSocketRequest({ ...details, frame: childFrame }, appUrl, () => false)
    ).toBe(false)
    expect(
      isAppTopLevelWebSocketRequest(
        { ...details, webContents: { ...webContents, mainFrame: { ...mainFrame, url: 'file:///other.html' } } },
        appUrl,
        () => false
      )
    ).toBe(false)
  })

  it('frame-less artifact/subframe and unresolved webContents stay fail-closed', () => {
    const issuedUrl = 'wss://gw.example/api/ws?token=t'
    const appUrl = (url: string) => url === 'file:///app/index.html'
    const artifactMainFrame = {
      frames: [{ url: 'about:srcdoc' }],
      origin: 'https://gw.example',
      parent: null,
      url: 'file:///app/index.html'
    }
    const artifact = withResolvedRendererWebContents(
      {
        frame: null,
        initiatorOrigin: 'null',
        resourceType: 'webSocket',
        url: issuedUrl,
        webContentsId: 7
      },
      () => ({ id: 7, isDestroyed: () => false, mainFrame: artifactMainFrame })
    )

    expect(isAppTopLevelWebSocketRequest(artifact, appUrl, () => true)).toBe(false)
    expect(
      isAppTopLevelWebSocketRequest(
        { frame: null, resourceType: 'webSocket', url: issuedUrl },
        appUrl,
        () => true
      )
    ).toBe(false)
  })

  it('does not read lazy config/registry for non-WebSocket or subframe requests', () => {
    const config = vi.fn(() => EMPTY_CONFIG)
    const registry = vi.fn(() => PROXY_REGISTRY)
    const rest = proxyCookieHeadersForRendererRequest(
      requestDetails('https://gw.example/api/sessions', { resourceType: 'xhr' }),
      {
        config,
        cookieHeaderForUrl: () => 'ProxySession=abc',
        headersForUrl: () => ({}),
        isIssuedWsUrl: () => false,
        registry
      }
    )

    expect(rest).toEqual({})
    expect(config).not.toHaveBeenCalled()
    expect(registry).not.toHaveBeenCalled()

    const mainFrame = { parent: null, url: 'file:///app/index.html' }
    const subframe = requestDetails('wss://gw.example/api/ws?token=t', {
      frame: { parent: mainFrame, url: 'about:srcdoc' },
      webContents: { mainFrame }
    })

    proxyCookieHeadersForRendererRequest(subframe, {
      config,
      cookieHeaderForUrl: () => 'ProxySession=abc',
      headersForUrl: () => ({}),
      isIssuedWsUrl: () => true,
      registry
    })
    expect(config).not.toHaveBeenCalled()
    expect(registry).not.toHaveBeenCalled()
  })

  it('legacy sign-out preserves host-only cookies on a parent domain', async () => {
    const { session, getState } = fakeSession([
      { domain: 'example.com', hostOnly: true, name: 'hostOnlyParent', value: '1' },
      { domain: '.example.com', hostOnly: true, name: 'hostOnlyDotParent', value: '1' },
      { domain: 'example.com', hostOnly: false, name: 'domainFlagParent', value: '1' },
      { domain: '.example.com', name: 'domainDotParent', value: '1' },
      { domain: 'gw.example.com', hostOnly: true, name: 'exactHost', value: '1' }
    ])
    const mirror = new RemoteSessionCookieStore()

    await clearOauthSessionPartition({
      baseUrl: 'https://gw.example.com/hermes',
      mirror,
      partition: 'persist:hermes-remote-oauth',
      session
    })

    expect(getState().removed.map(item => item.name).sort()).toEqual([
      'domainDotParent',
      'domainFlagParent',
      'exactHost'
    ])
    expect(getState().cookies.map(cookie => cookie.name).sort()).toEqual(['hostOnlyDotParent', 'hostOnlyParent'])
  })

  it('clears the whole jar for an empty or invalid base URL', async () => {
    for (const baseUrl of ['', 'not a url']) {
      const { session, getState } = fakeSession([
        { domain: 'a.example', name: 'a', value: '1' },
        { domain: 'b.example', name: 'b', value: '1' }
      ])
      const mirror = new RemoteSessionCookieStore()
      mirror.record('persist:hermes-remote-oauth', 'https://a.example', 'a=1; Path=/')
      mirror.record('persist:hermes-remote-oauth', 'https://b.example', 'b=1; Path=/')

      await expect(
        clearOauthSessionPartition({
          baseUrl,
          mirror,
          partition: 'persist:hermes-remote-oauth',
          session
        })
      ).resolves.toBe(true)

      expect(getState().cookies).toEqual([])
      expect(mirror.cookieHeaderFor('persist:hermes-remote-oauth', 'https://a.example')).toBeNull()
      expect(mirror.cookieHeaderFor('persist:hermes-remote-oauth', 'https://b.example')).toBeNull()
    }

    const privateNoClear = fakeSession([{ domain: 'idp.example', name: 'idp', value: '1' }], {
      clearStorageData: false
    })

    await expect(
      clearOauthSessionPartition({
        baseUrl: '',
        mirror: new RemoteSessionCookieStore(),
        partition: 'persist:conn-a',
        session: privateNoClear.session
      })
    ).resolves.toBe(true)
    expect(privateNoClear.getState().cookies).toEqual([])
  })

  it('clears a saved proxy token when a fresh login reports no token', async () => {
    const writeRegistry = vi.fn()
    const writeConfig = vi.fn()
    const recycleConnection = vi.fn()
    const invalidatePrimary = vi.fn()
    const deps = {
      connectionDialFieldsChanged: (before: any, after: any) => before.token !== after.token,
      decrypt: (secret: any) => String(secret?.value || ''),
      encrypt: (token: string) => ({ value: token }),
      invalidatePrimary,
      isPrimaryProfile: () => false,
      log: vi.fn(),
      readConfig: () => ({
        mode: 'remote',
        profiles: {},
        remote: { authMode: 'proxy', token: { value: 'old' }, url: 'https://a.example' }
      }),
      readRegistry: () => ({
        connections: [
          { authMode: 'proxy', id: 'proxy-a', kind: 'remote', label: 'A', token: { value: 'old' }, url: 'https://a.example' }
        ],
        primary: 'local'
      }),
      recycleConnection,
      stopPool: vi.fn(),
      writeConfig,
      writeRegistry
    }

    await applyProxyTokenChange('https://a.example', null, 'proxy-a', deps)

    expect(writeRegistry).toHaveBeenCalledOnce()
    expect(writeRegistry.mock.calls[0][0].connections[0].token).toBeUndefined()
    expect(recycleConnection).toHaveBeenCalledExactlyOnceWith('proxy-a')
    expect(writeConfig).toHaveBeenCalledOnce()
    expect(writeConfig.mock.calls[0][0].remote.token).toBeUndefined()
    expect(invalidatePrimary).toHaveBeenCalledOnce()
  })
})
