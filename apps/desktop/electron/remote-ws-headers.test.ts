import { describe, expect, it, vi } from 'vitest'

import { createLocalGatewayDials } from './local-gateway'
import {
  applyRemoteRequestHeaders,
  attachRemoteRequestHeaderListener,
  collectRemoteHeaderSources,
  createRegistryGatewayWsUrlHandler,
  createRemoteWsHeaderStore,
  oauthLoginLoadUrlOptions,
  refuseAutomaticDialWhileAsleep,
  type RegistryGatewayWsConnection,
  resolveRemoteRequestHeaders
} from './remote-ws-headers'

it('refuses only an automatic dial of a Cloud machine the listing does not confirm awake', async () => {
  const rows = [{ id: 'owl' }, { id: 'box' }]
  const asleep = vi.fn(async (row: { id: string }) => row.id === 'owl')

  // The store's redial after the local gateway restarted: no probe or ws-ticket reaches the machine.
  await expect(refuseAutomaticDialWhileAsleep({ connectionId: 'owl', wake: false }, rows, asleep)).rejects.toThrow(/asleep/)
  // The user's open, an awake row, and callers that name no intent dial as before.
  await expect(refuseAutomaticDialWhileAsleep({ connectionId: 'owl', wake: true }, rows, asleep)).resolves.toBeUndefined()
  await expect(refuseAutomaticDialWhileAsleep({ connectionId: 'box', wake: false }, rows, asleep)).resolves.toBeUndefined()
  await expect(refuseAutomaticDialWhileAsleep({ connectionId: 'owl' }, rows, asleep)).resolves.toBeUndefined()
})

const accessHeaders = {
  'CF-Access-Client-Id': 'client-id',
  'CF-Access-Client-Secret': 'client-secret'
}

type ListenerArgs = Parameters<typeof attachRemoteRequestHeaderListener>

function intercept(lookup: ListenerArgs[1], dial?: ListenerArgs[2]) {
  const webRequest = { onBeforeSendHeaders: vi.fn(), onCompleted: vi.fn(), onErrorOccurred: vi.fn() }
  attachRemoteRequestHeaderListener({ webRequest }, lookup, dial)

  return {
    cancel: (id: number) => webRequest.onErrorOccurred.mock.calls[0][0]({ id }),
    send(id: number, url: string, requestHeaders: Record<string, string> = {}) {
      const details = { id, url, requestHeaders, resourceType: 'webSocket', webContentsId: 42 }

      return new Promise(resolve => webRequest.onBeforeSendHeaders.mock.calls[0][0](details, resolve))
    }
  }
}

describe('request headers during asynchronous route checks', () => {
  const start = 'https://gateway.example/login'
  const redirect = 'https://identity.example/callback'

  it('strips the previous hop on a delayed redirect and cancels a failed lookup', async () => {
    const waiting = Promise.withResolvers<Record<string, string>>()
    const lookup = vi.fn().mockResolvedValueOnce(accessHeaders).mockReturnValueOnce(waiting.promise)
    const { send } = intercept(lookup)

    await send(1, start)
    const next = send(1, redirect, { ...accessHeaders, Cookie: 'idp' })
    waiting.resolve({})
    expect(await next).toEqual({ requestHeaders: { Cookie: 'idp' } })

    lookup.mockResolvedValueOnce(accessHeaders).mockRejectedValueOnce(new Error('storage unavailable'))
    await send(2, start)
    expect(await send(2, redirect, accessHeaders)).toEqual({ cancel: true })
  })

  it('a canceled lookup cannot repopulate tracking for a reused request id', async () => {
    const waiting = Promise.withResolvers<Record<string, string>>()
    const lookup = vi.fn().mockReturnValueOnce(waiting.promise).mockResolvedValueOnce({ 'X-New': 'new' })
    const { send, cancel } = intercept(lookup)
    const old = send(1, start)
    cancel(1)
    expect(await send(1, start)).toEqual({ requestHeaders: { 'X-New': 'new' } })
    waiting.resolve({ 'X-Previous': 'old' })
    expect(await old).toEqual({ cancel: true })

    lookup.mockResolvedValueOnce({})
    expect(await send(1, redirect, { 'x-new': 'new', 'X-Previous': 'unrelated' })).toEqual({
      requestHeaders: { 'X-Previous': 'unrelated' }
    })
  })

  it('skips file lookup for local assets and one-use native dials on the default session', async () => {
    const dials = createLocalGatewayDials()
    const url = dials.preparePlugin('http://127.0.0.1:9120', '/api/plugins/test/socket', 'single-use', 42)
    const lookup = vi.fn().mockResolvedValue({})
    const oauth = intercept(lookup)
    const native = intercept(lookup, dials.headers)

    expect(await oauth.send(1, url)).toEqual({})
    lookup.mockClear()
    expect(await native.send(2, url, { Origin: 'app://hermes' })).toEqual({
      requestHeaders: { 'X-Hermes-Gateway-Ticket': 'single-use' }
    })
    expect(await native.send(3, 'file:///app/script.js')).toEqual({})
    expect(lookup).not.toHaveBeenCalled()
    expect(await native.send(4, url)).toEqual({})
    expect(lookup).toHaveBeenCalledOnce()
  })
})

function createHarness(connection: RegistryGatewayWsConnection) {
  const store = createRemoteWsHeaderStore()
  const ensureBackend = vi.fn(async () => connection)
  const mintTicket = vi.fn(async () => 'fresh-ticket')

  const handler = createRegistryGatewayWsUrlHandler({
    ensureBackend,
    mintTicket,
    buildTicketUrl: baseUrl => `${baseUrl.replace(/^https:/, 'wss:')}/api/ws?region=us&ticket=fresh-ticket&profile=old`,
    rememberHeaders: store.remember
  })

  return { ensureBackend, handler, mintTicket, store }
}

function expectRequestHeaders(
  store: ReturnType<typeof createRemoteWsHeaderStore>,
  url: string,
  expected: Record<string, string> | undefined
) {
  const callback = vi.fn()

  applyRemoteRequestHeaders({ url, requestHeaders: { Origin: 'app://hermes' } }, callback, store.headersFor, new Map())

  expect(callback).toHaveBeenCalledOnce()
  expect(callback).toHaveBeenCalledWith(expected ? { requestHeaders: { Origin: 'app://hermes', ...expected } } : {})
}

function expectNoHeadersForNearbyUrls(store: ReturnType<typeof createRemoteWsHeaderStore>, exactUrl: string) {
  const exact = new URL(exactUrl)
  const unscoped = new URL(exact)
  unscoped.searchParams.delete('profile')
  const sibling = new URL(exact)
  sibling.pathname = '/api/ws/sibling'
  const otherProfile = new URL(exact)
  otherProfile.searchParams.set('profile', 'analysis')
  const otherCredential = new URL(exact)

  if (otherCredential.searchParams.has('ticket')) {
    otherCredential.searchParams.set('ticket', 'other-ticket')
  } else {
    otherCredential.searchParams.set('token', 'other-token')
  }

  const reordered = new URL(exact)
  const entries = [...reordered.searchParams.entries()].reverse()
  reordered.search = ''

  for (const [name, value] of entries) {
    reordered.searchParams.append(name, value)
  }

  for (const url of [unscoped, sibling, otherProfile, otherCredential, reordered]) {
    expect(store.headersFor(url.toString())).toEqual({})
    expectRequestHeaders(store, url.toString(), undefined)
  }
}

describe('registry gateway WebSocket headers', () => {
  it('clears the exact headers when the same token URL is redialed without them', async () => {
    const connection: RegistryGatewayWsConnection = {
      authMode: 'token',
      baseUrl: 'https://gateway.example',
      wsUrl: 'wss://gateway.example/api/ws?token=example',
      headers: accessHeaders,
      profile: 'research',
      sharedRemote: true
    }
    const { ensureBackend, handler, store } = createHarness(connection)
    const payload = { connectionId: 'remote-one', profile: 'research' }
    const url = await handler(payload)
    expectRequestHeaders(store, url, accessHeaders)

    ensureBackend.mockResolvedValueOnce({ ...connection, headers: {} })
    expect(await handler(payload)).toBe(url)
    expectRequestHeaders(store, url, undefined)

    expect(await handler(payload)).toBe(url)
    expectRequestHeaders(store, url, accessHeaders)
  })

  it('evicts the least recently accessed exact URL', () => {
    const store = createRemoteWsHeaderStore(2)
    const firstUrl = 'wss://gateway.example/api/ws?token=first&profile=research'
    const secondUrl = 'wss://gateway.example/api/ws?token=second&profile=research'
    const thirdUrl = 'wss://gateway.example/api/ws?token=third&profile=research'

    store.remember(firstUrl, accessHeaders)
    store.remember(secondUrl, accessHeaders)
    expect(store.headersFor('wss://gateway.example/api/ws?token=missing&profile=research')).toEqual({})
    expect(store.headersFor(firstUrl)).toEqual(accessHeaders)

    store.remember(thirdUrl, accessHeaders)

    expect(store.headersFor(firstUrl)).toEqual(accessHeaders)
    expect(store.headersFor(secondUrl)).toEqual({})
    expect(store.headersFor(thirdUrl)).toEqual(accessHeaders)
  })

  it('updates headers without changing insertion recency', () => {
    const store = createRemoteWsHeaderStore(2)
    const firstUrl = 'wss://gateway.example/api/ws?token=first'
    const secondUrl = 'wss://gateway.example/api/ws?token=second'
    const thirdUrl = 'wss://gateway.example/api/ws?token=third'

    store.remember(firstUrl, { 'CF-Access-Client-Id': 'old-client-id' })
    store.remember(secondUrl, accessHeaders)
    store.remember(firstUrl, { 'CF-Access-Client-Id': 'updated-client-id' })
    store.remember(thirdUrl, accessHeaders)

    expect(store.headersFor(firstUrl)).toEqual({})
    expect(store.headersFor(secondUrl)).toEqual(accessHeaders)
    expect(store.headersFor(thirdUrl)).toEqual(accessHeaders)
  })

  it('token path binds headers to the exact profile scoped URL', async () => {
    const { ensureBackend, handler, mintTicket, store } = createHarness({
      authMode: 'token',
      baseUrl: 'https://gateway.example',
      wsUrl: 'wss://gateway.example/api/ws?token=secret&trace=one&profile=old',
      headers: accessHeaders,
      profile: 'research',
      sharedRemote: true
    })

    const result = await handler({ connectionId: 'remote-one', profile: 'research' })
    const expectedUrl = 'wss://gateway.example/api/ws?token=secret&trace=one&profile=research'

    expect(result).toBe(expectedUrl)
    expect(ensureBackend).toHaveBeenCalledWith('remote-one', 'research')
    expect(mintTicket).not.toHaveBeenCalled()
    expect(store.headersFor(result)).toEqual(accessHeaders)
    expectRequestHeaders(store, result, accessHeaders)
    expectNoHeadersForNearbyUrls(store, result)
  })

  it('OAuth path binds headers to the exact fresh profile scoped URL', async () => {
    const { handler, mintTicket, store } = createHarness({
      authMode: 'oauth',
      baseUrl: 'https://gateway.example',
      wsUrl: 'wss://gateway.example/api/ws?ticket=stale',
      headers: accessHeaders,
      profile: 'research',
      sharedRemote: true
    })

    const result = await handler({ connectionId: 'cloud-one', profile: 'research' })
    const expectedUrl = 'wss://gateway.example/api/ws?region=us&ticket=fresh-ticket&profile=research'

    expect(result).toBe(expectedUrl)
    expect(mintTicket).toHaveBeenCalledOnce()
    expect(mintTicket).toHaveBeenCalledWith('https://gateway.example', accessHeaders, false)
    // The user's own open of a Cloud machine asks its mint to wait out the cold start.
    await handler({ connectionId: 'cloud-one', profile: 'research', wake: true })
    expect(mintTicket).toHaveBeenLastCalledWith('https://gateway.example', accessHeaders, true)
    expect(store.headersFor(result)).toEqual(accessHeaders)
    expectRequestHeaders(store, result, accessHeaders)
    expectNoHeadersForNearbyUrls(store, result)
  })

  it('sharedRemote false preserves the original URL and exact header behavior', async () => {
    const { handler, store } = createHarness({
      authMode: 'token',
      baseUrl: 'https://gateway.example',
      wsUrl: 'wss://gateway.example/api/ws?trace=one&token=secret',
      headers: accessHeaders,
      profile: 'research',
      sharedRemote: false
    })

    const result = await handler({ connectionId: 'remote-one', profile: 'research' })

    expect(result).toBe('wss://gateway.example/api/ws?trace=one&token=secret')
    expect(store.headersFor(result)).toEqual(accessHeaders)
    expectRequestHeaders(store, result, accessHeaders)
    expect(store.headersFor('wss://gateway.example/api/ws?token=secret&trace=one')).toEqual({})
  })
})

describe('OAuth login and registry extra headers', () => {
  it('applies Connections extra headers to /login, not only an exact WebSocket URL', () => {
    const sources = collectRemoteHeaderSources({
      connections: [{ kind: 'local' }, { kind: 'remote', url: 'https://gateway.example', headers: accessHeaders }],
      v1Remote: { url: 'https://other.example', headers: { 'CF-Access-Client-Id': 'v1-only' } }
    })

    expect(resolveRemoteRequestHeaders('https://gateway.example/login', { sources })).toEqual(accessHeaders)
    expect(resolveRemoteRequestHeaders('https://gateway.example/api/status', { sources })).toEqual(accessHeaders)
    expect(oauthLoginLoadUrlOptions(accessHeaders)).toEqual({
      extraHeaders: 'CF-Access-Client-Id: client-id\nCF-Access-Client-Secret: client-secret'
    })
    expect(resolveRemoteRequestHeaders('https://other.example/login', { sources })).toEqual({
      'CF-Access-Client-Id': 'v1-only'
    })
  })

  it('keeps configured headers inside their gateway path and strips them from redirects outside it', () => {
    const listeners: Array<(details: unknown, callback: (res: unknown) => void) => void> = []
    let completed = details => details

    const oauthSession = {
      webRequest: {
        onBeforeSendHeaders: listener => {
          listeners.push(listener)
        },
        onCompleted: listener => {
          completed = listener
        }
      }
    }

    const scopedHeaders = { ...accessHeaders, 'X-Api-Key': 'configured-secret' }

    const sources = collectRemoteHeaderSources({
      connections: [{ kind: 'remote', url: 'https://gateway.example/hermes', headers: scopedHeaders }]
    })

    attachRemoteRequestHeaderListener(oauthSession, url => resolveRemoteRequestHeaders(url, { sources }))

    const initial = vi.fn()
    listeners[0](
      { id: 1, url: 'https://gateway.example/hermes/login', requestHeaders: { Origin: 'app://hermes' } },
      initial
    )
    expect(initial).toHaveBeenCalledWith({
      requestHeaders: { Origin: 'app://hermes', ...scopedHeaders }
    })

    const sameScope = vi.fn()
    listeners[0](
      {
        id: 1,
        url: 'https://gateway.example/hermes/ready',
        requestHeaders: { Origin: 'app://hermes', Cookie: 'session=live', ...scopedHeaders }
      },
      sameScope
    )
    expect(sameScope).toHaveBeenCalledWith({
      requestHeaders: { Origin: 'app://hermes', Cookie: 'session=live', ...scopedHeaders }
    })

    for (const [id, redirectUrl] of [
      [2, 'https://gateway.example/login'],
      [3, 'https://identity.example/callback']
    ] as const) {
      listeners[0]({ id, url: 'https://gateway.example/hermes/start', requestHeaders: {} }, vi.fn())

      const redirected = vi.fn()
      listeners[0](
        {
          id,
          url: redirectUrl,
          requestHeaders: {
            Origin: 'app://hermes',
            Cookie: 'idp-session=live',
            'x-api-key': scopedHeaders['X-Api-Key'],
            'cf-access-client-id': scopedHeaders['CF-Access-Client-Id'],
            'CF-Access-Client-Secret': scopedHeaders['CF-Access-Client-Secret']
          }
        },
        redirected
      )
      expect(redirected).toHaveBeenCalledWith({
        requestHeaders: { Origin: 'app://hermes', Cookie: 'idp-session=live' }
      })
    }

    // Stripping is keyed on the request we injected into, not on header
    // values: an unrelated request carrying the same name — even the same
    // value — passes through untouched.
    completed({ id: 1 })

    for (const [id, value] of [
      [4, 'identity-provider-key'],
      [4, scopedHeaders['X-Api-Key']],
      [1, scopedHeaders['X-Api-Key']]
    ] as const) {
      const unrelated = vi.fn()
      listeners[0]({ id, url: 'https://identity.example/token', requestHeaders: { 'X-Api-Key': value } }, unrelated)
      expect(unrelated).toHaveBeenCalledWith({})
    }
  })
})
