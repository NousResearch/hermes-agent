import { describe, expect, it, vi } from 'vitest'

import { createBackendJsonFetcher } from './backend-json-fetch'

function harness(overrides: Record<string, unknown> = {}) {
  const fetchJson = vi.fn(async () => ({ via: 'node' }))
  const fetchJsonViaOauthSession = vi.fn(async () => ({ via: 'cookie' }))
  const proxyCookieHeader = vi.fn(async () => 'ProxySession=abc; Path=/')

  const fetchForBackend = createBackendJsonFetcher({
    ensureNativeAccessToken: vi.fn(async () => null),
    fetchJson,
    fetchJsonViaOauthSession,
    proxyCookieHeader,
    ...overrides
  })

  return { fetchForBackend, fetchJson, fetchJsonViaOauthSession, proxyCookieHeader }
}

describe('createBackendJsonFetcher auth-proxy', () => {
  it('rides the cookie session with an optional session-token header and no redirect recovery', async () => {
    const { fetchForBackend, fetchJson, fetchJsonViaOauthSession } = harness()
    const descriptor = {
      authMode: 'proxy',
      baseUrl: 'https://gw.example',
      headers: { 'CF-Access-Client-Id': 'id' },
      token: 'webapp-token'
    }

    await expect(fetchForBackend(descriptor, '/api/status', { method: 'GET', timeoutMs: 5_000 })).resolves.toEqual({
      via: 'cookie'
    })

    expect(fetchJson).not.toHaveBeenCalled()
    expect(fetchJsonViaOauthSession).toHaveBeenCalledWith(
      'https://gw.example/api/status',
      expect.objectContaining({
        headers: {
          'CF-Access-Client-Id': 'id',
          'X-Hermes-Session-Token': 'webapp-token'
        },
        method: 'GET',
        proxySession: true,
        timeoutMs: 5_000
      })
    )
  })

  it('omits the session-token header when proxy login captured none', async () => {
    const { fetchForBackend, fetchJsonViaOauthSession } = harness()

    await fetchForBackend({ authMode: 'proxy', baseUrl: 'https://gw.example', token: null }, '/api/status')

    expect(fetchJsonViaOauthSession).toHaveBeenCalledWith(
      'https://gw.example/api/status',
      expect.objectContaining({
        headers: {},
        proxySession: true
      })
    )
  })

  it('sends the partition cookie and optional token on multipart uploads through fetchJson', async () => {
    const { fetchForBackend, fetchJson, fetchJsonViaOauthSession, proxyCookieHeader } = harness()
    const upload = { filename: 'a.png', bytes: Buffer.from('x') }

    await expect(
      fetchForBackend(
        {
          authMode: 'proxy',
          baseUrl: 'https://gw.example/hermes',
          headers: { 'CF-Access-Client-Id': 'id' },
          token: 'webapp-token'
        },
        '/api/files/upload',
        { method: 'POST', upload, timeoutMs: 7_000 }
      )
    ).resolves.toEqual({ via: 'node' })

    expect(fetchJsonViaOauthSession).not.toHaveBeenCalled()
    expect(proxyCookieHeader).toHaveBeenCalledWith('https://gw.example/hermes/api/files/upload')
    expect(fetchJson).toHaveBeenCalledWith(
      'https://gw.example/hermes/api/files/upload',
      'webapp-token',
      expect.objectContaining({
        headers: {
          'CF-Access-Client-Id': 'id',
          'X-Hermes-Session-Token': 'webapp-token',
          Cookie: 'ProxySession=abc; Path=/'
        },
        method: 'POST',
        proxySession: true,
        timeoutMs: 7_000,
        upload
      })
    )
  })

  it('keeps an explicit Cookie header and omits the token header on uploads without one', async () => {
    const { fetchForBackend, fetchJson, proxyCookieHeader } = harness()

    await fetchForBackend(
      {
        authMode: 'proxy',
        baseUrl: 'https://gw.example',
        headers: { Cookie: 'explicit=1' },
        token: null
      },
      '/api/files/upload',
      { method: 'POST', upload: { filename: 'a.txt', bytes: Buffer.from('x') } }
    )

    expect(proxyCookieHeader).not.toHaveBeenCalled()
    expect(fetchJson).toHaveBeenCalledWith(
      'https://gw.example/api/files/upload',
      null,
      expect.objectContaining({
        headers: { Cookie: 'explicit=1' },
        proxySession: true
      })
    )
  })
})
