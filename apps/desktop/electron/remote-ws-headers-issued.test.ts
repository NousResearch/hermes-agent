import { describe, expect, it, vi } from 'vitest'

import {
  createRegistryGatewayWsUrlHandler,
  createRemoteWsHeaderStore
} from './remote-ws-headers'

describe('issued WebSocket URL allowlist', () => {
  it('remembers exact issued URLs with an LRU bound', () => {
    const store = createRemoteWsHeaderStore(2)

    store.rememberIssuedUrl('wss://gw.example/api/ws?token=one')
    store.rememberIssuedUrl('wss://gw.example/api/ws?token=two')
    expect(store.isIssuedUrl('wss://gw.example/api/ws?token=one')).toBe(true)

    store.rememberIssuedUrl('wss://gw.example/api/ws?token=three')

    expect(store.isIssuedUrl('wss://gw.example/api/ws?token=one')).toBe(true)
    expect(store.isIssuedUrl('wss://gw.example/api/ws?token=two')).toBe(false)
    expect(store.isIssuedUrl('wss://gw.example/api/ws?token=three')).toBe(true)
    expect(store.isIssuedUrl('wss://gw.example/api/ws?token=three&extra=1')).toBe(false)
  })

  it('records the exact final registry WebSocket URL main returns', async () => {
    const rememberIssuedUrl = vi.fn()
    const handler = createRegistryGatewayWsUrlHandler({
      ensureBackend: async () => ({
        authMode: 'proxy',
        baseUrl: 'https://gw.example',
        headers: { 'X-Gateway': '1' },
        profile: 'research',
        sharedRemote: true,
        wsUrl: 'wss://gw.example/api/ws?token=secret'
      }),
      mintTicket: vi.fn(async () => 'ticket'),
      buildTicketUrl: baseUrl => `${baseUrl}/api/ws?ticket=x`,
      rememberHeaders: vi.fn(),
      rememberIssuedUrl
    })

    const result = await handler({ connectionId: 'gw', profile: 'research' })

    expect(result).toBe('wss://gw.example/api/ws?token=secret&profile=research')
    expect(rememberIssuedUrl).toHaveBeenCalledExactlyOnceWith(result)
  })
})
