// @vitest-environment jsdom
import { expect, it, vi } from 'vitest'

import { host } from '@/sdk'
import {
  closeSecondaryGateways,
  configureGatewayRegistry,
  disposeSecondariesForConnection,
  ensureGatewayForAgent,
  pruneSecondaryGateways,
  setPrimaryGateway
} from '@/store/gateway'

it('keeps the origin of the foreground socket through a saved URL edit until it actually redials', async () => {
  const id = 'office'
  const scope = `conn:${id}::default`
  const owners = new Set([scope])
  const original = Object.getOwnPropertyDescriptor(window, 'hermesDesktop')
  let saved = 'https://first.example'
  const sockets: Socket[] = []
  class Socket extends EventTarget {
    static OPEN = 1
    readyState = 1
    readonly url: string
    constructor(url: string) {
      super()
      this.url = url
      sockets.push(this)
      queueMicrotask(() => {
        this.dispatchEvent(new Event('open'))
        const data = JSON.stringify({ jsonrpc: '2.0', method: 'event', params: { type: 'gateway.ready' } })
        this.dispatchEvent(new MessageEvent('message', { data }))
      })
    }
    send() {}
    close() {
      this.readyState = 3
      this.dispatchEvent(new CloseEvent('close'))
    }
  }
  vi.stubGlobal('WebSocket', Socket)
  const bridge = {
    connections: { list: async () => ({ connections: [{ id, kind: 'remote', url: saved }], primary: id }) },
    getConnectionFor: async () => ({
      authMode: 'token', baseUrl: saved, mode: 'remote', profile: 'default',
      wsUrl: `${saved.replace('https:', 'wss:')}/api/ws?ticket=fixture&profile=default`
    })
  }
  Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: bridge })
  configureGatewayRegistry({ foregroundScopes: () => owners, onEvent: vi.fn() })
  setPrimaryGateway(null)
  try {
    await ensureGatewayForAgent(id, 'default')
    const first = host.getGateway()
    const identity = first?.socketIdentity
    expect(identity).toBeTruthy()
    saved = 'https://second.example'
    disposeSecondariesForConnection(id, { redial: true })
    expect((await host.connections())[0].url).toBe(saved)
    expect(host.getGateway()).toBe(first)
    expect(host.getGateway()?.socketIdentity).toBe(identity)
    expect(sockets).toHaveLength(1)
    expect(host.getGateway()?.secureSocketOrigin).toBe('wss://first.example')
    owners.clear()
    pruneSecondaryGateways(new Set([scope]))
    await vi.waitFor(() => expect(host.getGateway()?.secureSocketOrigin).toBe('wss://second.example'))
    expect(host.getGateway()?.socketIdentity).not.toBe(identity)
    expect(first?.secureSocketOrigin).toBeNull()
    expect(sockets).toHaveLength(2)
  } finally {
    owners.clear()
    closeSecondaryGateways()
    setPrimaryGateway(null)
    vi.unstubAllGlobals()
    if (original) {
      Object.defineProperty(window, 'hermesDesktop', original)
    } else {
      Reflect.deleteProperty(window, 'hermesDesktop')
    }
  }
})
