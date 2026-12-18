// @vitest-environment jsdom
import { expect, it, vi } from 'vitest'

import { HermesGateway } from './client'

it('closes every chat for the signed-out login and rejects a late dial until a fresh login', async () => {
  const sockets: Socket[] = []
  class Socket extends EventTarget {
    static OPEN = 1
    readyState = 1
    constructor() {
      super()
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
  const listeners = new Set<(login: string, paused: boolean) => void>()
  const original = window.hermesDesktop
  const onRemoteLogout = (callback: (login: string, paused: boolean) => void) => {
    listeners.add(callback)
    return () => listeners.delete(callback)
  }
  vi.stubGlobal('WebSocket', Socket)
  Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { onRemoteLogout } })
  const clients = [new HermesGateway(), new HermesGateway(), new HermesGateway()]
  const url = 'wss://example.test/api/ws?ticket=test&desktop_login='
  try {
    await Promise.all(clients.map((client, i) => client.connect(url + (i === 2 ? 'other' : 'first'))))
    for (const callback of listeners) {
      callback('first', true)
    }
    expect(sockets.map(socket => socket.readyState)).toEqual([3, 3, 1])
    await expect(clients[0].connect(url + 'first')).rejects.toMatchObject({ needsOauthLogin: true })
    expect(sockets).toHaveLength(3)
    expect(clients.map(client => client.signedOut)).toEqual([true, true, false])
    for (const callback of listeners) {
      callback('first', false)
    }
    expect(clients[0].signedOut).toBe(false)
    await expect(new HermesGateway().connect(url + 'first')).rejects.toMatchObject({ needsOauthLogin: true })
    await clients[0].connect(url + 'next')
    expect(sockets).toHaveLength(4)
  } finally {
    clients.forEach(client => client.close())
    vi.unstubAllGlobals()
    Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: original, writable: true })
  }
})