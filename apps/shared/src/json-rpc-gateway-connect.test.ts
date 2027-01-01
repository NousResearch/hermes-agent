import { describe, expect, it, vi } from 'vitest'

import { isRelayGatewayCloseCode, WS_CLOSE_GATEWAY_LOST, WS_CLOSE_GATEWAY_UNAVAILABLE } from './gateway-failure'
import { JsonRpcGatewayClient, type SocketCloseInfo } from './json-rpc-gateway'

/** EventTarget-based WebSocket stand-in that never opens, so each failure leg can be driven by hand. */
class StuckSocket extends EventTarget {
  readyState = 0

  send(): void {}

  close(): void {
    this.readyState = 3
  }
}

const connectErrorMessage = 'Could not connect to Hermes gateway'

const rejection = (pending: Promise<void>): Promise<Error> =>
  pending.then(
    () => new Error('connect resolved'),
    (error: Error) => error
  )

const dial = (connectTimeoutMs = 1000) => {
  let socket!: StuckSocket

  const client = new JsonRpcGatewayClient({
    socketFactory: () => (socket = new StuckSocket()) as unknown as WebSocket,
    heartbeatIntervalMs: 0,
    heartbeatDeadlineMs: 0,
    connectTimeoutMs,
    connectErrorMessage
  })

  const pending = client.connect('ws://gateway.test/api/ws')
  pending.catch(() => {})

  return { client, pending, socket }
}

// Regression for #41566: the overlay showed the same sentence for an auth rejection, a TLS failure and a
// silent host, so users verified the gateway with curl and still could not tell what the app hit.
describe('JsonRpcGatewayClient.connect failure classes', () => {
  it('settles an explicit close without waiting for a socket event or timeout', async () => {
    vi.useFakeTimers()
    try {
      const { client, pending, socket } = dial()
      const result = rejection(pending)
      client.close()

      expect(vi.getTimerCount()).toBe(0)
      expect((await result).message).toBe('WebSocket closed')
      expect(client.connectionState).toBe('closed')

      const next = client.connect('ws://gateway.test/api/ws')
      socket.dispatchEvent(new CloseEvent('close', { code: 1000 }))
      expect(client.connectionState).toBe('connecting')
      client.invalidate('switching backend')
      expect((await rejection(next)).message).toBe('switching backend')
      expect(vi.getTimerCount()).toBe(0)
    } finally {
      vi.useRealTimers()
    }
  })

  it('a handshake close carries its code and reason, distinct from a timeout', async () => {
    const closed = dial()
    closed.socket.dispatchEvent(new CloseEvent('close', { code: 4403, reason: 'token_mismatch' }))
    const closeError = await rejection(closed.pending)

    const timedOut = dial(20)
    const timeoutError = await rejection(timedOut.pending)

    expect(closeError.message).toContain(connectErrorMessage)
    expect(closeError.message).toContain('4403')
    expect(closeError.message).toContain('token_mismatch')
    expect(timeoutError.message).toContain(connectErrorMessage)
    expect(timeoutError.message).toContain('20 ms')
    expect(timeoutError.message).not.toBe(closeError.message)
    expect(timedOut.client.connectionState).toBe('error')
  })

  it('every failure keeps the base message as its prefix — the overlay headline and includes() matchers bind to it', async () => {
    const { pending, socket } = dial()
    socket.dispatchEvent(new Event('error'))
    const error = await rejection(pending)

    expect(error.message.startsWith(connectErrorMessage)).toBe(true)
    expect(error.message).not.toBe(connectErrorMessage)
  })
})

describe('SessionRelay close codes (4513 / 4514)', () => {
  it('exports named relay close constants and classifies them cleanly', () => {
    expect(WS_CLOSE_GATEWAY_UNAVAILABLE).toBe(4513)
    expect(WS_CLOSE_GATEWAY_LOST).toBe(4514)
    expect(isRelayGatewayCloseCode(4513)).toBe(true)
    expect(isRelayGatewayCloseCode(4514)).toBe(true)
    expect(isRelayGatewayCloseCode(1000)).toBe(false)
    expect(isRelayGatewayCloseCode(4401)).toBe(false)
    expect(isRelayGatewayCloseCode(undefined)).toBe(false)
  })

  it.each([
    { code: 4513, reason: 'gateway_unavailable: dial_failed' },
    { code: 4514, reason: 'gateway_lost' }
  ])('passes code and reason to onSocketClose, records lastSocketClose, and surfaces them on close ($code)', async ({ code, reason }) => {
    let socket!: StuckSocket
    const closedEvents: SocketCloseInfo[] = []
    const onSocketClose = vi.fn((event: SocketCloseInfo) => {
      closedEvents.push(event)
      return false
    })

    const client = new JsonRpcGatewayClient({
      closedErrorMessage: 'Hermes gateway connection closed',
      connectTimeoutMs: 1000,
      heartbeatDeadlineMs: 0,
      heartbeatIntervalMs: 0,
      onSocketClose,
      socketFactory: () => (socket = new StuckSocket()) as unknown as WebSocket
    })

    const connecting = client.connect('ws://gateway.test/api/ws')
    socket.readyState = 1
    socket.dispatchEvent(new Event('open'))
    await connecting

    const inFlight = client.request('gateway.ping')
    socket.readyState = 3
    socket.dispatchEvent(new CloseEvent('close', { code, reason }))

    await expect(inFlight).rejects.toThrow(`Hermes gateway connection closed (code ${code}: ${reason})`)
    expect(closedEvents).toEqual([{ code, reason }])
    expect(client.lastSocketClose).toEqual({ code, reason })
    expect(client.connectionState).toBe('closed')
  })
})

describe('JsonRpcGatewayClient.connect synchronous socketFactory failure (#162473)', () => {
  it('transitions to error instead of wedging in connecting so a later dial to a new port opens', async () => {
    const dialedUrls: string[] = []
    let openedSocket!: StuckSocket

    const client = new JsonRpcGatewayClient({
      connectTimeoutMs: 1000,
      heartbeatDeadlineMs: 0,
      heartbeatIntervalMs: 0,
      socketFactory: url => {
        dialedUrls.push(url)

        if (!new URL(url).searchParams.get('ticket')) {
          throw new Error('Native gateway requires a fresh private ticket')
        }

        openedSocket = new StuckSocket()

        return openedSocket as unknown as WebSocket
      }
    })

    await expect(client.connect('ws://127.0.0.1:41001/api/ws?native_dial=unminted')).rejects.toThrow(
      'Native gateway requires a fresh private ticket'
    )
    expect(client.connectionState).toBe('error')

    const nextDial = client.connect('ws://127.0.0.1:41002/api/ws?native_dial=nonce-2&ticket=fresh-2')
    expect(dialedUrls).toEqual([
      'ws://127.0.0.1:41001/api/ws?native_dial=unminted',
      'ws://127.0.0.1:41002/api/ws?native_dial=nonce-2&ticket=fresh-2'
    ])
    openedSocket.readyState = 1
    openedSocket.dispatchEvent(new Event('open'))
    await nextDial
    expect(client.connectionState).toBe('open')
    client.close()
  })
})
