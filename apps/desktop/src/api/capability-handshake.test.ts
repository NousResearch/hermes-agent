// @vitest-environment node
import { CAPABILITIES_RETRY_DELAYS_MS, JSON_RPC_METHOD_NOT_FOUND } from '@hermes/shared'
import { describe, expect, it, vi } from 'vitest'

import {
  type FixtureFrame,
  type FixtureSocket,
  listen,
  publicUrl,
  readyFrame,
  reply,
  shut
} from '../test/ws-gateway-fixture'

import { HermesGateway } from './client'

/** Minimal WebSocket double that delivers a pre-open `gateway.ready` frame before firing `open`. */
class PreOpenReadyWebSocket extends EventTarget {
  static readonly OPEN = 1
  static instances: PreOpenReadyWebSocket[] = []

  readyState = 0
  readonly sent: string[] = []

  constructor(public readonly url: string) {
    super()
    PreOpenReadyWebSocket.instances.push(this)
  }

  send(data: string): void {
    if (this.readyState !== PreOpenReadyWebSocket.OPEN) {
      throw new Error('InvalidStateError: WebSocket is not OPEN')
    }

    this.sent.push(data)
  }

  close(): void {
    this.readyState = 3
    this.dispatchEvent(new CloseEvent('close'))
  }

  emitPreOpenReady(): void {
    this.dispatchEvent(new MessageEvent('message', { data: readyFrame({ session_authority: false }) }))
  }

  open(): void {
    this.readyState = PreOpenReadyWebSocket.OPEN
    this.dispatchEvent(new Event('open'))
  }
}

describe('HermesGateway capability handshake resilience and observability', () => {
  it('delivers client.capabilities {server_requests: true} before DialReadiness settles even when gateway.ready arrives pre-open', async () => {
    PreOpenReadyWebSocket.instances = []
    const originalWebSocket = globalThis.WebSocket
    globalThis.WebSocket = PreOpenReadyWebSocket as unknown as typeof WebSocket

    try {
      const client = new HermesGateway()
      const states: string[] = []
      client.onState(state => void states.push(state))

      const connecting = client.connect('ws://127.0.0.1:41000/api/ws?token=remote')
      const socket = PreOpenReadyWebSocket.instances[0]

      // Premature gateway.ready while CONNECTING must not drop client.capabilities or settle DialReadiness early.
      socket.emitPreOpenReady()
      expect(socket.sent).toHaveLength(0)
      expect(client.sessionWire).toBeNull()
      expect(states).toEqual(['idle', 'connecting'])

      // Once open fires, client.capabilities goes out synchronously BEFORE DialReadiness releases RPC callers.
      socket.open()
      await connecting

      expect(client.sessionWire).toBe('legacy')
      expect(states).toEqual(['idle', 'connecting', 'open'])

      const capabilityFrames = socket.sent
        .map(line => JSON.parse(line) as FixtureFrame)
        .filter(frame => frame.method === 'client.capabilities')

      expect(capabilityFrames[0]?.params).toEqual({ server_requests: true })
      client.close()
    } finally {
      globalThis.WebSocket = originalWebSocket
    }
  })

  it('retries transient 5035 / 4001 runtime_draining on client.capabilities without warning and succeeds', async () => {
    const server = await listen()
    const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => {})
    let capabilityAttempts = 0

    server.on('connection', (socket: FixtureSocket) => {
      socket.on('message', bytes => {
        const frame = JSON.parse(bytes.toString()) as FixtureFrame

        if (frame.method === 'client.capabilities' && frame.params.server_requests === true) {
          capabilityAttempts += 1

          if (capabilityAttempts === 1) {
            socket.send(
              JSON.stringify({ jsonrpc: '2.0', id: frame.id, error: { code: 5035, message: 'backend is retiring' } })
            )

            return
          }

          if (capabilityAttempts === 2) {
            socket.send(
              JSON.stringify({
                jsonrpc: '2.0',
                id: frame.id,
                error: { code: 4001, data: { reason: 'runtime_draining' }, message: 'runtime_draining' }
              })
            )

            return
          }

          reply(socket, frame, { client_activity: true, server_requests: ['clarify'] })

          return
        }

        reply(socket, frame)
      })
      socket.send(readyFrame({ session_authority: false }))
    })

    const client = new HermesGateway()

    try {
      await client.connect(publicUrl(server))
      await client.waitForCapabilities()

      expect(capabilityAttempts).toBe(CAPABILITIES_RETRY_DELAYS_MS.length + 1)
      expect(client.clientActivity).toBe(true)
      expect(warnSpy).not.toHaveBeenCalled()
    } finally {
      warnSpy.mockRestore()
      await shut(client, server)
    }
  })

  it('logs console.warn on permanent capability failure while keeping legacy -32601 silent', async () => {
    const server = await listen()
    const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => {})
    let connection = 0
    const attemptsPerConnection = [0, 0]

    server.on('connection', (socket: FixtureSocket) => {
      const idx = connection++
      socket.on('message', bytes => {
        const frame = JSON.parse(bytes.toString()) as FixtureFrame

        if (frame.method === 'client.capabilities' && frame.params.server_requests === true) {
          attemptsPerConnection[idx] += 1
          const code = idx === 0 ? JSON_RPC_METHOD_NOT_FOUND : 4000
          const message = idx === 0 ? 'unknown method: client.capabilities' : 'invalid params'
          socket.send(JSON.stringify({ jsonrpc: '2.0', id: frame.id, error: { code, message } }))

          return
        }

        reply(socket, frame)
      })
      socket.send(readyFrame({ session_authority: false }))
    })

    const client = new HermesGateway()
    const url = publicUrl(server)

    try {
      // Connection 1: legacy -32601 -> no retry, no console.warn.
      await client.connect(url)
      await client.waitForCapabilities()
      expect(attemptsPerConnection[0]).toBe(1)
      expect(warnSpy).not.toHaveBeenCalled()

      // Connection 2: permanent 4000 -> no retry, logs console.warn once.
      client.close()
      await client.connect(url)
      await client.waitForCapabilities()
      expect(attemptsPerConnection[1]).toBe(1)
      expect(warnSpy).toHaveBeenCalledTimes(1)
      expect(warnSpy.mock.calls[0]?.[0]).toContain(
        '[gateway] capability handshake (client.capabilities) failed after 1 attempt:'
      )
    } finally {
      warnSpy.mockRestore()
      await shut(client, server)
    }
  })
})
