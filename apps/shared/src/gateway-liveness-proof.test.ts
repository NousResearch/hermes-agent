import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { LIVENESS_PROBE_TIMEOUT_MS, probeGatewayLiveness } from './gateway-liveness-policy.js'
import { type GatewayClientOptions, JsonRpcGatewayClient } from './json-rpc-gateway.js'

/** A socket whose gateway can stop reading: it stays open and swallows every frame until `resume`. */
class Socket {
  static OPEN = 1
  readyState = 1
  stuck = false
  closed = false
  private readonly held: string[] = []
  private readonly listeners: Record<string, ((event: unknown) => void)[]> = {}

  addEventListener(type: string, listener: (event: unknown) => void) {
    ;(this.listeners[type] ??= []).push(listener)
  }

  removeEventListener() {}

  emit(type: string, event: unknown = {}) {
    for (const listener of this.listeners[type] ?? []) {
      listener(event)
    }
  }

  send(text: string) {
    if (this.stuck) {
      this.held.push(text)
    } else {
      this.emit('message', { data: JSON.stringify({ id: JSON.parse(text).id, jsonrpc: '2.0', result: { ok: true } }) })
    }
  }

  resume() {
    this.stuck = false
    this.held.splice(0).forEach(text => this.send(text))
  }

  close() {
    this.closed = true
    this.readyState = 3
  }
}

async function connected(options: GatewayClientOptions) {
  const socket = new Socket()
  const client = new JsonRpcGatewayClient({ requestTimeoutMs: 30_000, socketFactory: () => socket as never, ...options })
  const dial = client.connect('ws://gateway.test/api/ws?token=secret')
  socket.emit('open')
  await dial
  socket.emit('message', {
    data: JSON.stringify({ jsonrpc: '2.0', method: 'event', params: { payload: { heartbeat: true }, type: 'gateway.ready' } })
  })

  return { client, socket }
}

beforeEach(() => {
  vi.useFakeTimers()
  vi.stubGlobal('WebSocket', Socket)
})

afterEach(() => {
  vi.useRealTimers()
  vi.unstubAllGlobals()
})

describe('a silent gateway is not a dead socket', () => {
  it('keeps the socket and a waiting request through a gateway that answers nobody, and says so meanwhile', async () => {
    const onSilence = vi.fn()
    const { client, socket } = await connected({ freshAnswer: async () => false, onSilence })
    socket.stuck = true
    const reply = client.request('session.resume')
    const settled = vi.fn()
    reply.then(settled, settled)

    await vi.advanceTimersByTimeAsync(180_000)
    expect({ closed: socket.closed, state: client.connectionState }).toEqual({ closed: false, state: 'open' })
    expect(settled).not.toHaveBeenCalled()
    expect(onSilence).toHaveBeenLastCalledWith(true)

    socket.resume()
    await expect(reply).resolves.toEqual({ ok: true })
    await vi.advanceTimersByTimeAsync(0)
    expect(onSilence).toHaveBeenLastCalledWith(false)
  })

  it.each([
    ['with a request waiting', true, 36_000],
    ['idle', false, 60_000]
  ])('drops a socket that stays silent while the gateway answers elsewhere, %s', async (_name, waiting, within) => {
    const { client, socket } = await connected({ freshAnswer: async () => true })
    await vi.advanceTimersByTimeAsync(15_100)
    socket.stuck = true

    if (waiting) {
      client.request('session.resume').catch(() => undefined)
    }

    await vi.advanceTimersByTimeAsync(within)
    expect({ closed: socket.closed, state: client.connectionState }).toEqual({ closed: true, state: 'closed' })
  })
})

describe('probeGatewayLiveness with a fresh answer to compare', () => {
  const target = (steps: Partial<Record<'reachable' | 'session', boolean>>, silenceMs = Infinity) => ({
    freshAnswer: async (step: 'reachable' | 'session') => steps[step] ?? false,
    request: () => new Promise(() => undefined),
    silenceMs
  })

  const verdictWithin = async (gateway: Parameters<typeof probeGatewayLiveness>[0], ms: number) => {
    let verdict = 'pending'
    probeGatewayLiveness(gateway).then(
      () => (verdict = 'alive'),
      () => (verdict = 'dead')
    )
    await vi.advanceTimersByTimeAsync(ms)

    return verdict
  }

  it('proves a dead socket no slower than the bare ping did', async () => {
    expect(await verdictWithin(target({ reachable: true, session: true }), LIVENESS_PROBE_TIMEOUT_MS)).toBe('dead')
  })

  it('gives no verdict when only something in front of the gateway answers (a relay, or a second freeze)', async () => {
    expect(await verdictWithin(target({ reachable: true, session: false }), 120_000)).toBe('pending')
  })

  it('counts any frame: a reader parked behind this client\'s own requests still sends their replies', async () => {
    expect(await verdictWithin(target({ reachable: true, session: true }, 200), LIVENESS_PROBE_TIMEOUT_MS)).toBe('alive')
  })
})
