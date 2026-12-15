import { beforeEach, describe, expect, it, vi } from 'vitest'

import type { GatewayEvent } from './gateway-events'
import { JsonRpcGatewayClient } from './json-rpc-gateway'

/** EventTarget WebSocket stand-in: real dispatch semantics, frames recorded as sent. */
class FakeWebSocket extends EventTarget {
  static OPEN = 1
  static instances: FakeWebSocket[] = []

  readyState = 0
  sent: string[] = []
  readonly url: string

  constructor(url: string) {
    super()
    this.url = url
    FakeWebSocket.instances.push(this)
  }

  send(data: string): void {
    this.sent.push(data)
  }

  close(): void {
    this.readyState = 3
    this.dispatchEvent(Object.assign(new Event('close'), { code: 1006, reason: '', wasClean: false }))
  }

  open(): void {
    this.readyState = 1
    this.dispatchEvent(new Event('open'))
  }

  frame(obj: unknown): void {
    this.dispatchEvent(new MessageEvent('message', { data: JSON.stringify(obj) }))
  }

  event(sessionId: string, seq: number, type = 'message.delta'): void {
    this.frame({ jsonrpc: '2.0', method: 'event', params: { type, session_id: sessionId, seq, payload: { n: seq } } })
  }

  requests(method: string): { id: string; params: Record<string, unknown> }[] {
    return this.sent.map(raw => JSON.parse(raw)).filter(frame => frame.method === method)
  }
}

async function openClient(catchUpLiveGaps = true) {
  FakeWebSocket.instances = []

  const client = new JsonRpcGatewayClient({
    catchUpLiveGaps,
    connectTimeoutMs: 1000,
    heartbeatDeadlineMs: 0,
    heartbeatIntervalMs: 0,
    socketFactory: url => new FakeWebSocket(url) as unknown as WebSocket
  })

  const connected = client.connect('ws://x')
  const socket = FakeWebSocket.instances[0]!

  socket.open()
  await connected

  const seen: string[] = []

  client.onEvent((event: GatewayEvent) => {
    if (event.type === 'session.catch_up') {
      seen.push(`${event.session_id}:catch_up:${(event.payload as { state: string }).state}`)
    } else if (event.type === 'session.replay_gap') {
      seen.push(`${event.session_id}:replay_gap`)
    } else if (event.session_id && typeof event.seq === 'number') {
      seen.push(`${event.session_id}:${event.seq}`)
    }
  })

  return { client, seen, socket }
}

describe('live catch-up on an open socket', () => {
  beforeEach(() => {
    vi.useRealTimers()
  })

  it('fetches only the lost window of one session while unrelated sessions keep streaming', async () => {
    const { client, seen, socket } = await openClient()

    socket.event('A', 1)
    // A:2 is lost on the wire; B keeps the socket busy throughout.
    for (let seq = 1; seq <= 1000; seq += 1) {
      socket.event('B', seq)
    }

    socket.event('A', 3, 'message.complete')

    const [since] = socket.requests('session.events.since')

    expect(since?.params).toMatchObject({ last_seen: 1, session_id: 'A' })
    // A's later frame waits for its gap; B does not wait for A.
    expect(seen).not.toContain('A:3')
    socket.event('B', 1001)
    expect(seen.at(-1)).toBe('B:1001')

    socket.frame({
      id: since!.id,
      jsonrpc: '2.0',
      result: { events: [{ payload: { n: 2 }, seq: 2, session_id: 'A', type: 'message.delta' }], latest_seq: 3 }
    })

    await vi.waitFor(() => expect(seen).toContain('A:3'))
    const aOnly = seen.filter(entry => entry.startsWith('A:'))

    expect(aOnly).toEqual(['A:1', 'A:catch_up:behind', 'A:2', 'A:3', 'A:catch_up:current'])
    expect(seen.filter(entry => entry.startsWith('B:'))).toHaveLength(1001)
    expect(client.sessionProgress('A')?.seq).toBe(3)
    expect(socket.requests('prompt.submit')).toHaveLength(0)
    client.close()
  })

  it('recovers a dropped final frame once and leaves quiet computation unflagged', async () => {
    const { client, seen, socket } = await openClient()

    socket.event('A', 1, 'message.start')
    // A:2 (the turn's message.complete) never arrives and nothing follows it.
    const recovering = client.catchUpSession('A')
    const [first] = socket.requests('session.events.since')

    socket.frame({
      id: first!.id,
      jsonrpc: '2.0',
      result: { events: [{ seq: 2, session_id: 'A', type: 'message.complete' }], latest_seq: 2 }
    })

    await expect(recovering).resolves.toBe('recovered')

    // Still quiet: the owner advertises nothing new, so nothing is shown or re-fetched.
    const quiet = client.catchUpSession('A')
    const second = socket.requests('session.events.since')[1]

    socket.frame({ id: second!.id, jsonrpc: '2.0', result: { events: [], latest_seq: 2 } })

    await expect(quiet).resolves.toBe('current')
    expect(seen).toEqual(['A:1', 'A:2'])
    expect(socket.requests('prompt.submit')).toHaveLength(0)
    client.close()
  })

  it('escalates a hole the owner cannot fill to a snapshot and still releases the parked frame', async () => {
    const { client, seen, socket } = await openClient()

    socket.event('A', 1)
    socket.event('A', 4)

    const [since] = socket.requests('session.events.since')

    socket.frame({ error: { code: 4001, message: 'owner unavailable' }, id: since!.id, jsonrpc: '2.0' })

    await vi.waitFor(() => expect(seen).toContain('A:catch_up:failed'))
    expect(seen).toEqual(['A:1', 'A:catch_up:behind', 'A:4', 'A:replay_gap', 'A:catch_up:failed'])
    client.close()
  })

  it('never advances over a hole that opened while a quiet check was in flight', async () => {
    for (const answer of [
      { error: { code: 4001, message: 'owner unavailable' } },
      { result: { events: [], latest_seq: 1 } }
    ]) {
      const { client, seen, socket } = await openClient()

      socket.event('A', 1)
      const quiet = client.catchUpSession('A')
      // A:2 is lost while the read is pending; B keeps streaming and A:3 parks behind the read.
      socket.event('B', 1)
      socket.event('A', 3, 'message.complete')
      socket.frame({ id: socket.requests('session.events.since')[0]!.id, jsonrpc: '2.0', ...answer })

      if (!('error' in answer)) {
        // The first answer was already stale: the hole is asked about again from the same cursor.
        await vi.waitFor(() => expect(socket.requests('session.events.since')).toHaveLength(2))
        const retry = socket.requests('session.events.since')[1]!

        expect(retry.params).toMatchObject({ last_seen: 1, session_id: 'A' })
        socket.frame({
          id: retry.id,
          jsonrpc: '2.0',
          result: { events: [{ seq: 2, session_id: 'A', type: 'message.delta' }], latest_seq: 3 }
        })
        await expect(quiet).resolves.toBe('recovered')
        expect(seen).toEqual(['A:1', 'B:1', 'A:catch_up:behind', 'A:2', 'A:3', 'A:catch_up:current'])
      } else {
        await expect(quiet).resolves.toBe('failed')
        // Nothing can fill A:2 now: the hole escalates to a snapshot instead of being skipped silently.
        expect(seen).toEqual(['A:1', 'B:1', 'A:catch_up:behind', 'A:3', 'A:replay_gap', 'A:catch_up:failed'])
      }

      expect(socket.requests('prompt.submit')).toHaveLength(0)
      client.close()
    }
  })

  it('retires the catch-up notice when the socket drops mid catch-up', async () => {
    const { client, seen, socket } = await openClient()

    socket.event('A', 1)
    socket.event('A', 3)
    expect(seen).toEqual(['A:1', 'A:catch_up:behind'])

    socket.close()

    await vi.waitFor(() => expect(seen).toContain('A:catch_up:interrupted'))
    client.close()
  })

  it('leaves seq holes alone unless the client opted in', async () => {
    const { client, seen, socket } = await openClient(false)

    socket.event('A', 1)
    socket.event('A', 3)

    expect(socket.requests('session.events.since')).toHaveLength(0)
    expect(seen).toEqual(['A:1', 'A:3'])
    client.close()
  })
})
