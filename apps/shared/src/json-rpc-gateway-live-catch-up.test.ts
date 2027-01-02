import { describe, expect, it, vi } from 'vitest'

import type { GatewayEvent } from './gateway-events'
import { JsonRpcGatewayClient } from './json-rpc-gateway'

/** One chat's frames lost on a socket that stays open because other chats keep streaming. */
class FakeSocket extends EventTarget {
  static last: FakeSocket
  readyState = 0
  sent: Array<{ id: string; method: string; params: Record<string, unknown> }> = []

  constructor() {
    super()
    FakeSocket.last = this
  }

  send(data: string): void {
    this.sent.push(JSON.parse(data))
  }

  close(): void {
    this.readyState = 3
    this.dispatchEvent(new Event('close'))
  }

  frame(obj: object): void {
    this.dispatchEvent(new MessageEvent('message', { data: JSON.stringify({ jsonrpc: '2.0', ...obj }) }))
  }

  event(sid: string, seq: number): void {
    this.frame({ method: 'event', params: frame(sid, seq) })
  }

  of(method: string) {
    return this.sent.filter(request => request.method === method)
  }
}

const frame = (sid: string, seq: number) => ({ type: 'message.delta', session_id: sid, seq, replay_epoch: `e-${sid}` })

const answer = (sid: string, seqs: number[], latest: number) => ({
  result: { events: seqs.map(seq => frame(sid, seq)), latest_seq: latest, replay_epoch: `e-${sid}` }
})

const ready = (socket: FakeSocket) =>
  socket.frame({ method: 'event', params: { type: 'gateway.ready', payload: { resumed_handshake: true } } })

async function open(catchUpLiveGaps = true) {
  const client = new JsonRpcGatewayClient({
    catchUpLiveGaps,
    heartbeatDeadlineMs: 0,
    heartbeatIntervalMs: 0,
    socketFactory: () => new FakeSocket() as unknown as WebSocket
  })

  const connecting = client.connect('ws://x')
  const socket = FakeSocket.last

  socket.readyState = 1
  socket.dispatchEvent(new Event('open'))
  await connecting

  const seen: string[] = []

  client.onEvent((event: GatewayEvent) => {
    if (!event.session_id) {
      return
    }

    seen.push(event.type === 'session.replay_gap' ? `${event.session_id}:gap` : `${event.session_id}:${event.seq}`)
  })

  /** Answer the *n*th read of missed events once it was sent. */
  const answerRead = async (n: number, reply: object) => {
    await vi.waitFor(() => expect(socket.of('session.events.since')).toHaveLength(n))
    socket.frame({ id: socket.of('session.events.since')[n - 1]!.id, ...reply })
  }

  return { answerRead, client, seen, socket }
}

describe('missed frames on an open socket', () => {
  it('reads only the chat that skipped a frame and applies it in order while other chats stream', async () => {
    const { answerRead, seen, socket } = await open()

    socket.event('A', 1)
    socket.event('B', 1)
    socket.event('A', 3)
    socket.event('B', 2)

    expect(seen).toEqual(['A:1', 'B:1', 'B:2'])
    expect(socket.of('session.events.since').map(read => read.params)).toEqual([
      { last_seen: 1, replay_epoch: 'e-A', session_id: 'A' }
    ])

    await answerRead(1, answer('A', [2], 3))
    await vi.waitFor(() => expect(seen).toEqual(['A:1', 'B:1', 'B:2', 'A:2', 'A:3']))
  })

  it('recovers a lost last frame when asked, and changes nothing when none was missed', async () => {
    const { answerRead, client, seen, socket } = await open()

    socket.event('A', 1)

    const recovered = client.catchUpSession('A')
    await answerRead(1, answer('A', [2], 2))
    await recovered

    const quiet = client.catchUpSession('A')
    await answerRead(2, answer('A', [], 2))
    await quiet

    expect(seen).toEqual(['A:1', 'A:2'])
  })

  it('never skips a hole silently when it opens during a read or the owner does not answer', async () => {
    const stale = await open()

    stale.socket.event('A', 1)
    void stale.client.catchUpSession('A')
    stale.socket.event('A', 3)
    // Answered before A:2 and A:3 existed: ask again from the same cursor.
    await stale.answerRead(1, answer('A', [], 1))
    await stale.answerRead(2, answer('A', [2], 3))
    await vi.waitFor(() => expect(stale.seen).toEqual(['A:1', 'A:2', 'A:3']))

    const refused = await open()

    refused.socket.event('A', 1)
    refused.socket.event('A', 3)
    await refused.answerRead(1, { error: { code: 4001, message: 'unavailable' } })
    await refused.answerRead(2, { error: { code: 4001, message: 'unavailable' } })
    await vi.waitFor(() => expect(refused.seen).toEqual(['A:1', 'A:gap', 'A:3']))
  })

  it('skips events a shown snapshot already brought, and only those', async () => {
    const { answerRead, client, seen, socket } = await open()

    socket.event('A', 1)

    // Resumed for its metadata only: nothing on screen changed, so 2-9 are still missing.
    const attached = client.request('session.resume', { session_id: 'A' })
    socket.frame({
      id: socket.of('session.resume')[0]!.id,
      result: { last_sequence: 9, replay_epoch: 'e-A', session_id: 'A' }
    })
    await attached
    socket.event('A', 10)
    expect(socket.of('session.events.since').map(read => read.params.last_seen)).toEqual([1])

    // Now the snapshot is shown: the read's 2-9 would repeat it.
    client.noteSnapshotShown('A', 'e-A', 9)
    await answerRead(1, answer('A', [2, 9, 10], 10))
    await vi.waitFor(() => expect(seen).toEqual(['A:1', 'A:10']))

    client.noteSnapshotShown('A', 'e-A', 20)
    socket.event('A', 21)
    expect(seen).toEqual(['A:1', 'A:10', 'A:21'])
    expect(socket.of('session.events.since')).toHaveLength(1)
  })

  it('reads on when the updates held behind a read skip another one', async () => {
    const { answerRead, seen, socket } = await open()

    socket.event('A', 1)
    socket.event('A', 3)
    socket.event('A', 5)
    // Answered before A:4 existed.
    await answerRead(1, answer('A', [2, 3], 3))
    await answerRead(2, answer('A', [4, 5], 5))
    await vi.waitFor(() => expect(seen).toEqual(['A:1', 'A:2', 'A:3', 'A:4', 'A:5']))
  })

  it('keeps holding a chat whose read is still out when a reconnect is answered', async () => {
    const { client, seen, socket } = await open()

    socket.event('A', 1)
    ready(socket)
    socket.close()

    const connecting = client.connect('ws://x')
    const next = FakeSocket.last
    next.readyState = 1
    next.dispatchEvent(new Event('open'))
    await connecting
    ready(next)
    next.event('B', 1)
    next.event('B', 3)
    next.frame({
      id: next.of('client.hello')[0]!.id,
      result: { open_requests: [], per_session_replay: [{ session_id: 'A', events: [], replay_epoch: 'e-A' }] }
    })
    expect(seen).toEqual(['A:1', 'B:1'])

    const read = next.of('session.events.since').at(-1)!
    expect(read.params.session_id).toBe('B')
    next.frame({ id: read.id, ...answer('B', [2], 3) })
    await vi.waitFor(() => expect(seen).toEqual(['A:1', 'B:1', 'B:2', 'B:3']))
  })

  it('does not ask an open question again', async () => {
    const { answerRead, client, socket } = await open()
    const asked: string[] = []
    const question = (id: string) => ({ id, method: 'clarify', params: { session_id: 'A' } })

    client.onRequest(request => {
      asked.push(request.id)

      return true
    })
    socket.frame(question('q1'))
    socket.event('A', 1)
    socket.event('A', 3)

    const reply = answer('A', [2], 3)
    await answerRead(1, { result: { ...reply.result, open_requests: [question('q1'), question('lost')] } })
    await vi.waitFor(() => expect(asked).toEqual(['q1', 'lost']))
  })

  it('leaves holes alone unless the client opted in', async () => {
    const { seen, socket } = await open(false)

    socket.event('A', 1)
    socket.event('A', 3)

    expect(seen).toEqual(['A:1', 'A:3'])
    expect(socket.of('session.events.since')).toHaveLength(0)
  })
})
