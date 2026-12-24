import { describe, expect, it, vi } from 'vitest'

import type { GatewayEvent } from './gateway-events'
import { JsonRpcGatewayClient } from './json-rpc-gateway'

/** Paged reconnect replay against a server advertising `replay_paging`, and unchanged wire against an older server. */
class FakeSocket extends EventTarget {
  static last: FakeSocket
  readyState = 0
  sent: Array<{ id: number; method: string; params: Record<string, any> }> = []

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

  frame(obj: unknown): void {
    this.dispatchEvent(new MessageEvent('message', { data: JSON.stringify({ jsonrpc: '2.0', ...(obj as object) }) }))
  }

  of(method: string) {
    return this.sent.filter(request => request.method === method)
  }
}

class Client extends JsonRpcGatewayClient {
  first: string | undefined

  protected override replayFirst() {
    return this.first
  }
}

const ready = (offers: object) => ({
  method: 'event',
  params: { type: 'gateway.ready', payload: { skin: {}, replay_epoch: 'p', resumed_handshake: true, ...offers } }
})

const delta = (sid: string, seq: number, text: string) => ({
  type: 'message.delta',
  session_id: sid,
  seq,
  replay_epoch: `e-${sid}`,
  payload: { text }
})

const page = (sid: string, events: unknown[], more: boolean, latestSeq = 4) => ({
  session_id: sid,
  events,
  latest_seq: latestSeq,
  replay_epoch: `e-${sid}`,
  more
})

async function open(client: Client, offers: object): Promise<FakeSocket> {
  const connecting = client.connect('ws://x')
  const socket = FakeSocket.last
  socket.readyState = 1
  socket.dispatchEvent(new Event('open'))
  await connecting
  socket.frame(ready(offers))

  return socket
}

async function dropped(offers: object) {
  const client = new Client({
    connectTimeoutMs: 1000,
    createRequestId: id => id,
    heartbeatDeadlineMs: 0,
    heartbeatIntervalMs: 0,
    socketFactory: () => new FakeSocket() as unknown as WebSocket
  })
  const seen: string[] = []
  const gaps: string[] = []
  client.onEvent((event: GatewayEvent) => {
    if (event.type === 'message.delta') {
      seen.push(`${event.session_id}:${(event.payload as { text: string }).text}`)
    }
    if (event.type === 'session.replay_gap') {
      gaps.push(String(event.session_id))
    }
  })
  const before = await open(client, offers)

  for (const sid of ['screen', 'busy']) {
    before.frame({ method: 'event', params: delta(sid, 1, '1') })
  }
  client.first = 'screen'
  client.invalidate('drop')

  return { client, gaps, seen, socket: await open(client, offers) }
}

describe('a paged reconnect replay', () => {
  it('names the chat on screen first and applies every page before the live frames', async () => {
    const { client, seen, socket } = await dropped({ replay_paging: true })
    const [hello] = socket.of('client.hello')
    expect(Object.keys(hello.params.watermarks)).toEqual(['screen', 'busy'])
    expect(hello.params.replay_budget_bytes).toBeGreaterThan(0)
    seen.length = 0
    socket.frame({
      id: hello.id,
      result: {
        per_session_replay: [
          page('screen', [delta('screen', 2, '2')], true),
          page('busy', [delta('busy', 2, '2')], false)
        ]
      }
    })
    await vi.waitFor(() => expect(socket.of('session.events.since')).toHaveLength(1))
    const barrier = client.sessionReplayBarrier('screen')
    expect(barrier).toBeDefined()
    expect(client.sessionReplayBarrier('busy')).toBeUndefined()
    socket.frame({ method: 'event', params: delta('screen', 5, '5') })
    const [second] = socket.of('session.events.since')
    expect(second.params).toMatchObject({ last_seen: 2, replay_epoch: 'e-screen', session_id: 'screen' })
    expect(second.params.max_bytes).toBeGreaterThan(0)
    socket.frame({ id: second.id, result: page('screen', [delta('screen', 3, '3')], true) })
    await vi.waitFor(() => expect(socket.of('session.events.since')).toHaveLength(2))
    socket.frame({
      id: socket.of('session.events.since')[1].id,
      result: page('screen', [delta('screen', 4, '4')], false)
    })
    expect(await barrier).toBe(true)
    expect(seen).toEqual(['screen:2', 'busy:2', 'screen:3', 'screen:4', 'screen:5'])
  })

  it('fetches a background chat whose first page was empty when the hello budget ran out', async () => {
    const { client, seen, socket } = await dropped({ replay_paging: true })
    const [hello] = socket.of('client.hello')
    seen.length = 0
    socket.frame({
      id: hello.id,
      result: { per_session_replay: [page('screen', [delta('screen', 2, '2')], false, 2), page('busy', [], true, 3)] }
    })
    await vi.waitFor(() => expect(socket.of('session.events.since')).toHaveLength(1))
    const barrier = client.sessionReplayBarrier('busy')
    expect(barrier).toBeDefined()
    const [followUp] = socket.of('session.events.since')
    expect(followUp.params).toMatchObject({ last_seen: 1, replay_epoch: 'e-busy', session_id: 'busy' })
    socket.frame({ id: followUp.id, result: page('busy', [delta('busy', 2, '2'), delta('busy', 3, '3')], false, 3) })
    expect(await barrier).toBe(true)
    expect(seen).toEqual(['screen:2', 'busy:2', 'busy:3'])
  })

  it('says a page that never came is a gap instead of jumping over it', async () => {
    const { gaps, socket } = await dropped({ replay_paging: true })
    socket.frame({
      id: socket.of('client.hello')[0].id,
      result: { per_session_replay: [page('screen', [delta('screen', 2, '2')], true)] }
    })
    await vi.waitFor(() => expect(socket.of('session.events.since')).toHaveLength(1))
    socket.frame({ id: socket.of('session.events.since')[0].id, error: { code: 5001, message: 'storage_unavailable' } })
    await vi.waitFor(() => expect(gaps).toEqual(['screen']))
  })

  it('sends an older server no key it would refuse', async () => {
    const { socket } = await dropped({})
    expect(socket.of('client.hello')[0].params).not.toHaveProperty('replay_budget_bytes')
  })
})
