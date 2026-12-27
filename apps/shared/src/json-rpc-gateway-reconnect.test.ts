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
  const gapEvents: GatewayEvent[] = []
  client.onEvent((event: GatewayEvent) => {
    if (event.type === 'message.delta') {
      seen.push(`${event.session_id}:${(event.payload as { text: string }).text}`)
    }
    if (event.type === 'session.replay_gap') {
      gaps.push(String(event.session_id))
      gapEvents.push(event)
    }
  })
  const before = await open(client, offers)

  for (const sid of ['screen', 'busy']) {
    before.frame({ method: 'event', params: delta(sid, 1, '1') })
  }
  client.first = 'screen'
  client.invalidate('drop')

  return { client, gapEvents, gaps, seen, socket: await open(client, offers) }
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

  it('does not replay overlapping parked live frames when a follow-up page fails (finding 2)', async () => {
    const { gaps, seen, socket } = await dropped({ replay_paging: true })
    seen.length = 0
    socket.frame({
      id: socket.of('client.hello')[0].id,
      result: { per_session_replay: [page('screen', [delta('screen', 2, '2')], true, 7)] }
    })
    await vi.waitFor(() => expect(socket.of('session.events.since')).toHaveLength(1))
    // Live frames 3, 4 (overlapping page 2) and 7 (after gap) arrive while page 2 is in flight.
    socket.frame({ method: 'event', params: delta('screen', 3, '3') })
    socket.frame({ method: 'event', params: delta('screen', 4, '4') })
    socket.frame({ method: 'event', params: delta('screen', 7, '7') })
    socket.frame({
      id: socket.of('session.events.since')[0].id,
      result: page('screen', [delta('screen', 3, '3'), delta('screen', 4, '4')], true, 7)
    })
    await vi.waitFor(() => expect(socket.of('session.events.since')).toHaveLength(2))
    socket.frame({ id: socket.of('session.events.since')[1].id, error: { code: 5001, message: 'storage_unavailable' } })
    await vi.waitFor(() => expect(gaps).toEqual(['screen']))
    expect(seen).toEqual(['screen:2', 'screen:3', 'screen:4', 'screen:7'])
  })

  it('includes top-level replay_epoch on session.replay_gap and emits it on not_found follow-up (finding 3)', async () => {
    const { gapEvents, socket } = await dropped({ replay_paging: true })
    socket.frame({
      id: socket.of('client.hello')[0].id,
      result: { per_session_replay: [page('screen', [delta('screen', 2, '2')], true, 5)] }
    })
    await vi.waitFor(() => expect(socket.of('session.events.since')).toHaveLength(1))
    socket.frame({
      id: socket.of('session.events.since')[0].id,
      error: { code: -32004, message: 'session not found', data: { code: 'not_found' } }
    })
    await vi.waitFor(() => expect(gapEvents).toHaveLength(1))
    expect(gapEvents[0].replay_epoch).toBe('e-screen')
    expect((gapEvents[0].payload as { replay_epoch?: string })?.replay_epoch).toBe('e-screen')
  })

  it('does not re-deliver an already-answered open_request on follow-up pages, but preserves unanswered updates and reconnects (finding 4)', async () => {
    const { client, socket } = await dropped({ replay_paging: true })
    const delivered: Array<{ id: string; answers?: unknown; replayed?: boolean }> = []
    client.onRequest(req => {
      delivered.push({ id: req.id, answers: req.params.answers, replayed: req.replayed })
      if (req.id === 'srq-answered' || req.id === 'srq-live-first') {
        req.respond({ answer: 'yes' })
      }
      if (req.id === 'srq-declined') {
        req.decline?.('not shown')
      }
    })
    socket.frame({
      id: socket.of('client.hello')[0].id,
      result: {
        open_requests: [
          { id: 'srq-answered', method: 'clarify.ask', params: { session_id: 'screen' } },
          { id: 'srq-batch', method: 'clarify.ask', params: { session_id: 'screen', answers: { q1: 'a' } } },
          { id: 'srq-declined', method: 'clarify.ask', params: { session_id: 'screen' } }
        ],
        per_session_replay: [page('screen', [delta('screen', 2, '2')], true, 4)]
      }
    })
    await vi.waitFor(() => expect(socket.of('session.events.since')).toHaveLength(1))
    // Follow-up page carries all three open_requests again; srq-batch has updated locked answers.
    socket.frame({
      id: socket.of('session.events.since')[0].id,
      result: {
        ...page('screen', [delta('screen', 3, '3')], false, 4),
        open_requests: [
          { id: 'srq-answered', method: 'clarify.ask', params: { session_id: 'screen' } },
          { id: 'srq-batch', method: 'clarify.ask', params: { session_id: 'screen', answers: { q1: 'a', q2: 'b' } } },
          { id: 'srq-declined', method: 'clarify.ask', params: { session_id: 'screen' } }
        ]
      }
    })
    // Also a late live frame for the already-answered request must not re-deliver.
    socket.frame({ id: 'srq-answered', method: 'clarify.ask', params: { session_id: 'screen' } })
    await vi.waitFor(() => expect(client.sessionReplayBarrier('screen')).toBeUndefined())
    expect(delivered.filter(d => d.id === 'srq-answered')).toHaveLength(1)
    expect(delivered.filter(d => d.id === 'srq-batch')).toHaveLength(2)
    expect(delivered.filter(d => d.id === 'srq-batch')[1].answers).toEqual({ q1: 'a', q2: 'b' })
    expect(delivered.filter(d => d.id === 'srq-declined')).toHaveLength(2)
    expect(socket.sent.filter(f => (f as unknown as { id?: string; result?: unknown }).id === 'srq-answered' && 'result' in f)).toHaveLength(1)

    // After a reconnect, answeredRequests resets so an unanswered/still-open request returns.
    client.invalidate('drop-again')
    const socket2 = await open(client, { replay_paging: true })
    socket2.frame({
      id: socket2.of('client.hello')[0].id,
      result: { open_requests: [{ id: 'srq-batch', method: 'clarify.ask', params: { session_id: 'screen', answers: { q1: 'a', q2: 'b' } } }], per_session_replay: [] }
    })
    await vi.waitFor(() => expect(delivered.filter(d => d.id === 'srq-batch')).toHaveLength(3))

    // Reverse order: live frame answered first, then follow-up repeat for the same id is skipped.
    socket2.frame({ id: 'srq-live-first', method: 'clarify.ask', params: { session_id: 'screen' } })
    expect(delivered.filter(d => d.id === 'srq-live-first')).toHaveLength(1)
    socket2.frame({ id: 'srq-live-first', method: 'clarify.ask', params: { session_id: 'screen' } })
    expect(delivered.filter(d => d.id === 'srq-live-first')).toHaveLength(1)
  })

  it.each([false, true])('re-delivers still-open question on session.resume/activate while hiding stale page repeats (replay_paging=%s)', async paging => {
    const { client, socket } = await dropped(paging ? { replay_paging: true } : {})
    let attached = false
    const settled: string[] = []
    let shown = 0
    const off = client.onRequest(req => {
      if (req.id !== 'srq-open') {
        return
      }
      shown += 1
      req.respond({ answer: attached ? 'accepted' : 'too-early' })
      if (attached) {
        settled.push(req.id)
      }
    })

    // Hello delivers srq-open before session.resume attaches the viewer; early write is not accepted.
    socket.frame({
      id: socket.of('client.hello')[0].id,
      result: {
        open_requests: [{ id: 'srq-open', method: 'clarify.ask', params: { session_id: 'screen' } }],
        per_session_replay: paging
          ? [page('screen', [delta('screen', 2, '2')], true, 4)]
          : [page('screen', [delta('screen', 2, '2')], false, 2)]
      }
    })
    await vi.waitFor(() => expect(shown).toBe(1))
    expect(settled).toEqual([])

    // Stale repeat from follow-up session.events.since (new server) or live frame stays hidden.
    if (paging) {
      await vi.waitFor(() => expect(socket.of('session.events.since')).toHaveLength(1))
      socket.frame({
        id: socket.of('session.events.since')[0].id,
        result: {
          ...page('screen', [delta('screen', 3, '3')], false, 4),
          open_requests: [{ id: 'srq-open', method: 'clarify.ask', params: { session_id: 'screen' } }]
        }
      })
    } else {
      const since = client.request('session.events.since', { session_id: 'screen', since_seq: 2 })
      await vi.waitFor(() => expect(socket.of('session.events.since')).toHaveLength(1))
      socket.frame({
        id: socket.of('session.events.since')[0].id,
        result: {
          ...page('screen', [], false, 2),
          open_requests: [{ id: 'srq-open', method: 'clarify.ask', params: { session_id: 'screen' } }]
        }
      })
      await since
    }
    socket.frame({ id: 'srq-open', method: 'clarify.ask', params: { session_id: 'screen' } })
    expect(shown).toBe(1)

    // Authoritative session.resume still reports srq-open: re-delivered and answerable.
    attached = true
    const resumed = client.request('session.resume', { session_id: 'screen' })
    await vi.waitFor(() => expect(socket.of('session.resume').length).toBeGreaterThanOrEqual(1))
    socket.frame({
      id: socket.of('session.resume').at(-1)!.id,
      result: { open_requests: [{ id: 'srq-open', method: 'clarify.ask', params: { session_id: 'screen' } }] }
    })
    await resumed
    expect(shown).toBe(2)
    expect(settled).toEqual(['srq-open'])
    const responses = socket.sent.filter(f => (f as unknown as { id?: string; result?: unknown }).id === 'srq-open' && 'result' in f)
    expect(responses).toHaveLength(2)

    // No-handler fail before attach is also cleared when session.activate reports it still open.
    off()
    let shownNoHandler = 0
    socket.frame({ id: 'srq-nh', method: 'clarify.ask', params: { session_id: 'screen' } })
    client.onRequest(req => {
      if (req.id === 'srq-nh') {
        shownNoHandler += 1
        req.respond({ answer: 'ok' })
      }
    })
    const activated = client.request('session.activate', { session_id: 'screen' })
    await vi.waitFor(() => expect(socket.of('session.activate')).toHaveLength(1))
    socket.frame({
      id: socket.of('session.activate')[0].id,
      result: { open_requests: [{ id: 'srq-nh', method: 'clarify.ask', params: { session_id: 'screen' } }] }
    })
    await activated
    expect(shownNoHandler).toBe(1)
  })

  it('keeps cursor moved by held live frames when a follow-up page fails so the next drop replays seq 4 once', async () => {
    const { client, gaps, seen, socket } = await dropped({ replay_paging: true })
    socket.frame({
      id: socket.of('client.hello')[0].id,
      result: { per_session_replay: [page('screen', [delta('screen', 2, '2')], true, 3)] }
    })
    await vi.waitFor(() => expect(socket.of('session.events.since')).toHaveLength(1))
    const barrier = client.sessionReplayBarrier('screen')
    // Held live frame moves cursor from 2 -> 3 while the follow-up page is in flight.
    socket.frame({ method: 'event', params: delta('screen', 3, '3') })
    socket.frame({ id: socket.of('session.events.since')[0].id, error: { code: 5001, message: 'storage_unavailable' } })
    await barrier
    expect(gaps).toEqual(['screen'])

    // Second drop: next hello must announce screen: 3 with e-screen, keep barrier, and deliver seq 4 once.
    client.invalidate('drop-2')
    const socket2 = await open(client, { replay_paging: true })
    const [hello2] = socket2.of('client.hello')
    expect(hello2.params.watermarks).toMatchObject({ screen: 3 })
    expect((hello2.params as { session_epochs?: Record<string, string> }).session_epochs?.screen).toBe('e-screen')
    expect(client.sessionReplayBarrier('screen')).toBeDefined()
    socket2.frame({
      id: hello2.id,
      result: { per_session_replay: [page('screen', [delta('screen', 4, '4')], false, 4)] }
    })
    await vi.waitFor(() => expect(seen.filter(s => s === 'screen:4')).toHaveLength(1))
    expect(seen.filter(s => s.startsWith('screen:'))).toEqual(['screen:1', 'screen:2', 'screen:3', 'screen:4'])
  })

  it.each(['not_found', 'stalled'] as const)('retires cursor on %s follow-up when held frames do not move it', async kind => {
    const { client, gaps, socket } = await dropped({ replay_paging: true })
    socket.frame({
      id: socket.of('client.hello')[0].id,
      result: { per_session_replay: [page('screen', [delta('screen', 2, '2')], true, 4)] }
    })
    await vi.waitFor(() => expect(socket.of('session.events.since')).toHaveLength(1))
    const barrier = client.sessionReplayBarrier('screen')
    // Stale duplicate frame (seq 2) must not move the cursor or prevent retirement.
    socket.frame({ method: 'event', params: delta('screen', 2, '2') })
    const req = socket.of('session.events.since')[0]
    socket.frame(
      kind === 'not_found'
        ? { id: req.id, error: { code: -32004, message: 'session not found', data: { code: 'not_found' } } }
        : { id: req.id, result: page('screen', [], true, 4) }
    )
    await barrier
    expect(gaps).toEqual(['screen'])

    client.invalidate('drop-2')
    const socket2 = await open(client, { replay_paging: true })
    expect(socket2.of('client.hello')[0].params.watermarks).not.toHaveProperty('screen')
    expect((socket2.of('client.hello')[0].params as { session_epochs?: Record<string, string> }).session_epochs?.screen).toBeUndefined()
  })

  it.each(['hello', 'page'] as const)('preserves held live frame cursor across snapshot_required on %s', async where => {
    const { client, socket } = await dropped({ replay_paging: true })
    const snapshot = { events: [], latest_seq: 5, more: false, replay_epoch: 'e-screen-2', session_id: 'screen', snapshot_required: true }
    if (where === 'hello') {
      socket.frame({ method: 'event', params: { ...delta('screen', 6, '6'), replay_epoch: 'e-screen-2' } })
      socket.frame({ id: socket.of('client.hello')[0].id, result: { per_session_replay: [snapshot] } })
    } else {
      socket.frame({
        id: socket.of('client.hello')[0].id,
        result: { per_session_replay: [page('screen', [delta('screen', 2, '2')], true, 5)] }
      })
      await vi.waitFor(() => expect(socket.of('session.events.since')).toHaveLength(1))
      socket.frame({ method: 'event', params: { ...delta('screen', 6, '6'), replay_epoch: 'e-screen-2' } })
      socket.frame({ id: socket.of('session.events.since')[0].id, result: snapshot })
    }
    await vi.waitFor(() => expect(client.getSeqWatermarks().screen).toBe(6))
    client.invalidate('drop-2')
    const socket2 = await open(client, { replay_paging: true })
    expect(socket2.of('client.hello')[0].params.watermarks).toMatchObject({ screen: 6 })
    expect((socket2.of('client.hello')[0].params as { session_epochs?: Record<string, string> }).session_epochs?.screen).toBe('e-screen-2')
  })
})
