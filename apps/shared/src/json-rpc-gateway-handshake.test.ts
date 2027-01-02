import { beforeEach, describe, expect, it, vi } from 'vitest'

import type { CanonicalClientIdentity } from './gateway-contract.generated.js'
import { JsonRpcGatewayClient } from './json-rpc-gateway'

/**
 * Minimal EventTarget-based WebSocket stand-in, matching the replay suite's: the folded-handshake
 * tests drive real dispatch semantics and count the frames the client actually sends.
 */
class FakeWebSocket extends EventTarget {
  static OPEN = 1
  static instances: FakeWebSocket[] = []

  readyState = 0
  sent: string[] = []
  url: string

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
    this.dispatchEvent(new CloseEvent('close'))
  }

  open(): void {
    this.readyState = 1
    this.dispatchEvent(new Event('open'))
  }

  serverFrame(obj: unknown): void {
    this.dispatchEvent(new MessageEvent('message', { data: JSON.stringify(obj) }))
  }

  requests(): Array<{ id: string; method: string; params: Record<string, unknown> }> {
    return this.sent.map(line => JSON.parse(line) as { id: string; method: string; params: Record<string, unknown> })
  }

  requestFor(method: string) {
    return this.requests().find(request => request.method === method)
  }

  answer(request: { id: string }, result: unknown): void {
    this.serverFrame({ jsonrpc: '2.0', id: request.id, result })
  }

  fail(request: { id: string }, code: number, message: string): void {
    this.serverFrame({ jsonrpc: '2.0', id: request.id, error: { code, message } })
  }
}

let sockets: FakeWebSocket[]

/** A client that names itself (the Webapp/Desktop announce `client`), exposing what the handshake adopted. */
class IdentifiedClient extends JsonRpcGatewayClient {
  identity: CanonicalClientIdentity | null = null

  protected override clientIdentity(): CanonicalClientIdentity | null {
    return this.identity
  }

  backendCapabilitiesForTest() {
    return { clarifyBatch: this.backendClarifyBatch }
  }
}

const makeClient = () =>
  new IdentifiedClient({
    socketFactory: url => new FakeWebSocket(url) as unknown as WebSocket,
    heartbeatIntervalMs: 0,
    heartbeatDeadlineMs: 0,
    connectTimeoutMs: 1000
  })

/** A `gateway.ready` frame; `resumed` advertises the folded handshake (a session-authority socket). */
const readyFrame = (resumed: boolean, replayEpoch = 'proc-1') => ({
  jsonrpc: '2.0',
  method: 'event',
  params: {
    type: 'gateway.ready',
    payload: {
      skin: {},
      skin_etag: 'etag-1',
      change_events: true,
      heartbeat: false,
      replay_epoch: replayEpoch,
      resumed_handshake: resumed
    }
  }
})

/** Connect, learn the backend's handshake from its ready frame, watermark two sessions, reconnect. */
const reconnectWithWatermarks = async (client: JsonRpcGatewayClient, url = 'ws://x') => {
  const first = client.connect('ws://x')
  const firstSocket = sockets[sockets.length - 1]
  firstSocket.open()
  await first
  firstSocket.serverFrame(readyFrame(true))
  firstSocket.serverFrame({ jsonrpc: '2.0', method: 'event', params: { type: 'message.delta', session_id: 's1', seq: 4 } })
  firstSocket.serverFrame({ jsonrpc: '2.0', method: 'event', params: { type: 'message.delta', session_id: 's2', seq: 7 } })
  client.invalidate('drop')

  const second = client.connect(url)
  const socket = sockets[sockets.length - 1]
  socket.open()
  await second

  return socket
}

describe('JsonRpcGatewayClient folded post-upgrade handshake', () => {
  beforeEach(() => {
    FakeWebSocket.instances = []
    sockets = FakeWebSocket.instances as unknown as FakeWebSocket[]
  })

  it('folds capabilities + every session replay into ONE client.hello round trip', async () => {
    const client = makeClient()
    const socket = await reconnectWithWatermarks(client)

    // Nothing goes out before the ready frame (the fold's advertisement decides the first frame).
    expect(socket.requests()).toHaveLength(0)
    socket.serverFrame(readyFrame(true))

    await vi.waitFor(() => expect(socket.requestFor('client.hello')).toBeTruthy())

    const requests = socket.requests()
    expect(requests).toHaveLength(1)
    expect(requests[0].method).toBe('client.hello')
    expect(requests[0].params).toMatchObject({
      capabilities: { server_requests: true },
      replay_epoch: 'proc-1',
      watermarks: { s1: 4, s2: 7 }
    })
    // The legacy sequence's two other round trips are gone.
    expect(socket.requestFor('client.capabilities')).toBeUndefined()
    expect(socket.requestFor('session.events.since')).toBeUndefined()

    const barrier = client.sessionReplayBarrier('s1')
    const hello = socket.requestFor('client.hello')!
    socket.answer(hello, {
      capabilities_result: { server_requests: ['clarify'], declines_not_shown: true, canonical_clarify_batch: true },
      skin_etag: 'etag-1',
      open_requests: [],
      per_session_replay: [
        { session_id: 's1', events: [{ type: 'message.complete', session_id: 's1', seq: 6, payload: {} }], latest_seq: 6, last_sequence: 6, epoch: 'proc-1', replay_epoch: 'proc-1', truncated: false, snapshot_required: false, count: 1 },
        { session_id: 's2', events: [], latest_seq: 7, last_sequence: 7, epoch: 'proc-1', replay_epoch: 'proc-1', truncated: false, snapshot_required: false, count: 0 }
      ]
    })

    await expect(barrier).resolves.toBe(true)
    expect(client.getSeqWatermarks()).toEqual({ s1: 6, s2: 7 })
    expect(client.backendCapabilitiesForTest()).toEqual({ clarifyBatch: true })
    client.close()
  })

  it('declares the control-refusal fence once the owner advertises it', async () => {
    const client = makeClient()
    const socket = await reconnectWithWatermarks(client)

    socket.serverFrame(readyFrame(true))
    await vi.waitFor(() => expect(socket.requestFor('client.hello')).toBeTruthy())
    socket.answer(socket.requestFor('client.hello')!, {
      capabilities_result: { server_requests: [], declines_not_shown: true, control_refusal_generation: true },
      skin_etag: 'etag-1',
      open_requests: [],
      per_session_replay: []
    })

    // A call of its own, so an older owner that refuses the key loses only this frame.
    await client.waitForCapabilities()
    expect(socket.requests().filter(request =>
      request.method === 'client.capabilities' && request.params.control_refusal_generation === true
    )).toHaveLength(1)
    client.close()
  })

  it('declares no control-refusal fence to an owner that does not advertise it', async () => {
    const client = makeClient()
    const socket = await reconnectWithWatermarks(client)

    socket.serverFrame(readyFrame(true))
    await vi.waitFor(() => expect(socket.requestFor('client.hello')).toBeTruthy())
    socket.answer(socket.requestFor('client.hello')!, {
      capabilities_result: { server_requests: [], declines_not_shown: true },
      skin_etag: 'etag-1',
      open_requests: [],
      per_session_replay: []
    })

    await client.waitForCapabilities()
    expect(socket.requests().some(request => 'control_refusal_generation' in request.params)).toBe(false)
    client.close()
  })

  it('falls back to the legacy sequence on the SAME socket when the backend answers -32601', async () => {
    const client = makeClient()
    const socket = await reconnectWithWatermarks(client)
    const before = sockets.length

    socket.serverFrame(readyFrame(true))
    await vi.waitFor(() => expect(socket.requestFor('client.hello')).toBeTruthy())

    // A backend that advertised the fold but does not serve it.
    socket.fail(socket.requestFor('client.hello')!, -32601, 'unknown method: client.hello')

    await vi.waitFor(() => expect(socket.requests().filter(r => r.method === 'session.events.since')).toHaveLength(2))
    expect(sockets.length).toBe(before) // never a redial
    expect(socket.requestFor('client.capabilities')).toBeTruthy()

    const since = socket.requests().filter(r => r.method === 'session.events.since')
    expect(since.map(r => r.params)).toEqual([
      { session_id: 's1', last_seen: 4 },
      { session_id: 's2', last_seen: 7 }
    ])

    for (const request of since) {
      socket.answer(request, { events: [], latest_seq: 0, truncated: false, count: 0, epoch: 'proc-1' })
    }

    await expect(client.sessionReplayBarrier('s1')).resolves.toBe(true)
    client.close()
  })

  it('retires a fan-out cursor on receipt_missing and keeps it on storage_unavailable', async () => {
    const client = makeClient()
    const first = client.connect('ws://x')
    let socket = sockets[sockets.length - 1]
    socket.open()
    await first
    socket.serverFrame(readyFrame(false))
    socket.serverFrame({ jsonrpc: '2.0', method: 'event', params: { type: 'message.delta', session_id: 's1', seq: 4 } })
    socket.serverFrame({ jsonrpc: '2.0', method: 'event', params: { type: 'message.delta', session_id: 's2', seq: 7 } })
    client.invalidate('drop')

    const second = client.connect('ws://x')
    socket = sockets[sockets.length - 1]
    socket.open()
    await second

    await vi.waitFor(() =>
      expect(socket.requests().filter(request => request.method === 'session.events.since')).toHaveLength(2)
    )
    const since = socket.requests().filter(request => request.method === 'session.events.since')
    const requestFor = (sid: string) =>
      since.find(request => (request.params as { session_id?: string }).session_id === sid)!
    const s1Barrier = client.sessionReplayBarrier('s1')

    socket.serverFrame({
      jsonrpc: '2.0',
      id: requestFor('s1').id,
      error: { code: 4001, message: 'receipt_missing', data: { reason: 'receipt_missing' } }
    })
    socket.serverFrame({
      jsonrpc: '2.0',
      id: requestFor('s2').id,
      error: { code: 5001, message: 'storage_unavailable', data: { reason: 'storage_unavailable' } }
    })

    await expect(s1Barrier).resolves.toBe(true)
    // The purged session's missing receipt is terminal, so its cursor retires; the outage keeps s2's.
    await vi.waitFor(() => expect(client.getSeqWatermarks()).toEqual({ s2: 7 }))
    client.close()
  })

  it('keeps the legacy open-time fan-out for a backend that does not advertise the fold', async () => {
    const client = makeClient()
    const first = client.connect('ws://x')
    let socket = sockets[sockets.length - 1]
    socket.open()
    await first
    socket.serverFrame(readyFrame(false))
    socket.serverFrame({ jsonrpc: '2.0', method: 'event', params: { type: 'message.delta', session_id: 's1', seq: 3 } })
    client.invalidate('drop')

    const second = client.connect('ws://x')
    socket = sockets[sockets.length - 1]
    socket.open()
    await second

    // Requested at open, without waiting for a ready frame — unchanged from before the fold.
    await vi.waitFor(() => expect(socket.requestFor('session.events.since')).toBeTruthy())
    socket.serverFrame(readyFrame(false))
    expect(socket.requestFor('client.hello')).toBeUndefined()
    expect(socket.requestFor('client.capabilities')).toBeTruthy()
    client.close()
  })

  it('holds live frames racing the fold and dispatches them after the replayed window', async () => {
    const client = makeClient()
    const seen: number[] = []
    client.on('message.delta', event => seen.push(Number(event.seq)))

    const socket = await reconnectWithWatermarks(client)
    // The first generation's own live frames (s1:4, s2:7) dispatched as they arrived.
    expect(seen).toEqual([4, 7])
    socket.serverFrame(readyFrame(true))
    await vi.waitFor(() => expect(socket.requestFor('client.hello')).toBeTruthy())

    // Races the answer: parked behind the replay barrier, never dispatched ahead of the gap.
    socket.serverFrame({ jsonrpc: '2.0', method: 'event', params: { type: 'message.delta', session_id: 's1', seq: 9 } })
    expect(seen).toEqual([4, 7])

    const hello = socket.requestFor('client.hello')!
    socket.answer(hello, {
      capabilities_result: { server_requests: [] },
      skin_etag: '',
      open_requests: [],
      per_session_replay: [
        { session_id: 's1', events: [{ type: 'message.delta', session_id: 's1', seq: 5, payload: {} }], latest_seq: 5, last_sequence: 5, epoch: 'proc-1', replay_epoch: 'proc-1', truncated: false, snapshot_required: false, count: 1 },
        { session_id: 's2', events: [], latest_seq: 7, last_sequence: 7, epoch: 'proc-1', replay_epoch: 'proc-1', truncated: false, snapshot_required: false, count: 0 }
      ]
    })

    await vi.waitFor(() => expect(seen).toEqual([4, 7, 5, 9]))
    client.close()
  })

  it('skips a truncated window batched by the fold and advances past its head', async () => {
    const client = makeClient()
    const seen: number[] = []
    client.on('message.delta', event => seen.push(Number(event.seq)))

    const socket = await reconnectWithWatermarks(client)
    expect(seen).toEqual([4, 7])
    socket.serverFrame(readyFrame(true))
    await vi.waitFor(() => expect(socket.requestFor('client.hello')).toBeTruthy())

    const hello = socket.requestFor('client.hello')!
    socket.answer(hello, {
      capabilities_result: { server_requests: [] },
      skin_etag: '',
      open_requests: [],
      per_session_replay: [
        { session_id: 's1', events: [{ type: 'message.delta', session_id: 's1', seq: 40, payload: {} }], latest_seq: 40, last_sequence: 40, epoch: 'proc-1', replay_epoch: 'proc-1', truncated: true, snapshot_required: false, count: 1 },
        { session_id: 's2', events: [], latest_seq: 7, last_sequence: 7, epoch: 'proc-1', replay_epoch: 'proc-1', truncated: false, snapshot_required: false, count: 0 }
      ]
    })

    await expect(client.sessionReplayBarrier('s1')).resolves.toBe(true)
    await vi.waitFor(() => expect(client.getSeqWatermarks()).toEqual({ s1: 40, s2: 7 }))
    // The truncated window is skipped whole — the hole is never painted — but the cursor moved past it.
    expect(seen).toEqual([4, 7])
    client.close()
  })

  it('drops the cursor for a session the owner refused, and keeps it for one it did not', async () => {
    const client = makeClient()
    const socket = await reconnectWithWatermarks(client)
    socket.serverFrame(readyFrame(true))
    await vi.waitFor(() => expect(socket.requestFor('client.hello')).toBeTruthy())

    const hello = socket.requestFor('client.hello')!
    socket.answer(hello, {
      capabilities_result: { server_requests: [] },
      skin_etag: '',
      open_requests: [],
      per_session_replay: [
        { session_id: 's1', events: [], latest_seq: 0, last_sequence: 0, epoch: '', replay_epoch: '', truncated: false, snapshot_required: false, count: 0, error: 'not_found' },
        { session_id: 's2', events: [], latest_seq: 0, last_sequence: 0, epoch: '', replay_epoch: '', truncated: false, snapshot_required: false, count: 0, error: 'permission_denied' }
      ]
    })

    await expect(client.sessionReplayBarrier('s1')).resolves.toBe(true)
    expect(client.getSeqWatermarks()).toEqual({ s2: 7 })
    client.close()
  })

  it('retires a folded replay cursor on receipt_missing and keeps it on storage_unavailable', async () => {
    const client = makeClient()
    const socket = await reconnectWithWatermarks(client)
    socket.serverFrame(readyFrame(true))
    await vi.waitFor(() => expect(socket.requestFor('client.hello')).toBeTruthy())

    const hello = socket.requestFor('client.hello')!
    socket.answer(hello, {
      capabilities_result: { server_requests: [] },
      skin_etag: '',
      open_requests: [],
      per_session_replay: [
        { session_id: 's1', events: [], latest_seq: 0, last_sequence: 0, epoch: '', replay_epoch: '', truncated: false, snapshot_required: false, count: 0, error: 'receipt_missing' },
        { session_id: 's2', events: [], latest_seq: 0, last_sequence: 0, epoch: '', replay_epoch: '', truncated: false, snapshot_required: false, count: 0, error: 'storage_unavailable' }
      ]
    })

    await expect(client.sessionReplayBarrier('s1')).resolves.toBe(true)
    expect(client.getSeqWatermarks()).toEqual({ s2: 7 })
    client.close()
  })

  it('re-delivers the folded open_requests to the request handlers', async () => {
    const client = makeClient()
    const seen: string[] = []
    client.onRequest(request => {
      seen.push(request.method)

      return true
    })

    const socket = await reconnectWithWatermarks(client)
    socket.serverFrame(readyFrame(true))
    await vi.waitFor(() => expect(socket.requestFor('client.hello')).toBeTruthy())

    const hello = socket.requestFor('client.hello')!
    socket.answer(hello, {
      capabilities_result: { server_requests: ['approval'] },
      skin_etag: '',
      open_requests: [{ id: 'srq-1', method: 'approval', params: { session_id: 's1' } }],
      per_session_replay: []
    })

    await vi.waitFor(() => expect(seen).toEqual(['approval']))
    client.close()
  })

  it('adopts every capability the hello answer carries and still announces the client once', async () => {
    const client = makeClient()
    client.identity = { name: 'hermes-webapp', kind: 'webapp' }
    const socket = await reconnectWithWatermarks(client)
    socket.serverFrame(readyFrame(true))
    await vi.waitFor(() => expect(socket.requestFor('client.hello')).toBeTruthy())

    // The label follows the hello in a call of its own, exactly as it follows the capabilities probe.
    await vi.waitFor(() => expect(socket.requestFor('client.capabilities')?.params).toEqual({ client: { name: 'hermes-webapp', kind: 'webapp' } }))
    expect(socket.requestFor('client.hello')?.params.capabilities).toEqual({
      server_requests: true,
      client: { name: 'hermes-webapp', kind: 'webapp' }
    })
    expect(socket.requests().filter(r => r.method === 'client.capabilities')).toHaveLength(1)

    let settled = false
    void client.waitForCapabilities().then(() => {
      settled = true
    })
    await Promise.resolve()
    expect(settled).toBe(false)

    socket.answer(socket.requestFor('client.hello')!, {
      capabilities_result: {
        server_requests: [],
        declines_not_shown: true,
        canonical_clarify_batch: true,
        client_activity: true,
        client_activity_connection: true,
        project_sessions_paging: true
      },
      skin_etag: '',
      open_requests: [],
      per_session_replay: []
    })

    await vi.waitFor(() => expect(settled).toBe(true))
    expect(client.clientActivity).toBe(true)
    expect(client.clientActivityConnection).toBe(true)
    expect(client.projectSessionsPaging).toBe(true)
    expect(client.backendCapabilitiesForTest()).toEqual({ clarifyBatch: true })
    client.close()
  })

  it('keeps the client label and the capability flags on the -32601 fallback', async () => {
    const client = makeClient()
    client.identity = { name: 'hermes-desktop', kind: 'desktop' }
    const socket = await reconnectWithWatermarks(client)
    socket.serverFrame(readyFrame(true))
    await vi.waitFor(() => expect(socket.requestFor('client.hello')).toBeTruthy())
    socket.fail(socket.requestFor('client.hello')!, -32601, 'unknown method: client.hello')

    await vi.waitFor(() =>
      expect(socket.requests().filter(r => r.method === 'client.capabilities').map(r => r.params)).toEqual(
        expect.arrayContaining([{ client: { name: 'hermes-desktop', kind: 'desktop' } }, { server_requests: true }])
      )
    )
    const probe = socket.requests().find(r => r.method === 'client.capabilities' && r.params.server_requests === true)!
    socket.answer(probe, { server_requests: [], client_activity: true, project_sessions_paging: true })
    await client.waitForCapabilities()
    expect(client.clientActivity).toBe(true)
    // A session-only backend never advertises a connection-level record.
    expect(client.clientActivityConnection).toBe(false)
    expect(client.projectSessionsPaging).toBe(true)
    client.close()
    expect(client.clientActivityConnection).toBe(false)
  })

  it('sends no watermarks in the hello when the open-time fan-out already asked for them', async () => {
    const client = makeClient()
    // The fold was learned on ws://x; ws://y is a different backend, so its reconnect fans out at open.
    const socket = await reconnectWithWatermarks(client, 'ws://y')
    await vi.waitFor(() => expect(socket.requests().filter(r => r.method === 'session.events.since')).toHaveLength(2))
    socket.serverFrame(readyFrame(true))
    await vi.waitFor(() => expect(socket.requestFor('client.hello')).toBeTruthy())
    expect(socket.requestFor('client.hello')!.params.watermarks).toEqual({})
    client.close()
  })

  it('arms the fold on a reconnect whose dial carries a fresh one-use ticket and native_dial nonce', async () => {
    const client = makeClient()
    const first = client.connect('ws://x/api/ws?native_dial=11111111-1111-4111-8111-111111111111&ticket=one')
    const firstSocket = sockets[sockets.length - 1]
    firstSocket.open()
    await first
    firstSocket.serverFrame(readyFrame(true))
    firstSocket.serverFrame({ jsonrpc: '2.0', method: 'event', params: { type: 'message.delta', session_id: 's1', seq: 4 } })
    client.invalidate('drop')

    const second = client.connect('ws://x/api/ws?native_dial=22222222-2222-4222-8222-222222222222&ticket=two')
    const socket = sockets[sockets.length - 1]
    socket.open()
    await second

    expect(socket.requests()).toHaveLength(0)
    socket.serverFrame(readyFrame(true))
    await vi.waitFor(() => expect(socket.requestFor('client.hello')?.params.watermarks).toEqual({ s1: 4 }))
    expect(socket.requestFor('session.events.since')).toBeUndefined()
    client.close()
  })

  it('keeps browser and native dial modes distinct when deciding whether to arm the fold', async () => {
    const client = makeClient()
    const first = client.connect('ws://x/api/ws?native_dial=browser&ticket=one')
    const firstSocket = sockets[sockets.length - 1]
    firstSocket.open()
    await first
    firstSocket.serverFrame(readyFrame(true))
    firstSocket.serverFrame({ jsonrpc: '2.0', method: 'event', params: { type: 'message.delta', session_id: 's1', seq: 4 } })
    client.invalidate('drop')

    const second = client.connect('ws://x/api/ws?native_dial=22222222-2222-4222-8222-222222222222&ticket=two')
    const socket = sockets[sockets.length - 1]
    socket.open()
    await second

    await vi.waitFor(() => expect(socket.requests().filter(r => r.method === 'session.events.since')).toHaveLength(1))
    socket.serverFrame(readyFrame(true))
    await vi.waitFor(() => expect(socket.requestFor('client.hello')).toBeTruthy())
    expect(socket.requestFor('client.hello')!.params.watermarks).toEqual({})
    client.close()
  })

  it('releases every held barrier and keeps live frames flowing when a replay listener throws', async () => {
    const client = makeClient()
    const seen: string[] = []
    client.on('message.delta', event => {
      seen.push(`${event.session_id}:${event.seq}`)

      if (event.session_id === 's1' && event.seq === 5) {
        throw new Error('listener boom during replay')
      }
    })

    const socket = await reconnectWithWatermarks(client)
    const barrierS1 = client.sessionReplayBarrier('s1')
    const barrierS2 = client.sessionReplayBarrier('s2')

    socket.serverFrame(readyFrame(true))
    await vi.waitFor(() => expect(socket.requestFor('client.hello')).toBeTruthy())

    // Live frame racing the fold for s2 must still flush after s1's listener throws.
    socket.serverFrame({ jsonrpc: '2.0', method: 'event', params: { type: 'message.delta', session_id: 's2', seq: 9 } })

    const hello = socket.requestFor('client.hello')!
    socket.answer(hello, {
      capabilities_result: { server_requests: [] },
      skin_etag: '',
      open_requests: [],
      per_session_replay: [
        { session_id: 's1', events: [{ type: 'message.delta', session_id: 's1', seq: 5, payload: {} }], latest_seq: 5, last_sequence: 5, epoch: 'proc-1', replay_epoch: 'proc-1', truncated: false, snapshot_required: false, count: 1 },
        { session_id: 's2', events: [{ type: 'message.delta', session_id: 's2', seq: 8, payload: {} }], latest_seq: 8, last_sequence: 8, epoch: 'proc-1', replay_epoch: 'proc-1', truncated: false, snapshot_required: false, count: 1 }
      ]
    })

    await expect(barrierS1).resolves.toBe(true)
    await expect(barrierS2).resolves.toBe(true)
    expect(client.sessionReplayBarrier('s1')).toBeUndefined()
    expect(client.sessionReplayBarrier('s2')).toBeUndefined()

    // Subsequent live frames on both sessions must dispatch immediately, not park behind a stuck hold.
    socket.serverFrame({ jsonrpc: '2.0', method: 'event', params: { type: 'message.delta', session_id: 's1', seq: 10 } })
    socket.serverFrame({ jsonrpc: '2.0', method: 'event', params: { type: 'message.delta', session_id: 's2', seq: 11 } })

    expect(seen).toEqual(['s1:4', 's2:7', 's1:5', 's2:8', 's2:9', 's1:10', 's2:11'])
    client.close()
  })

  it('fans out on the same socket when a fold-armed reconnect never sees a ready frame', async () => {
    const client = makeClient()
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] })

    try {
      const socket = await reconnectWithWatermarks(client)
      expect(socket.requests()).toHaveLength(0)
      vi.advanceTimersByTime(10_000)
      expect(socket.requests().filter(r => r.method === 'session.events.since').map(r => r.params)).toEqual([
        { session_id: 's1', last_seen: 4 },
        { session_id: 's2', last_seen: 7 }
      ])
    } finally {
      vi.useRealTimers()
      client.close()
    }
  })

  it('uses clientIdentitySync in client.hello without blocking on async clientIdentity and notifies onCapabilitiesChange', async () => {
    let resolveAsync: (value: CanonicalClientIdentity) => void = () => undefined

    class AsyncIdentityClient extends JsonRpcGatewayClient {
      protected override clientIdentitySync(): CanonicalClientIdentity {
        return { kind: 'desktop', name: 'hermes-desktop' }
      }

      protected override clientIdentity(): Promise<CanonicalClientIdentity> {
        return new Promise(resolve => {
          resolveAsync = resolve
        })
      }
    }

    const client = new AsyncIdentityClient({
      socketFactory: url => new FakeWebSocket(url) as unknown as WebSocket,
      heartbeatIntervalMs: 0,
      heartbeatDeadlineMs: 0,
      connectTimeoutMs: 1000
    })

    const onCap = vi.fn()
    const offCap = client.onCapabilitiesChange(onCap)
    const connected = client.connect('ws://x')
    const socket = sockets[sockets.length - 1]
    socket.open()
    await connected
    socket.serverFrame(readyFrame(true))

    const hello = socket.requestFor('client.hello')
    expect(hello?.params.capabilities).toEqual({
      server_requests: true,
      client: { kind: 'desktop', name: 'hermes-desktop' }
    })
    // Async version has not settled yet, so client.capabilities has not been sent yet.
    expect(socket.requestFor('client.capabilities')).toBeUndefined()

    socket.answer(hello!, {
      capabilities_result: { server_requests: [], client_activity: true, client_activity_connection: true },
      skin_etag: '',
      open_requests: [],
      per_session_replay: []
    })
    await vi.waitFor(() => expect(onCap).toHaveBeenCalledTimes(1))

    // Once the async version resolves, client.capabilities announces the versioned identity.
    resolveAsync({ kind: 'desktop', name: 'hermes-desktop', version: '0.25.0' })
    await vi.waitFor(() =>
      expect(socket.requestFor('client.capabilities')?.params).toEqual({
        client: { kind: 'desktop', name: 'hermes-desktop', version: '0.25.0' }
      })
    )

    offCap()
    client.close()
  })
})
