import { beforeEach, describe, expect, it, vi } from 'vitest'

import { gatewayFailureKind } from './gateway-failure'
import { JsonRpcGatewayClient } from './json-rpc-gateway'

// An owner that serves `prompt.history.*` may or may not keep credential-shaped prompts out of it. An older
// owner has the methods and no filter: `add` stores every prompt and `list` serves the whole file, so a client
// asks only an owner whose `client.capabilities` answer says it filters. These tests count the frames the
// client really writes, not the calls it was asked to make.
const REFUSED = 'owner not known to filter prompt history'

class FakeWebSocket extends EventTarget {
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
    this.dispatchEvent(new CloseEvent('close'))
  }

  open(): void {
    this.readyState = 1
    this.dispatchEvent(new Event('open'))
  }

  serverFrame(frame: unknown): void {
    this.dispatchEvent(new MessageEvent('message', { data: JSON.stringify(frame) }))
  }

  requests(): Array<{ id: string; method: string; params: Record<string, unknown> }> {
    return this.sent.map(line => JSON.parse(line))
  }

  requestFor(method: string) {
    return this.requests().find(request => request.method === method)
  }

  history() {
    return this.requests().filter(request => request.method.startsWith('prompt.history.'))
  }

  answer(request: { id: string }, result: unknown): void {
    this.serverFrame({ jsonrpc: '2.0', id: request.id, result })
  }

  fail(request: { id: string }, code: number, message: string): void {
    this.serverFrame({ jsonrpc: '2.0', id: request.id, error: { code, message } })
  }
}

const sockets = () => FakeWebSocket.instances

const makeClient = () =>
  new JsonRpcGatewayClient({
    socketFactory: url => new FakeWebSocket(url) as unknown as WebSocket,
    heartbeatIntervalMs: 0,
    heartbeatDeadlineMs: 0,
    connectTimeoutMs: 1000
  })

const ready = {
  jsonrpc: '2.0',
  method: 'event',
  params: {
    type: 'gateway.ready',
    payload: { skin: {}, skin_etag: 'etag-1', change_events: true, heartbeat: false, replay_epoch: 'proc-1' }
  }
}

/** A socket that is open and has not sent `gateway.ready`: the window in which a native dial already sends. */
async function openOnly(client: JsonRpcGatewayClient) {
  const connected = client.connect('ws://owner')
  const socket = sockets().at(-1)!
  socket.open()
  await connected

  return socket
}

/** The ready frame, and then the point where this generation's `client.capabilities` probe waits for an answer. */
async function sendReady(socket: FakeWebSocket) {
  socket.serverFrame(ready)
  await vi.waitFor(() => expect(socket.requestFor('client.capabilities')).toBeTruthy())
}

/** One connection generation, up to the point where its `client.capabilities` probe is waiting for an answer. */
async function dial(client: JsonRpcGatewayClient) {
  const socket = await openOnly(client)
  await sendReady(socket)

  return socket
}

const announce = (socket: FakeWebSocket, capabilities: Record<string, unknown>) =>
  socket.answer(socket.requestFor('client.capabilities')!, { server_requests: [], ...capabilities })

/** One read that went through on `socket`, so that its owner's yes has been adopted. */
async function readThrough(client: JsonRpcGatewayClient, socket: FakeWebSocket) {
  const read = client.request('prompt.history.list', {})
  await vi.waitFor(() => expect(socket.history()).toHaveLength(1))
  socket.answer(socket.history()[0]!, { entries: [] })
  await read
}

/** A macrotask: an immediate refusal (microtasks only) would have settled by now. */
const tick = () => new Promise(resolve => setTimeout(resolve, 0))

describe('prompt history is asked only of an owner that says it filters', () => {
  beforeEach(() => {
    FakeWebSocket.instances = []
  })

  it('writes both methods to an owner that advertised the filter', async () => {
    const client = makeClient()
    const socket = await dial(client)
    announce(socket, { canonical_prompt_history_filter: true })

    const read = client.request('prompt.history.list', {})
    await vi.waitFor(() => expect(socket.history()).toHaveLength(1))
    socket.answer(socket.history()[0]!, { entries: ['a'] })
    await expect(read).resolves.toEqual({ entries: ['a'] })

    const write = client.request('prompt.history.add', { text: 'b' })
    await vi.waitFor(() => expect(socket.history()).toHaveLength(2))
    socket.answer(socket.history()[1]!, { ok: true, remembered: true })
    await expect(write).resolves.toEqual({ ok: true, remembered: true })
    client.close()
  })

  it.each([
    ['no field', { declines_not_shown: true }],
    ['the field false', { canonical_prompt_history_filter: false }]
  ])('writes neither method to an owner that answered with %s', async (_name, capabilities) => {
    const client = makeClient()
    const socket = await dial(client)
    announce(socket, capabilities)

    await expect(client.request('prompt.history.list', {})).rejects.toThrow(REFUSED)
    await expect(client.request('prompt.history.add', { text: 'secret' })).rejects.toThrow(REFUSED)
    expect(socket.history()).toEqual([])
    client.close()
  })

  it('writes neither method to an owner that has no client.capabilities at all', async () => {
    const client = makeClient()
    const socket = await dial(client)
    socket.fail(socket.requestFor('client.capabilities')!, -32601, 'unknown method: client.capabilities')

    await expect(client.request('prompt.history.list', {})).rejects.toThrow(REFUSED)
    expect(socket.history()).toEqual([])
    client.close()
  })

  it('waits for the answer, then decides: nothing is written before it', async () => {
    const client = makeClient()
    const socket = await dial(client)

    const early = client.request('prompt.history.list', {})
    await new Promise(resolve => setTimeout(resolve, 20))
    expect(socket.history()).toEqual([])

    announce(socket, { canonical_prompt_history_filter: true })
    await vi.waitFor(() => expect(socket.history()).toHaveLength(1))
    socket.answer(socket.history()[0]!, { entries: [] })
    await expect(early).resolves.toEqual({ entries: [] })
    client.close()
  })

  it('does not hold a request for any other method on the handshake', async () => {
    const client = makeClient()
    const socket = await dial(client)

    // The probe is still unanswered: only the two history methods wait for it.
    const other = client.request('commands.catalog', {})
    await vi.waitFor(() => expect(socket.requestFor('commands.catalog')).toBeTruthy())
    socket.answer(socket.requestFor('commands.catalog')!, { pairs: [] })
    await expect(other).resolves.toEqual({ pairs: [] })
    client.close()
  })

  it.each([
    ['says no', (socket: FakeWebSocket) => announce(socket, {})],
    [
      'refuses the probe',
      (socket: FakeWebSocket) =>
        socket.fail(socket.requestFor('client.capabilities')!, -32601, 'unknown method: client.capabilities')
    ]
  ])('follows the connection generation: a redial to an owner that %s closes the door again', async (_name, answer) => {
    const client = makeClient()
    const first = await dial(client)
    announce(first, { canonical_prompt_history_filter: true })
    await readThrough(client, first)

    client.invalidate('drop')
    const second = await dial(client)
    const waiting = client.request('prompt.history.add', { text: 'typed after the redial' })
    // A refused probe adopts nothing, so only the reset on attach keeps the first owner's yes out.
    answer(second)

    await expect(waiting).rejects.toThrow(REFUSED)
    expect(second.history()).toEqual([])
    client.close()
  })

  describe('between socket open and gateway.ready (a native dial already sends there)', () => {
    it('waits for the owner to answer, and sends on a yes', async () => {
      const client = makeClient()
      const socket = await openOnly(client)

      let settled = false
      const early = client.request('prompt.history.list', {})
      void early.then(
        () => (settled = true),
        () => (settled = true)
      )
      await tick()
      expect(settled).toBe(false)
      expect(socket.history()).toEqual([])

      await sendReady(socket)
      announce(socket, { canonical_prompt_history_filter: true })
      await vi.waitFor(() => expect(socket.history()).toHaveLength(1))
      socket.answer(socket.history()[0]!, { entries: ['a'] })
      await expect(early).resolves.toEqual({ entries: ['a'] })
      client.close()
    })

    it('waits, and then follows a no, even after an earlier owner said yes', async () => {
      const client = makeClient()
      const first = await dial(client)
      announce(first, { canonical_prompt_history_filter: true })
      await readThrough(client, first)

      client.invalidate('drop')
      const second = await openOnly(client)
      const early = client.request('prompt.history.add', { text: 'typed between open and ready' })
      await tick()
      expect(second.history()).toEqual([])

      await sendReady(second)
      announce(second, {})
      await expect(early).rejects.toThrow(REFUSED)
      expect(second.history()).toEqual([])
      client.close()
    })

    it('ends at the caller\'s own deadline when gateway.ready never comes', async () => {
      const client = makeClient()
      const socket = await openOnly(client)

      const refusal = await client.request('prompt.history.list', {}, 80).catch((error: unknown) => error)

      expect(gatewayFailureKind(refusal)).toBe('no_reply')
      expect(socket.history()).toEqual([])
      client.close()
    })

    it('ends at an abort of the caller', async () => {
      const client = makeClient()
      await openOnly(client)
      const controller = new AbortController()

      const early = client.request('prompt.history.list', {}, 5000, controller.signal)
      controller.abort()

      await expect(early).rejects.toMatchObject({ name: 'AbortError' })
      client.close()
    })

    it('follows a connection that replaced the one it waited on without a drop', async () => {
      const client = makeClient()
      const first = await openOnly(client)
      const early = client.request('prompt.history.list', {}, 5000)
      await tick()

      // A socket that is neither open nor connecting is replaced by the next connect() with no detach in between.
      first.readyState = 3
      const second = await openOnly(client)
      await tick()
      expect(second.history()).toEqual([])

      await sendReady(second)
      announce(second, { canonical_prompt_history_filter: true })
      await vi.waitFor(() => expect(second.history()).toHaveLength(1))
      second.answer(second.history()[0]!, { entries: ['b'] })
      await expect(early).resolves.toEqual({ entries: ['b'] })
      client.close()
    })

    it('ends when the connection drops while it waits', async () => {
      const client = makeClient()
      await openOnly(client)

      const early = client.request('prompt.history.list', {}, 5000)
      await tick()
      client.invalidate('drop')

      const refusal = await early.catch((error: unknown) => error)
      expect(gatewayFailureKind(refusal)).toBe('not_connected')
    })
  })

  it('adopts the answer of the folded client.hello handshake too (a reconnect with watermarks)', async () => {
    const folded = { ...ready, params: { ...ready.params, payload: { ...ready.params.payload, resumed_handshake: true } } }
    const client = makeClient()
    const first = await openOnly(client)
    // The first ready frame teaches the client that this backend serves the fold; a delta gives it a watermark.
    first.serverFrame(folded)
    first.serverFrame({ jsonrpc: '2.0', method: 'event', params: { type: 'message.delta', session_id: 's1', seq: 4 } })
    client.invalidate('drop')

    const second = await openOnly(client)
    const early = client.request('prompt.history.list', {})
    second.serverFrame(folded)
    await vi.waitFor(() => expect(second.requestFor('client.hello')).toBeTruthy())
    expect(second.requestFor('client.capabilities')).toBeUndefined()
    await tick()
    expect(second.history()).toEqual([])

    second.answer(second.requestFor('client.hello')!, {
      capabilities_result: { server_requests: [], canonical_prompt_history_filter: true },
      skin_etag: 'etag-1',
      open_requests: [],
      per_session_replay: [
        { session_id: 's1', events: [], latest_seq: 4, last_sequence: 4, epoch: 'proc-1', replay_epoch: 'proc-1', truncated: false, snapshot_required: false, count: 0 }
      ]
    })
    await vi.waitFor(() => expect(second.history()).toHaveLength(1))
    second.answer(second.history()[0]!, { entries: [] })
    await expect(early).resolves.toEqual({ entries: [] })
    client.close()
  })

  it('gives the send only what is left of the caller\'s deadline', async () => {
    vi.useFakeTimers()

    try {
      const client = makeClient()
      const socket = await dial(client)
      let reason: unknown

      const early = client.request('prompt.history.list', {}, 1000).catch((error: unknown) => (reason = error))
      await vi.advanceTimersByTimeAsync(600)
      announce(socket, { canonical_prompt_history_filter: true })
      await vi.advanceTimersByTimeAsync(0)
      expect(socket.history()).toHaveLength(1)

      // 600 ms went on the handshake, so the owner has 400 ms to answer, not a fresh 1000.
      await vi.advanceTimersByTimeAsync(399)
      expect(reason).toBeUndefined()
      await vi.advanceTimersByTimeAsync(2)
      await early
      expect(gatewayFailureKind(reason)).toBe('no_reply')
      client.close()
    } finally {
      vi.useRealTimers()
    }
  })

  it('refuses nothing as a transport failure: a refusal never asks a caller to redial', async () => {
    const client = makeClient()
    const socket = await dial(client)
    announce(socket, {})
    const states: string[] = []
    client.onState(state => states.push(state))

    const refusal = await client.request('prompt.history.list', {}).catch((error: unknown) => error)

    // Nothing is wrong with the link, so no reader of the error (reconnect, backoff, copy) sees a transport kind.
    expect(refusal).toBeInstanceOf(Error)
    expect(gatewayFailureKind(refusal)).toBeNull()
    expect(states.at(-1)).toBe('open')
    expect(sockets()).toHaveLength(1)
    client.close()
  })
})
