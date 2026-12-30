import { describe, expect, it, vi } from 'vitest'

import { JSON_RPC_SESSION_NOT_SHOWN, JsonRpcGatewayError, JsonRpcRequestChannel, type JsonRpcTransport } from './json-rpc-channel.js'

const spyTransport = () => {
  const sent: string[] = []
  const transport: JsonRpcTransport = { send: text => void sent.push(text) }

  return { sent, transport, last: () => JSON.parse(sent.at(-1) ?? '{}') as { id: string; method: string } }
}

describe('JsonRpcRequestChannel', () => {
  it.each(['desktop', 'tui'] as const)('only submits %s formatting to an opted-in gateway on this socket', async replySurface => {
    const channel = new JsonRpcRequestChannel({ replySurface })
    const { transport, last } = spyTransport()
    const ready = (payload: object) => {
      channel.attach(transport)
      channel.handleFrame(JSON.stringify({ method: 'event', params: { type: 'gateway.ready', payload } }))
      channel.handleFrame(JSON.stringify({ id: last().id, result: {} }))
    }
    const send = async (method: string, params: Record<string, unknown> = {}) => {
      const pending = channel.request(method, params)
      const frame = last()

      channel.handleFrame(JSON.stringify({ id: frame.id, result: {} }))
      await pending

      return frame
    }

    ready({ reply_surface: true })
    expect(await send('prompt.submit')).toMatchObject({ params: { surface: replySurface } })
    expect(await send('prompt.replace_queued')).toMatchObject({ params: { surface: replySurface } })
    for (const surface of ['hud', 'voice-live']) {
      expect(await send('prompt.submit', { surface })).toMatchObject({ params: { surface } })
    }
    expect(await send('session.resume')).not.toHaveProperty('params.surface')
    ready({})
    expect(await send('prompt.submit')).not.toHaveProperty('params.surface')
  })

  it('sends hud_origin only to a gateway that advertised it on this socket', async () => {
    const channel = new JsonRpcRequestChannel()
    const { transport, last } = spyTransport()
    const live = { hud_origin: true, surface: 'voice-live' }

    for (const [payload, sent] of [
      [{ hud_origin: true }, live],
      [{}, { surface: 'voice-live' }]
    ] as const) {
      channel.attach(transport)
      channel.handleFrame(JSON.stringify({ method: 'event', params: { type: 'gateway.ready', payload } }))
      channel.handleFrame(JSON.stringify({ id: last().id, result: {} }))
      const pending = channel.request('prompt.submit', live)
      expect(last()).toMatchObject({ params: sent })
      expect('hud_origin' in (last() as unknown as { params: object }).params).toBe('hud_origin' in sent)
      channel.handleFrame(JSON.stringify({ id: last().id, result: {} }))
      await pending
    }
  })

  it('routes responses to the pending call and keeps JSON-RPC code/data on errors', async () => {
    const events: string[] = []
    const channel = new JsonRpcRequestChannel({ onEvent: ev => void events.push(ev.type), requestIdPrefix: 'x' })
    const { transport, last } = spyTransport()

    channel.attach(transport)

    const ok = channel.request<{ ok: boolean }>('session.create', { cols: 80 })
    const okId = last().id
    const failing = channel.request('projects.create')
    const failId = last().id

    expect(okId).toBe('x1')
    channel.handleFrame(JSON.stringify({ id: okId, jsonrpc: '2.0', result: { ok: true } }))
    channel.handleFrame(
      JSON.stringify({
        error: { code: -32601, data: { method: 'projects.create' }, message: 'unknown method: projects.create' },
        id: failId,
        jsonrpc: '2.0'
      })
    )
    channel.handleFrame(JSON.stringify({ jsonrpc: '2.0', method: 'event', params: { type: 'session.info', payload: {} } }))
    // Non-JSON and unknown ids are ignored, never thrown.
    expect(channel.handleFrame('not json')).toBeNull()
    channel.handleFrame(JSON.stringify({ id: 'never-sent', jsonrpc: '2.0', result: 1 }))

    await expect(ok).resolves.toEqual({ ok: true })
    const error = (await failing.catch((e: unknown) => e)) as JsonRpcGatewayError

    expect(error).toBeInstanceOf(JsonRpcGatewayError)
    expect(error.code).toBe(-32601)
    expect(error.data).toEqual({ method: 'projects.create' })
    expect(events).toEqual(['session.info'])
  })

  // A stdout line that parses to a non-object used to reach `frame.id` and
  // throw out of the readline handler (uncaughtException in the Ink process).
  it.each(['null', '42', '"str"', 'true'])('ignores the non-object JSON line %s without throwing', text => {
    const events: string[] = []
    const channel = new JsonRpcRequestChannel({ onEvent: ev => void events.push(ev.type) })

    channel.attach(spyTransport().transport)

    expect(() => channel.handleFrame(text)).not.toThrow()
    expect(channel.handleFrame(text)).toBeNull()
    expect(events).toEqual([])
  })

  it('detach fails every in-flight call and a per-call timeout names the method', async () => {
    vi.useFakeTimers()

    try {
      const channel = new JsonRpcRequestChannel({ requestTimeoutMs: 60_000 })
      const { transport } = spyTransport()

      channel.attach(transport)

      const slow = expect(channel.request('a.slow', {}, 1_000)).rejects.toThrow('request timed out after 1s: a.slow')
      const untilDetach = channel.request('b.wait')

      await vi.advanceTimersByTimeAsync(1_000)
      await slow

      channel.detach(new Error('gateway exited (1)'))
      await expect(untilDetach).rejects.toThrow('gateway exited (1)')
      await expect(channel.request('c.after')).rejects.toThrow('gateway not connected')
    } finally {
      vi.useRealTimers()
    }
  })

  it("'any-inbound' liveness (desktop/web): pings while frames keep arriving and reports a silent transport", async () => {
    vi.useFakeTimers()

    try {
      const failures: string[] = []

      const channel = new JsonRpcRequestChannel({
        heartbeatDeadlineMs: 300,
        heartbeatIntervalMs: 100,
        heartbeatLiveness: 'any-inbound',
        onHeartbeatFailure: e => void failures.push(e.message)
      })

      const { sent, transport } = spyTransport()

      channel.attach(transport)
      channel.startHeartbeat()

      for (let i = 0; i < 6; i++) {
        await vi.advanceTimersByTimeAsync(100)
        channel.handleFrame(JSON.stringify({ jsonrpc: '2.0', method: 'event', params: { type: 'status.update' } }))
      }

      expect(sent.filter(f => f.includes('gateway.ping')).length).toBeGreaterThanOrEqual(5)
      expect(failures).toEqual([])

      await vi.advanceTimersByTimeAsync(400)
      expect(failures).toHaveLength(1)
      // Failure stops the timer: no further pings after the report.
      const pings = sent.length
      await vi.advanceTimersByTimeAsync(500)
      expect(sent.length).toBe(pings)
    } finally {
      vi.useRealTimers()
    }
  })

  // A renderer stall (frozen window, intensive throttling, OS suspend) delays
  // both the tick and the pong it is waiting for. The first tick after the
  // stall must probe again instead of reading the local gap as peer silence.
  it('a tick that ran a stall late gives the peer one probe before failing', async () => {
    vi.useFakeTimers()

    try {
      const failures: string[] = []

      const channel = new JsonRpcRequestChannel({
        heartbeatDeadlineMs: 300,
        heartbeatIntervalMs: 100,
        heartbeatLiveness: 'any-inbound',
        onHeartbeatFailure: e => void failures.push(e.message)
      })

      const { sent, transport } = spyTransport()

      channel.attach(transport)
      channel.startHeartbeat()

      const pings = () =>
        sent.map(f => JSON.parse(f) as { id: string; method: string }).filter(f => f.method === 'gateway.ping')

      // One tick on schedule: the ping goes out and its pong is never read.
      await vi.advanceTimersByTimeAsync(100)
      expect(pings()).toHaveLength(1)

      // The renderer stalls 500 ms: the callback runs once with a stale clock,
      // past the 300 ms deadline. That gap is local, so it re-probes.
      vi.setSystemTime(Date.now() + 500)
      await vi.advanceTimersByTimeAsync(100)
      expect(pings()).toHaveLength(2)
      expect(failures).toEqual([])

      // The fresh probe goes unanswered on schedule: one window, then the
      // transport is dead. The grace is not renewable.
      await vi.advanceTimersByTimeAsync(100)
      expect(failures).toHaveLength(1)
    } finally {
      vi.useRealTimers()
    }
  })

  // The computer's clock can be set back (NTP correction, a wrong time zone fixed by hand). Silence is an
  // elapsed time, so the verdict must land when it would have without the step.
  it('a computer clock set back an hour does not delay noticing a dead transport', async () => {
    vi.useFakeTimers()

    try {
      const noticedAfter = async (clockStepMs: number) => {
        const failures: string[] = []
        const channel = new JsonRpcRequestChannel({
          heartbeatDeadlineMs: 45_000,
          heartbeatIntervalMs: 15_000,
          heartbeatLiveness: 'any-inbound',
          onHeartbeatFailure: e => void failures.push(e.message)
        })
        const { transport, last } = spyTransport()

        channel.attach(transport)
        channel.startHeartbeat()
        await vi.advanceTimersByTimeAsync(15_000)
        channel.handleFrame(JSON.stringify({ jsonrpc: '2.0', id: last().id, result: {} }))
        // The transport is dead from here on.
        vi.setSystemTime(Date.now() + clockStepMs)

        for (let seconds = 1; seconds <= 4_000; seconds++) {
          await vi.advanceTimersByTimeAsync(1_000)

          if (failures.length) {
            return seconds
          }
        }

        return null
      }

      expect(await noticedAfter(-3_600_000)).toBe(await noticedAfter(0))
    } finally {
      vi.useRealTimers()
    }
  })

  // 'response' mode itself stays available (explicit opt-in): a caller that
  // wants only a pong (or a response to its own request) to prove the
  // backend can answer keeps that stricter contract.
  it("'response' liveness (explicit opt-in): unanswered pings fail the heartbeat even while deltas stream", async () => {
    // unchanged semantics for any caller that still chooses 'response'
    vi.useFakeTimers()

    try {
      const failures: string[] = []

      const channel = new JsonRpcRequestChannel({
        heartbeatDeadlineMs: 300,
        heartbeatIntervalMs: 100,
        onHeartbeatFailure: e => void failures.push(e.message)
      })

      const { sent, transport } = spyTransport()

      channel.attach(transport)
      channel.startHeartbeat()

      const pingIds = () =>
        sent.map(f => JSON.parse(f) as { id: string; method: string }).filter(f => f.method === 'gateway.ping').map(f => f.id)

      // Pongs arrive: alive well past the deadline.
      for (let i = 0; i < 6; i++) {
        await vi.advanceTimersByTimeAsync(100)
        channel.handleFrame(JSON.stringify({ id: pingIds().at(-1), jsonrpc: '2.0', result: { ok: true } }))
      }

      expect(failures).toEqual([])

      // A response to one of our own requests also counts.
      const call = channel.request('session.list')
      const callId = (JSON.parse(sent.at(-1)!) as { id: string }).id

      await vi.advanceTimersByTimeAsync(250)
      channel.handleFrame(JSON.stringify({ id: callId, jsonrpc: '2.0', result: [] }))
      await call
      await vi.advanceTimersByTimeAsync(100)
      expect(failures).toEqual([])

      // Deltas keep streaming but no ping is answered → dead.
      for (let i = 0; i < 4; i++) {
        await vi.advanceTimersByTimeAsync(100)
        channel.handleFrame(JSON.stringify({ jsonrpc: '2.0', method: 'event', params: { type: 'message.delta', payload: {} } }))
      }

      expect(failures).toHaveLength(1)
    } finally {
      vi.useRealTimers()
    }
  })

  // Server→client requests (tui_gateway/server_requests.py): the backend asks,
  // the client answers with a RESPONSE frame carrying the same id.
  it('advertises server-request support once per gateway.ready and shrugs off an older backend', () => {
    // A backend that never hears client.capabilities treats a WebSocket client as a build older than
    // server→client requests and fails every clarify/approval for it at once (tui_gateway/server_requests.py).
    const channel = new JsonRpcRequestChannel({ requestIdPrefix: 'c' })
    const { sent, transport, last } = spyTransport()

    channel.attach(transport)
    channel.handleFrame(JSON.stringify({ jsonrpc: '2.0', method: 'event', params: { type: 'session.info', session_id: 's' } }))
    expect(sent).toHaveLength(0)

    channel.handleFrame(JSON.stringify({ jsonrpc: '2.0', method: 'event', params: { type: 'gateway.ready', payload: {} } }))
    expect(sent).toHaveLength(1)
    expect(JSON.parse(sent[0])).toMatchObject({ method: 'client.capabilities', params: { server_requests: true } })

    // An older backend answers -32601: nothing rejects out of the channel.
    channel.handleFrame(JSON.stringify({ error: { code: -32601, message: 'unknown method' }, id: last().id, jsonrpc: '2.0' }))
    expect(sent).toHaveLength(1)
  })

  it('says it is the local Desktop first on the socket, in a call of its own', () => {
    let local = true
    const channel = new JsonRpcRequestChannel({ desktopLocal: () => local, requestIdPrefix: 'c' })
    const { sent, transport } = spyTransport()
    const params = () => sent.map(frame => JSON.parse(frame).params)

    channel.attach(transport)
    void channel.request('onboarding.state', { assume_fresh: true }).catch(() => undefined)
    channel.handleFrame(JSON.stringify({ jsonrpc: '2.0', method: 'event', params: { type: 'gateway.ready', payload: {} } }))
    expect(params()).toEqual([{ desktop_local: true }, { assume_fresh: true }, { server_requests: true }])

    local = false
    channel.attach(spyTransport().transport)
    expect(params()).toHaveLength(3)
  })

  it('announces which client it is in a call of its own after server_requests, once per connection', async () => {
    const client = { kind: 'desktop', name: 'hermes-desktop', version: '2.1.0' }
    const errors: unknown[] = []

    const channel = new JsonRpcRequestChannel({
      clientIdentity: () => client,
      desktopLocal: () => true,
      onUncorrelatedError: error => errors.push(error),
      requestIdPrefix: 'c'
    })

    const ready = JSON.stringify({ jsonrpc: '2.0', method: 'event', params: { payload: {}, type: 'gateway.ready' } })

    const settle = async () => {
      await Promise.resolve()
      await Promise.resolve()
    }

    for (let generation = 0; generation < 2; generation += 1) {
      const { sent, transport } = spyTransport()
      const frames = () => sent.map(frame => JSON.parse(frame) as { id: string; method: string; params: unknown })

      channel.attach(transport)
      // The label is ready before gateway.ready: it still waits for server_requests.
      await settle()
      channel.handleFrame(ready)
      await settle()
      channel.handleFrame(ready)
      await settle()
      expect(frames().map(frame => frame.params)).toEqual([
        { desktop_local: true },
        { server_requests: true },
        { client },
        { server_requests: true }
      ])

      // An older backend refuses the unknown param for this one call; that is swallowed and the socket goes on.
      for (const frame of frames()) {
        channel.handleFrame(
          JSON.stringify(
            'client' in (frame.params as object)
              ? { error: { code: 4000, message: 'invalid params for client.capabilities: client' }, id: frame.id, jsonrpc: '2.0' }
              : { id: frame.id, jsonrpc: '2.0', result: {} }
          )
        )
      }
    }

    expect(errors).toEqual([])

    const plain = spyTransport()
    const quiet = new JsonRpcRequestChannel({ requestIdPrefix: 'p' })
    quiet.attach(plain.transport)
    quiet.handleFrame(ready)
    await settle()
    expect(plain.sent.map(frame => (JSON.parse(frame) as { params: unknown }).params)).toEqual([{ server_requests: true }])
  })

  it('allows announceClient to retry on a later gateway.ready after a failed client.capabilities call', async () => {
    const client = { kind: 'desktop', name: 'hermes-desktop', version: '2.1.0' }
    const channel = new JsonRpcRequestChannel({ clientIdentity: () => client, requestIdPrefix: 'r' })
    const ready = JSON.stringify({ jsonrpc: '2.0', method: 'event', params: { payload: {}, type: 'gateway.ready' } })
    const { sent, transport } = spyTransport()
    const clientFrames = () =>
      sent
        .map(line => JSON.parse(line) as { id: string; method: string; params: Record<string, unknown> })
        .filter(frame => frame.method === 'client.capabilities' && 'client' in frame.params)

    channel.attach(transport)
    channel.handleFrame(ready)
    await Promise.resolve()
    await Promise.resolve()
    expect(clientFrames()).toHaveLength(1)

    // Reject the first announcement (e.g. transient restart refusal): must not permanently latch announcedTo.
    channel.handleFrame(
      JSON.stringify({ id: clientFrames()[0].id, jsonrpc: '2.0', error: { code: 4503, message: 'restarting' } })
    )
    await Promise.resolve()
    await Promise.resolve()

    channel.handleFrame(ready)
    await Promise.resolve()
    await Promise.resolve()
    expect(clientFrames()).toHaveLength(2)

    // Once accepted, a subsequent ready on the same transport does not re-announce.
    channel.handleFrame(JSON.stringify({ id: clientFrames()[1].id, jsonrpc: '2.0', result: {} }))
    await Promise.resolve()
    channel.handleFrame(ready)
    await Promise.resolve()
    await Promise.resolve()
    expect(clientFrames()).toHaveLength(2)
  })

  it('invokes onCapabilitiesChange when clientActivity or clientActivityConnection flips to true', async () => {
    const onCapabilitiesChange = vi.fn()
    const channel = new JsonRpcRequestChannel({ onCapabilitiesChange, requestIdPrefix: 'c' })
    const ready = () =>
      channel.handleFrame(JSON.stringify({ jsonrpc: '2.0', method: 'event', params: { payload: {}, type: 'gateway.ready' } }))
    const first = spyTransport()

    channel.attach(first.transport)
    ready()
    channel.handleFrame(JSON.stringify({ id: first.last().id, jsonrpc: '2.0', result: { server_requests: [] } }))
    await Promise.resolve()
    expect(onCapabilitiesChange).not.toHaveBeenCalled()

    // Flipping client_activity false -> true triggers once.
    ready()
    channel.handleFrame(
      JSON.stringify({ id: first.last().id, jsonrpc: '2.0', result: { client_activity: true, server_requests: [] } })
    )
    await Promise.resolve()
    expect(onCapabilitiesChange).toHaveBeenCalledTimes(1)

    // Same true flags do not re-fire.
    ready()
    channel.handleFrame(
      JSON.stringify({ id: first.last().id, jsonrpc: '2.0', result: { client_activity: true, server_requests: [] } })
    )
    await Promise.resolve()
    expect(onCapabilitiesChange).toHaveBeenCalledTimes(1)

    // Flipping client_activity_connection false -> true triggers again.
    ready()
    channel.handleFrame(
      JSON.stringify({
        id: first.last().id,
        jsonrpc: '2.0',
        result: { client_activity: true, client_activity_connection: true, server_requests: [] }
      })
    )
    await Promise.resolve()
    expect(onCapabilitiesChange).toHaveBeenCalledTimes(2)
  })

  it('waits for the capabilities answer also when asked before the ready frame, on whichever connection sends it', async () => {
    const channel = new JsonRpcRequestChannel({ requestIdPrefix: 'c' })
    const { last, transport } = spyTransport()
    channel.attach(spyTransport().transport)
    const paging = channel.waitForCapabilities().then(() => channel.projectSessionsPaging)
    channel.attach(transport)

    channel.handleFrame(JSON.stringify({ jsonrpc: '2.0', method: 'event', params: { payload: {}, type: 'gateway.ready' } }))
    channel.handleFrame(
      JSON.stringify({ id: last().id, jsonrpc: '2.0', result: { project_sessions_paging: true, server_requests: [] } })
    )
    await expect(paging).resolves.toBe(true)
  })

  it.each([
    ['the connection drops', (channel: JsonRpcRequestChannel) => channel.detach(new Error('closed'))],
    ['the backend has not said it is ready after five seconds', () => void vi.advanceTimersByTime(5_000)]
  ])('stops waiting for capabilities when %s', async (_case, end) => {
    vi.useFakeTimers()

    try {
      const channel = new JsonRpcRequestChannel({ requestIdPrefix: 'c' })
      channel.attach(spyTransport().transport)
      const settled = vi.fn()
      void channel.waitForCapabilities().then(settled)
      await vi.advanceTimersByTimeAsync(0)
      expect(settled).not.toHaveBeenCalled()

      end(channel)
      await vi.advanceTimersByTimeAsync(0)
      expect(settled).toHaveBeenCalledOnce()
    } finally {
      vi.useRealTimers()
    }
  })

  it('waits five seconds per connection for the ready frame, not per question', async () => {
    vi.useFakeTimers()

    try {
      const channel = new JsonRpcRequestChannel({ requestIdPrefix: 'c' })
      const ask = () => {
        const settled = vi.fn()
        void channel.waitForCapabilities().then(settled)

        return settled
      }
      channel.attach(spyTransport().transport)
      await vi.advanceTimersByTimeAsync(3_000)
      const first = ask()
      channel.attach(spyTransport().transport)
      await vi.advanceTimersByTimeAsync(4_999)
      expect(first).not.toHaveBeenCalled()
      await vi.advanceTimersByTimeAsync(1)
      expect(first).toHaveBeenCalledOnce()

      const later = ask()
      await vi.advanceTimersByTimeAsync(0)
      expect(later).toHaveBeenCalledOnce()
    } finally {
      vi.useRealTimers()
    }
  })

  it('remembers client_activity from the capabilities answer for that connection only', async () => {
    const channel = new JsonRpcRequestChannel({ requestIdPrefix: 'a' })

    const ready = () =>
      channel.handleFrame(JSON.stringify({ jsonrpc: '2.0', method: 'event', params: { type: 'gateway.ready', payload: {} } }))

    const first = spyTransport()
    channel.attach(first.transport)
    ready()
    expect(channel.clientActivity).toBe(false)
    channel.handleFrame(JSON.stringify({ id: first.last().id, jsonrpc: '2.0', result: { client_activity: true, server_requests: [] } }))
    await Promise.resolve()
    expect(channel.clientActivity).toBe(true)

    // A reconnect may land on an older backend: nothing carries over until it answers.
    const second = spyTransport()
    channel.attach(second.transport)
    expect(channel.clientActivity).toBe(false)
    ready()
    channel.handleFrame(JSON.stringify({ id: second.last().id, jsonrpc: '2.0', result: { server_requests: [] } }))
    await Promise.resolve()
    expect(channel.clientActivity).toBe(false)
  })

  it('remembers client_activity_connection per connection, resets it on reconnect to an older backend and on detach', async () => {
    const channel = new JsonRpcRequestChannel({ requestIdPrefix: 'a' })

    const ready = () =>
      channel.handleFrame(JSON.stringify({ jsonrpc: '2.0', method: 'event', params: { type: 'gateway.ready', payload: {} } }))

    const modern = spyTransport()
    channel.attach(modern.transport)
    ready()
    expect(channel.clientActivityConnection).toBe(false)
    channel.handleFrame(
      JSON.stringify({
        id: modern.last().id,
        jsonrpc: '2.0',
        result: { client_activity: true, client_activity_connection: true, server_requests: [] }
      })
    )
    await Promise.resolve()
    expect(channel.clientActivity).toBe(true)
    expect(channel.clientActivityConnection).toBe(true)

    // A reconnect to a session-only backend: it keeps per-session reports but no connection record.
    const legacy = spyTransport()
    channel.attach(legacy.transport)
    expect(channel.clientActivityConnection).toBe(false)
    ready()
    channel.handleFrame(JSON.stringify({ id: legacy.last().id, jsonrpc: '2.0', result: { client_activity: true, server_requests: [] } }))
    await Promise.resolve()
    expect(channel.clientActivity).toBe(true)
    expect(channel.clientActivityConnection).toBe(false)

    const again = spyTransport()
    channel.attach(again.transport)
    ready()
    channel.handleFrame(
      JSON.stringify({ id: again.last().id, jsonrpc: '2.0', result: { client_activity: true, client_activity_connection: true } })
    )
    await Promise.resolve()
    expect(channel.clientActivityConnection).toBe(true)

    channel.detach(new Error('closed'))
    expect(channel.clientActivityConnection).toBe(false)
  })

  it('forgets client_activity the moment its connection detaches', async () => {
    const channel = new JsonRpcRequestChannel({ requestIdPrefix: 'a' })
    const first = spyTransport()
    channel.attach(first.transport)
    channel.handleFrame(JSON.stringify({ jsonrpc: '2.0', method: 'event', params: { type: 'gateway.ready', payload: {} } }))
    channel.handleFrame(JSON.stringify({ id: first.last().id, jsonrpc: '2.0', result: { client_activity: true } }))
    await Promise.resolve()
    expect(channel.clientActivity).toBe(true)

    // Between a close and the next attach nothing is known about whatever backend comes next.
    channel.detach(new Error('closed'))
    expect(channel.clientActivity).toBe(false)
  })

  it('sends a not-shown decline only to a backend that advertised counting it', async () => {
    // An older backend settles a request on the first error frame, so a bystander window's decline
    // would beat the owner's answer (#113348): there `decline` must stay silent.
    const channel = new JsonRpcRequestChannel({ requestIdPrefix: 'c' })
    const { sent, transport, last } = spyTransport()

    const ready = () =>
      channel.handleFrame(JSON.stringify({ jsonrpc: '2.0', method: 'event', params: { type: 'gateway.ready', payload: {} } }))

    const ask = (id: string) =>
      channel.handleFrame(JSON.stringify({ id, jsonrpc: '2.0', method: 'preview.read', params: { session_id: 's1' } }))

    channel.attach(transport)
    channel.onRequest(req => void req.decline?.('not here'))

    ready()
    channel.handleFrame(JSON.stringify({ id: last().id, jsonrpc: '2.0', result: { server_requests: ['preview.read'] } }))
    await Promise.resolve()
    ask('srq-old')
    expect(sent).toHaveLength(1)

    ready()
    channel.handleFrame(JSON.stringify({ id: last().id, jsonrpc: '2.0', result: { declines_not_shown: true, server_requests: [] } }))
    await Promise.resolve()
    ask('srq-new')
    expect(JSON.parse(sent.at(-1)!)).toEqual({
      error: { code: JSON_RPC_SESSION_NOT_SHOWN, message: 'not here' },
      id: 'srq-new',
      jsonrpc: '2.0'
    })
  })

  it('routes a server request to the first accepting handler and answers -32601 when nobody accepts', () => {
    const unhandled: string[] = []
    const channel = new JsonRpcRequestChannel({ onUnhandledRequest: req => void unhandled.push(req.method) })
    const { sent, transport } = spyTransport()

    channel.attach(transport)
    channel.onRequest(req => (req.method === 'clarify' ? void req.respond({ answer: 'yes' }) : false))

    channel.handleFrame(JSON.stringify({ id: 'srq-1', jsonrpc: '2.0', method: 'clarify', params: { session_id: 's1' } }))
    channel.handleFrame(JSON.stringify({ id: 'srq-2', jsonrpc: '2.0', method: 'tour', params: { session_id: 's1' } }))

    const frames = sent.map(f => JSON.parse(f) as { id: string; result?: unknown; error?: { code: number } })

    expect(frames[0]).toEqual({ id: 'srq-1', jsonrpc: '2.0', result: { answer: 'yes' } })
    expect(frames[1].id).toBe('srq-2')
    expect(frames[1].error?.code).toBe(-32601)
    expect(unhandled).toEqual(['tour'])
  })

  it('reports an error frame with no request id (the parse-error reply) instead of dropping it', () => {
    const uncorrelated: Array<{ code?: number; message: string }> = []
    const channel = new JsonRpcRequestChannel({ onUncorrelatedError: error => void uncorrelated.push({ code: error.code, message: error.message }) })

    channel.attach(spyTransport().transport)
    channel.handleFrame(JSON.stringify({ jsonrpc: '2.0', error: { code: -32700, message: 'parse error' }, id: null }))

    expect(uncorrelated).toEqual([{ code: -32700, message: 'parse error' }])
  })

  it('re-delivers open_requests from a response before the caller sees the result, tagged replayed', async () => {
    const delivered: Array<{ id: string; replayed?: boolean }> = []
    const channel = new JsonRpcRequestChannel()
    const { sent, transport } = spyTransport()

    channel.attach(transport)
    channel.onRequest(req => void delivered.push({ id: req.id, replayed: req.replayed }))

    const resume = channel.request<{ session_id: string }>('session.resume', { session_id: 's1' })
    const rid = (JSON.parse(sent.at(-1)!) as { id: string }).id

    channel.handleFrame(
      JSON.stringify({
        id: rid,
        jsonrpc: '2.0',
        result: {
          open_requests: [{ id: 'srq-9', method: 'sudo', params: { session_id: 's1' } }],
          session_id: 's1'
        }
      })
    )
    await expect(resume).resolves.toMatchObject({ session_id: 's1' })
    expect(delivered).toEqual([{ id: 'srq-9', replayed: true }])
  })

  // Regression (2026-09-15 clarify spinner): a throwing handler used to escape
  // deliverRequest inside the socket listener — no response frame at all, so
  // the backend (clarify_tool: 3600s deadline) waited out the whole block.
  it('answers -32603 when a handler throws, keeps later frames working, and still answers -32601 otherwise', () => {
    const crashed: Array<{ id: string; method: string; message: string }> = []
    const unhandled: string[] = []

    const channel = new JsonRpcRequestChannel({
      onRequestHandlerError: (error, req) => void crashed.push({ id: req.id, method: req.method, message: error.message }),
      onUnhandledRequest: req => void unhandled.push(req.method)
    })

    const { sent, transport } = spyTransport()

    channel.attach(transport)
    channel.onRequest(req => {
      if (req.method === 'boom') {
        throw new Error('handler exploded')
      }

      if (req.method === 'clarify') {
        req.respond({ answer: 'yes' })

        return true
      }

      return false
    })

    channel.handleFrame(JSON.stringify({ id: 'srq-1', jsonrpc: '2.0', method: 'boom', params: { session_id: 's1' } }))
    channel.handleFrame(JSON.stringify({ id: 'srq-2', jsonrpc: '2.0', method: 'nobody', params: { session_id: 's1' } }))

    const frames = sent.map(f => JSON.parse(f) as { id: string; error?: { code: number; message?: string } })

    expect(frames[0].id).toBe('srq-1')
    expect(frames[0].error?.code).toBe(-32603)
    expect(frames[0].error?.message).toContain('boom')
    expect(frames[1].id).toBe('srq-2')
    expect(frames[1].error?.code).toBe(-32601)
    // The crash reports through its own hook; it is not an "unhandled" request.
    expect(crashed).toEqual([{ id: 'srq-1', method: 'boom', message: 'handler exploded' }])
    expect(unhandled).toEqual(['nobody'])

    // The channel survives: a normal request after the crash still routes.
    channel.handleFrame(JSON.stringify({ id: 'srq-3', jsonrpc: '2.0', method: 'clarify', params: { session_id: 's1' } }))
    const third = sent.at(-1)!
    expect((JSON.parse(third) as { id: string }).id).toBe('srq-3')
    expect((JSON.parse(third) as { result?: { answer?: string } }).result?.answer).toBe('yes')
  })
})
