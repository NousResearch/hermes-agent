import { describe, expect, it, vi } from 'vitest'

import { JsonRpcRequestChannel, type JsonRpcTransport } from './json-rpc-channel.js'

/**
 * Stall probe (#165247). A request the user is waiting on plus a full
 * heartbeat interval of silence triggers `gateway.ping` against the socket
 * reader — long before the 45 s deadline — and the result is judged by the
 * shared force-close policy (`decideLivenessForceClose`). These cover the
 * unit-testable contract; the wall-time half (probe < 45 s after last
 * activity under a real network cut) needs a live instance.
 */

const spyTransport = () => {
  const sent: string[] = []
  const transport: JsonRpcTransport = { send: text => void sent.push(text) }

  return {
    sent,
    transport,
    frames: () => sent.map(f => JSON.parse(f) as { id: string; method?: string }),
    /** Keepalive pings (ids `heartbeat-*`) and stall probes (client request ids). */
    heartbeatPings: () => sent.filter(f => f.includes('"heartbeat-')),
    probes: () => sent.filter(f => f.includes('"gateway.ping"') && !f.includes('"heartbeat-'))
  }
}

const makeChannel = (options: {
  workingSessionCount?: () => number
  heartbeatIntervalMs?: number
  heartbeatDeadlineMs?: number
  heartbeatLiveness?: 'any-inbound' | 'response'
}) => {
  const failures: string[] = []

  const channel = new JsonRpcRequestChannel({
    heartbeatDeadlineMs: options.heartbeatDeadlineMs ?? 45_000,
    heartbeatIntervalMs: options.heartbeatIntervalMs ?? 1_000,
    heartbeatLiveness: options.heartbeatLiveness ?? 'any-inbound',
    onHeartbeatFailure: e => void failures.push(e.message),
    workingSessionCount: options.workingSessionCount
  })

  const socket = spyTransport()
  channel.attach(socket.transport)
  channel.startHeartbeat()

  return { channel, failures, socket }
}

/** A request the user is waiting on: sent with no client-side deadline so it stays pending. */
const pendingRequest = (channel: JsonRpcRequestChannel) => channel.request('session.prompt.submit', {}, 0).catch(() => undefined)

describe('JsonRpcRequestChannel stall probe', () => {
  it('probes gateway.ping a heartbeat interval into a silent episode, long before the deadline', async () => {
    vi.useFakeTimers()

    try {
      const { channel, failures, socket } = makeChannel({ workingSessionCount: () => 0 })

      void pendingRequest(channel)
      // first heartbeat tick: heartbeat-1 goes out, unanswered
      await vi.advanceTimersByTimeAsync(1_000)
      // second tick: one interval of total silence with the request outstanding
      await vi.advanceTimersByTimeAsync(1_000)

      expect(socket.probes()).toHaveLength(1)
      // ...while the deadline (45 s) is still nowhere near: no failure yet.
      expect(failures).toEqual([])
      expect(socket.heartbeatPings().length).toBeGreaterThanOrEqual(2)

      await settledNothing(channel)
    } finally {
      vi.useRealTimers()
    }
  })

  it('a probe answered with -32601 counts as alive and never fails the heartbeat', async () => {
    vi.useFakeTimers()

    try {
      const { channel, failures, socket } = makeChannel({ workingSessionCount: () => 0 })

      void pendingRequest(channel)
      await vi.advanceTimersByTimeAsync(2_000)
      expect(socket.probes()).toHaveLength(1)

      const probeId = (JSON.parse(socket.probes()[0]!) as { id: string }).id

      channel.handleFrame(
        JSON.stringify({ error: { code: -32601, message: 'unknown method: gateway.ping' }, id: probeId, jsonrpc: '2.0' })
      )
      await vi.advanceTimersByTimeAsync(1_000)
      expect(failures).toEqual([])

      // The episode reset: a later silence episode probes again (the -32601
      // answer proved the socket, not the whole outage).
      await vi.advanceTimersByTimeAsync(2_000)
      expect(socket.probes()).toHaveLength(2)
      expect(failures).toEqual([])

      await settledNothing(channel)
    } finally {
      vi.useRealTimers()
    }
  })

  it('a failed probe with NO work in flight drops the transport on the first failure', async () => {
    vi.useFakeTimers()

    try {
      const { channel, failures, socket } = makeChannel({ workingSessionCount: () => 0 })

      void pendingRequest(channel)
      await vi.advanceTimersByTimeAsync(2_000)
      expect(socket.probes()).toHaveLength(1)

      // The probe itself times out (LIVENESS_PROBE_TIMEOUT_MS = 5 s).
      await vi.advanceTimersByTimeAsync(5_000)

      expect(failures).toHaveLength(1)
      expect(failures[0]).toContain('stalled')
      // Idle arm: no 3 s re-probe ladder.
      const probes = socket.probes().length
      await vi.advanceTimersByTimeAsync(10_000)
      expect(socket.probes()).toHaveLength(probes)

      await settledNothing(channel)
    } finally {
      vi.useRealTimers()
    }
  })

  it('a failed probe with work in flight defers; only the streak of 2 drops it (#95327 preserved)', async () => {
    vi.useFakeTimers()

    try {
      const { channel, failures, socket } = makeChannel({ workingSessionCount: () => 1 })

      void pendingRequest(channel)
      await vi.advanceTimersByTimeAsync(2_000)
      expect(socket.probes()).toHaveLength(1)

      // Probe #1 times out — a busy backend is allowed one more chance.
      await vi.advanceTimersByTimeAsync(5_000)
      expect(failures).toEqual([])

      // The bounded re-probe fires 3 s later and also goes unanswered.
      await vi.advanceTimersByTimeAsync(3_000)
      expect(socket.probes()).toHaveLength(2)

      await vi.advanceTimersByTimeAsync(5_000)
      expect(failures).toHaveLength(1)
      expect(failures[0]).toContain('stalled')

      await settledNothing(channel)
    } finally {
      vi.useRealTimers()
    }
  })

  it('a probe answered with a pong proves the transport; the next silence episode probes afresh', async () => {
    vi.useFakeTimers()

    try {
      const { channel, failures, socket } = makeChannel({ workingSessionCount: () => 1 })

      void pendingRequest(channel)
      await vi.advanceTimersByTimeAsync(2_000)
      const probeId = (JSON.parse(socket.probes()[0]!) as { id: string }).id

      channel.handleFrame(JSON.stringify({ id: probeId, jsonrpc: '2.0', result: { ok: true } }))
      await vi.advanceTimersByTimeAsync(0)
      expect(failures).toEqual([])

      // Later episode: the heartbeat ping goes unanswered again → fresh probe.
      await vi.advanceTimersByTimeAsync(3_000)
      expect(socket.probes()).toHaveLength(2)
      expect(failures).toEqual([])

      await settledNothing(channel)
    } finally {
      vi.useRealTimers()
    }
  })

  it('one probe per silence episode: no per-request ping storm while a probe is in flight', async () => {
    vi.useFakeTimers()

    try {
      const { channel, socket } = makeChannel({ workingSessionCount: () => 0 })

      void pendingRequest(channel)
      // Ten ticks with the probe outstanding (probe timeout is 5 s; only 3 s pass).
      await vi.advanceTimersByTimeAsync(5_000 - 1)
      await vi.advanceTimersByTimeAsync(0)

      expect(socket.probes()).toHaveLength(1)

      await settledNothing(channel)
    } finally {
      vi.useRealTimers()
    }
  })

  it('a healthy hidden window (pongs landing, ticks minutes apart) never triggers a probe', async () => {
    vi.useFakeTimers()

    try {
      const { channel, failures, socket } = makeChannel({
        heartbeatIntervalMs: 60_000,
        heartbeatDeadlineMs: 45_000 * 4,
        workingSessionCount: () => 2
      })

      void pendingRequest(channel)

      // Three 60 s ticks (intensive-throttling cadence), every pong answered.
      for (let i = 0; i < 3; i++) {
        await vi.advanceTimersByTimeAsync(60_000)

        for (const frame of socket.heartbeatPings()) {
          const { id } = JSON.parse(frame) as { id: string }
          channel.handleFrame(JSON.stringify({ id, jsonrpc: '2.0', result: { ok: true } }))
        }
      }

      expect(socket.probes()).toHaveLength(0)
      expect(failures).toEqual([])

      await settledNothing(channel)
    } finally {
      vi.useRealTimers()
    }
  })

  it('opt-out: an owner without workingSessionCount (Ink TUI) never gets a probe — the deadline stays the only rule', async () => {
    vi.useFakeTimers()

    try {
      const { channel, failures, socket } = makeChannel({ heartbeatIntervalMs: 1_000, heartbeatDeadlineMs: 3_000 })

      void pendingRequest(channel)
      await vi.advanceTimersByTimeAsync(3_000)

      expect(socket.probes()).toHaveLength(0)
      expect(failures).toHaveLength(1)
      expect(failures[0]).toContain('heartbeat acknowledgement timed out')

      await settledNothing(channel)
    } finally {
      vi.useRealTimers()
    }
  })

  it('inbound recovery during the deferred re-probe wait cancels the timer and resets the streak', async () => {
    vi.useFakeTimers()

    try {
      const { channel, failures, socket } = makeChannel({
        heartbeatDeadlineMs: 120_000,
        heartbeatIntervalMs: 15_000,
        workingSessionCount: () => 1
      })

      const req = channel.request('prompt.submit', { text: 'hello' }, 120_000)
      const reqId = (JSON.parse(socket.sent.at(-1)!) as { id: string }).id

      // t = 30 s: Probe #1 fires; t = 35 s: Probe #1 times out and schedules re-probe at t = 38 s.
      await vi.advanceTimersByTimeAsync(35_000)
      expect(socket.probes()).toHaveLength(1)
      expect(failures).toEqual([])

      // t = 36 s: Backend recovers and answers the request.
      await vi.advanceTimersByTimeAsync(1_000)
      channel.handleFrame(JSON.stringify({ id: reqId, jsonrpc: '2.0', result: { ok: true } }))
      await req

      // t = 38 s+: The armed deferred re-probe must NOT fire on the recovered socket.
      await vi.advanceTimersByTimeAsync(5_000)
      expect(socket.probes()).toHaveLength(1)
      expect(failures).toEqual([])

      // A later single stall during busy work must still get its full 2-probe budget:
      // from t = 41 s, heartbeat ticks at t = 45 s (ping) and t = 60 s (Probe #2), timing out at t = 65 s.
      void pendingRequest(channel)
      await vi.advanceTimersByTimeAsync(24_000)
      expect(socket.probes()).toHaveLength(2)
      expect(failures).toEqual([])

      // Only after the deferred re-probe (t = 68 s -> timeout t = 73 s) does the busy socket drop.
      await vi.advanceTimersByTimeAsync(8_000)
      expect(socket.probes()).toHaveLength(3)
      expect(failures).toHaveLength(1)

      await settledNothing(channel)
    } finally {
      vi.useRealTimers()
    }
  })

  it('inbound response while a stall probe is in flight ignores the stale probe timeout; a later dead episode still drops', async () => {
    vi.useFakeTimers()

    try {
      const { channel, failures, socket } = makeChannel({
        heartbeatDeadlineMs: 120_000,
        heartbeatIntervalMs: 15_000,
        workingSessionCount: () => 0
      })

      const req1 = channel.request('prompt.submit', { text: 'first' }, 120_000)
      const req1Id = (JSON.parse(socket.sent.at(-1)!) as { id: string }).id
      let req2Rejected = false
      const req2 = channel.request('prompt.submit', { text: 'second' }, 120_000).catch(() => {
        req2Rejected = true
      })

      // t = 30 s: Probe #1 starts (5 s timeout -> t = 35 s).
      await vi.advanceTimersByTimeAsync(30_000)
      expect(socket.probes()).toHaveLength(1)
      expect(failures).toEqual([])

      // t = 32 s: Inbound response for req1 arrives WHILE Probe #1 is still in flight.
      await vi.advanceTimersByTimeAsync(2_000)
      channel.handleFrame(JSON.stringify({ id: req1Id, jsonrpc: '2.0', result: { ok: true } }))
      await req1

      // t = 35 s: Stale Probe #1 times out. With workingSessionCount === 0 the
      // recovered socket must NOT fail and remaining calls stay live.
      await vi.advanceTimersByTimeAsync(3_000)
      expect(failures).toEqual([])
      expect(socket.probes()).toHaveLength(1)
      expect(req2Rejected).toBe(false)

      // t = 45 s: Next heartbeat ping arrives and is answered — no spurious probe or close.
      await vi.advanceTimersByTimeAsync(10_000)
      const ping3Id = (JSON.parse(socket.heartbeatPings().at(-1)!) as { id: string }).id
      channel.handleFrame(JSON.stringify({ id: ping3Id, jsonrpc: '2.0', result: { ok: true } }))
      await vi.advanceTimersByTimeAsync(15_000)
      expect(socket.probes()).toHaveLength(1)
      expect(failures).toEqual([])
      expect(req2Rejected).toBe(false)

      // t = 60 s ping goes unanswered -> t = 75 s Probe #2 fires -> t = 80 s genuinely dead socket drops.
      await vi.advanceTimersByTimeAsync(15_000)
      expect(socket.probes()).toHaveLength(2)
      expect(failures).toEqual([])

      await vi.advanceTimersByTimeAsync(5_000)
      expect(failures).toHaveLength(1)
      expect(failures[0]).toContain('stalled')

      await settledNothing(channel)
      await req2
    } finally {
      vi.useRealTimers()
    }
  })

  it('heartbeat pong while a stall probe is in flight ignores the stale probe timeout under response liveness', async () => {
    vi.useFakeTimers()

    try {
      const { channel, failures, socket } = makeChannel({
        heartbeatDeadlineMs: 45_000,
        heartbeatIntervalMs: 1_000,
        heartbeatLiveness: 'response',
        workingSessionCount: () => 0
      })

      void pendingRequest(channel)

      // t = 2 s: Probe #1 starts (5 s timeout -> t = 7 s).
      await vi.advanceTimersByTimeAsync(2_000)
      expect(socket.probes()).toHaveLength(1)
      expect(failures).toEqual([])

      // t = 3 s .. 7 s: Heartbeat pongs arrive while Probe #1 stays pending and then times out.
      for (let i = 0; i < 5; i++) {
        const latestPingId = (JSON.parse(socket.heartbeatPings().at(-1)!) as { id: string }).id
        channel.handleFrame(JSON.stringify({ id: latestPingId, jsonrpc: '2.0', result: { ok: true } }))
        await vi.advanceTimersByTimeAsync(1_000)
      }

      // Stale Probe #1 timed out at t = 7 s: recovered socket stays up with no extra probe.
      expect(failures).toEqual([])
      expect(socket.probes()).toHaveLength(1)

      // Socket genuinely goes silent: t = 8 s tick sees unanswered ping from t = 7 s -> Probe #2 fires.
      await vi.advanceTimersByTimeAsync(1_000)
      expect(socket.probes()).toHaveLength(2)
      expect(failures).toEqual([])

      // t = 13 s: Probe #2 times out -> drops the genuinely dead socket.
      await vi.advanceTimersByTimeAsync(5_000)
      expect(failures).toHaveLength(1)
      expect(failures[0]).toContain('stalled')

      await settledNothing(channel)
    } finally {
      vi.useRealTimers()
    }
  })

  /** Let pending request rejections settle so an aborted generation is not an unhandled rejection. */
  async function settledNothing(channel: JsonRpcRequestChannel) {
    channel.detach(new Error('test teardown'))
    await Promise.resolve()
    await Promise.resolve()
  }
})
