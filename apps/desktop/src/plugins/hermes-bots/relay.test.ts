/**
 * The cross-connection bot relay — the Desktop-as-router loops that let a bot
 * on one gateway reach a bot on another (Aug 2026 ruling: connections ARE the
 * peer set).
 *
 * Three incidents are pinned here:
 *
 *  - #93091 — the drain was poll-only, so a DM waited out the interval before
 *    it moved (#92760 "slow replies"). The gateway now broadcasts
 *    `bot_relay.outbox.pending`; a burst of signals collapses to ONE drain,
 *    a push landing mid-drain re-schedules instead of being swallowed, and
 *    the interval survives as a BACKSTOP only. Item 2 of the same issue: a
 *    transient `profiles.list` blip must not be pushed as "that machine is
 *    empty" — the gateway reads absence from a fresh roster as offline.
 *  - #93594 — each registered connection's pooled socket is pinned open while
 *    the relay runs, so the drain reuses one persistent WebSocket instead of
 *    dialing and tearing one down per tick.
 *  - the waiter contract — a missing target connection must still post a reply,
 *    or the sending agent hangs until its own timeout.
 *  - 8939 (follow-up card t_7ce0979c) — the catch-all used to read EVERY relay
 *    RPC failure as "older backend without the relay RPCs". A CURRENT backend
 *    refusing with 4001 invalid_params/profile_mismatch ran at a 93% error
 *    rate for a day unseen. Failures are now classified (JSON-RPC -32601 =
 *    old backend; a typed refusal = the backend answering no; the rest =
 *    transport) and a standing refusal gets a dev-readable line per
 *    connection+method. Retry semantics are pinned UNCHANGED by these tests:
 *    the roster loop intentionally retries every class.
 *
 * Everything is driven through the two real lifecycle doors, `startBotRelay` /
 * `stopBotRelay`; only the SDK `host` and the attention hooks are mocked.
 */

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { RELAY_DELIVER_TIMEOUT_MS } from './relay-budget'
import type { ProfileRoute } from './types'

const { clearBotAttentionMock, hostMock, noteBotAttentionMock, UnboundedCache } = vi.hoisted(() => ({
  clearBotAttentionMock: vi.fn(),
  hostMock: {
    onEvent: vi.fn(),
    pluginDecisions: {
      get: () => {
        try {
          const raw = window.localStorage.getItem('hermes.desktop.pluginDecisions.v2')

          return raw ? (JSON.parse(raw) as Record<string, boolean>) : {}
        } catch {
          return {}
        }
      }
    },
    profileRoutes: vi.fn(),
    requestProfile: vi.fn(),
    retainProfileSocket: vi.fn()
  } as Record<string, unknown>,
  noteBotAttentionMock: vi.fn(),
  // Stand-in for the SDK's LruCache. Its ceiling has its own unit test and no
  // fixture here approaches it, so the double just drops the bound.
  UnboundedCache: class extends Map {
    constructor(_max: number) {
      super()
    }
  }
}))

// relay.ts imports ./shared, which holds the $pendingBotOpen atom.
vi.mock('@hermes/plugin-sdk', async () => {
  const { atom } = await import('nanostores')

  return { atom, host: hostMock, LruCache: UnboundedCache }
})

vi.mock('./data', () => ({
  botHandle: (name: string) => (name === 'default' ? 'hermes' : name),
  clearBotAttention: clearBotAttentionMock,
  noteBotAttention: noteBotAttentionMock
}))

const RELAY_PUSH_DEBOUNCE_MS = 250
const RELAY_DRAIN_INTERVAL_MS = 30_000

const route = (
  id: string,
  options: { mode?: ProfileRoute['mode']; primary?: true; profile?: string } = {}
): ProfileRoute => ({
  connectionId: id,
  mode: options.mode ?? 'remote',
  ...(options.primary === true ? { primary: true } : {}),
  profile: options.profile ?? 'default',
  targetProfile: options.profile ?? 'default'
})

/** Every RPC through one table, recording what each connection was asked. */
interface RelayCall {
  connectionId: string
  method: string
  params: Record<string, unknown>
  route: ProfileRoute
}

function respondWith(handler: (call: RelayCall) => unknown) {
  const calls: RelayCall[] = []

  ;(hostMock.requestProfile as ReturnType<typeof vi.fn>).mockImplementation(
    async (target: ProfileRoute, method: string, params: Record<string, unknown>) => {
      const call = { connectionId: target.connectionId, method, params: structuredClone(params ?? {}), route: structuredClone(target) }

      calls.push(call)

      return handler(call)
    }
  )

  return calls
}

/** Pins handed out by the mocked retention door, in grant order. */
interface Pin {
  released: boolean
  route: ProfileRoute
}

function trackRetention() {
  const pins: Pin[] = []

  ;(hostMock.retainProfileSocket as ReturnType<typeof vi.fn>).mockImplementation((pinned: ProfileRoute) => {
    const pin: Pin = { released: false, route: pinned }

    pins.push(pin)

    return () => {
      pin.released = true
    }
  })

  return pins
}

async function loadRelay() {
  vi.resetModules()

  return import('./relay')
}

/** Fire the gateway's pending-envelope broadcast and let the debounced drain
 *  run to completion. */
async function pushAndSettle(times = 1, event?: { connectionId?: string }) {
  const listener = (hostMock.onEvent as ReturnType<typeof vi.fn>).mock.calls.at(-1)?.[1] as (payload?: {
    connectionId?: string
  }) => void

  for (let i = 0; i < times; i += 1) {
    listener(event)
  }

  await vi.advanceTimersByTimeAsync(RELAY_PUSH_DEBOUNCE_MS + 10)
}

const PLUGIN_DECISIONS_KEY = 'hermes.desktop.pluginDecisions.v2'

/** The relay's dev-facing refusal lines (`host.traceIdentityChange('bot-relay-refusal', …)`). */
function refusalTraces(): Array<{ key: string; value: string }> {
  return (hostMock.traceIdentityChange as ReturnType<typeof vi.fn>).mock.calls
    .filter(call => call[0] === 'bot-relay-refusal')
    .map(call => ({ key: String(call[1]), value: String(call[2]) }))
}

/** The frame a CURRENT backend answers a refused relay RPC with — the shape
 *  `@hermes/shared`'s JsonRpcGatewayError carries (code + `data.reason`). */
function refusedFrame(reason: string): Error {
  return Object.assign(new Error(reason), { code: 4001, data: { reason } })
}

beforeEach(() => {
  vi.useFakeTimers()
  vi.clearAllMocks()
  window.localStorage.removeItem(PLUGIN_DECISIONS_KEY)
  hostMock.onEvent = vi.fn(() => vi.fn())
  hostMock.profileRoutes = vi.fn(async () => [route('a'), route('b')])
  hostMock.requestProfile = vi.fn(async () => ({}))
  hostMock.retainProfileSocket = vi.fn(() => vi.fn())
  hostMock.traceIdentityChange = vi.fn()
  delete hostMock.connections
})

afterEach(() => {
  vi.useRealTimers()
})

describe('push-notified drain (#93091)', () => {
  it('collapses a burst of pending signals into ONE drain', async () => {
    const calls = respondWith(() => ({ envelopes: [] }))
    const { startBotRelay, stopBotRelay } = await loadRelay()

    startBotRelay()
    await vi.advanceTimersByTimeAsync(0)
    calls.length = 0

    await pushAndSettle(6)

    // One drain visits each connection's outbox exactly once.
    expect(calls.filter(call => call.method === 'bot_relay.outbox.drain')).toHaveLength(2)

    stopBotRelay()
  })

  it('drains again for a signal that lands after the window closed', async () => {
    const calls = respondWith(() => ({ envelopes: [] }))
    const { startBotRelay, stopBotRelay } = await loadRelay()

    startBotRelay()
    await vi.advanceTimersByTimeAsync(0)
    calls.length = 0

    await pushAndSettle()
    await pushAndSettle(2)

    expect(calls.filter(call => call.method === 'bot_relay.outbox.drain')).toHaveLength(4)

    stopBotRelay()
  })

  it('keeps the interval poll as a BACKSTOP only when the shell cannot signal work', async () => {
    // The poll was 4s back when it WAS the delivery path — which (before
    // route retention) meant a fresh WebSocket dial + teardown per connection
    // every 4s. With the push door, an idle tick must not open a socket.
    // Shells that cannot broadcast pending mail still poll.
    const calls = respondWith(() => ({ envelopes: [] }))
    const { startBotRelay, stopBotRelay } = await loadRelay()

    startBotRelay()
    await vi.advanceTimersByTimeAsync(0)
    calls.length = 0

    await vi.advanceTimersByTimeAsync(RELAY_DRAIN_INTERVAL_MS - 1000)

    expect(calls.filter(call => call.method === 'bot_relay.outbox.drain')).toHaveLength(0)

    await vi.advanceTimersByTimeAsync(2000)

    expect(calls.filter(call => call.method === 'bot_relay.outbox.drain')).toHaveLength(0)

    stopBotRelay()

    hostMock.onEvent = undefined
    calls.length = 0
    const legacy = await loadRelay()

    legacy.startBotRelay()
    await vi.advanceTimersByTimeAsync(0)
    calls.length = 0
    await vi.advanceTimersByTimeAsync(RELAY_DRAIN_INTERVAL_MS)

    expect(calls.filter(call => call.method === 'bot_relay.outbox.drain')).toHaveLength(2)

    legacy.stopBotRelay()
  })

  it('re-schedules a push that raced an in-flight drain instead of dropping it', async () => {
    // The gateway signature is monotone — one event per new envelope, never
    // re-broadcast — so a push swallowed by the busy guard would strand its
    // envelope until the poll.
    let release!: () => void

    const firstDrain = new Promise<void>(resolve => {
      release = resolve
    })

    let drains = 0

    const calls = respondWith(async call => {
      if (call.method === 'bot_relay.outbox.drain') {
        drains += 1

        if (drains === 1) {
          await firstDrain
        }
      }

      return { envelopes: [] }
    })

    const { startBotRelay, stopBotRelay } = await loadRelay()

    startBotRelay()
    await vi.advanceTimersByTimeAsync(0)
    calls.length = 0

    await pushAndSettle()
    const midFlight = drains

    // A second push while the first drain is still awaiting its RPC.
    await pushAndSettle()
    expect(drains).toBe(midFlight)

    release()
    await vi.advanceTimersByTimeAsync(RELAY_PUSH_DEBOUNCE_MS + 10)

    expect(drains).toBeGreaterThan(midFlight)

    stopBotRelay()
  })

  it('never schedules a drain once the relay is stopped', async () => {
    const calls = respondWith(() => ({ envelopes: [] }))
    const { startBotRelay, stopBotRelay } = await loadRelay()

    startBotRelay()
    await vi.advanceTimersByTimeAsync(0)
    stopBotRelay()
    calls.length = 0

    await pushAndSettle(3)
    await vi.advanceTimersByTimeAsync(RELAY_DRAIN_INTERVAL_MS * 2)

    expect(calls).toHaveLength(0)
  })

  it('feature-detects the event door and disposes its subscription', async () => {
    const unsubscribe = vi.fn()

    hostMock.onEvent = vi.fn(() => unsubscribe)

    const { startBotRelay, stopBotRelay } = await loadRelay()

    startBotRelay()
    expect(hostMock.onEvent).toHaveBeenCalledWith('bot_relay.outbox.pending', expect.any(Function))

    stopBotRelay()
    expect(unsubscribe).toHaveBeenCalledTimes(1)

    // An older shell has no event door at all; the relay still starts.
    hostMock.onEvent = undefined
    const legacy = await loadRelay()

    expect(() => legacy.startBotRelay()).not.toThrow()
    legacy.stopBotRelay()
  })
})

describe('the 30s drain does not open a gateway socket with nothing to deliver (#118856)', () => {
  it('does not dial when the push door is present and no route has outbox work', async () => {
    const calls = respondWith(() => ({ envelopes: [] }))
    const { startBotRelay, stopBotRelay } = await loadRelay()

    startBotRelay()
    await vi.advanceTimersByTimeAsync(0)
    calls.length = 0

    await vi.advanceTimersByTimeAsync(RELAY_DRAIN_INTERVAL_MS)

    expect(calls.filter(call => call.method === 'bot_relay.outbox.drain')).toHaveLength(0)

    stopBotRelay()
  })

  it('does not dial a route that did not signal outbox work', async () => {
    const calls = respondWith(() => ({ envelopes: [] }))
    const { startBotRelay, stopBotRelay } = await loadRelay()

    startBotRelay()
    await vi.advanceTimersByTimeAsync(0)
    calls.length = 0

    await pushAndSettle(1, { connectionId: 'a' })

    expect(calls.filter(call => call.method === 'bot_relay.outbox.drain').map(call => call.connectionId)).toEqual(['a'])

    stopBotRelay()
  })

  it('does not dial when Bot Mode is off, even if an outbox event arrives', async () => {
    window.localStorage.setItem(PLUGIN_DECISIONS_KEY, JSON.stringify({ 'hermes-bots': false }))

    const calls = respondWith(() => ({ envelopes: [{ id: 'env-1', target_connection: 'b' }] }))
    const { startBotRelay, stopBotRelay } = await loadRelay()

    startBotRelay()
    await pushAndSettle(1, { connectionId: 'a' })
    await vi.advanceTimersByTimeAsync(RELAY_DRAIN_INTERVAL_MS)

    expect(calls.filter(call => call.method === 'bot_relay.outbox.drain')).toHaveLength(0)

    stopBotRelay()
  })
})

describe('relay-route socket retention (#93594)', () => {
  it('does not poll or retain the non-primary local source of a remote-primary Desktop', async () => {
    hostMock.profileRoutes = vi.fn(async () => [
      route('remote-primary', { primary: true }),
      route('remote-primary', { primary: true, profile: 'research' }),
      route('local', { mode: 'local' }),
      route('local', { mode: 'local', profile: 'research' })
    ])
    const pins = trackRetention()
    const calls = respondWith(() => ({ envelopes: [] }))
    const { startBotRelay, stopBotRelay } = await loadRelay()

    startBotRelay()
    await vi.advanceTimersByTimeAsync(0)
    await pushAndSettle()

    // Only the sole remaining connection's one-time roster clear goes out — once per profile
    // route, since each profile home holds its own roster; the local source is never polled.
    // Two profiles of one connection are not peers: no profiles.list, nothing pinned.
    expect(calls).toEqual([
      { connectionId: 'remote-primary', method: 'bot_relay.roster.sync', params: { agents: [] }, route: route('remote-primary', { primary: true }) },
      {
        connectionId: 'remote-primary',
        method: 'bot_relay.roster.sync',
        params: { agents: [] },
        route: route('remote-primary', { primary: true, profile: 'research' })
      }
    ])
    expect(pins).toHaveLength(0)

    stopBotRelay()
  })

  it('preserves local-primary, multi-remote, and fail-open peer sets', async () => {
    for (const routes of [
      [route('local', { mode: 'local', primary: true }), route('remote-peer')],
      [route('remote-primary', { primary: true }), route('remote-peer')],
      [route('remote-primary'), route('local', { mode: 'local' })],
      [route('remote-primary', { primary: true }), route('local', { mode: 'local', primary: true })],
      [
        route('remote-primary', { primary: true }),
        route('remote-primary', { profile: 'research' }),
        route('local', { mode: 'local' })
      ],
      [
        route('remote-primary', { primary: true }),
        route('local', { mode: 'local' }),
        route('unexpected-local', { mode: 'local' })
      ],
      [
        route('remote-primary', { primary: true }),
        { ...route('remote-peer'), primary: false } as unknown as ProfileRoute,
        route('local', { mode: 'local' })
      ]
    ]) {
      hostMock.profileRoutes = vi.fn(async () => routes)
      const pins = trackRetention()
      const calls = respondWith(() => ({ envelopes: [] }))
      const { startBotRelay, stopBotRelay } = await loadRelay()

      startBotRelay()
      await vi.advanceTimersByTimeAsync(0)
      await pushAndSettle()

      expect(new Set(calls.map(call => call.connectionId))).toEqual(new Set(routes.map(item => item.connectionId)))
      // One profiles.list per connection, however many of its profiles are routed.
      const lists = calls.filter(call => call.method === 'profiles.list').map(call => call.connectionId)
      expect(lists.sort()).toEqual([...new Set(routes.map(item => item.connectionId))].sort())
      // Every eligible profile route (its own socket scope and outbox) is pinned exactly once.
      expect(pins.map(pin => pin.route)).toEqual(routes)

      stopBotRelay()
    }
  })

  it('pins each connection ONCE across many drain ticks', async () => {
    const pins = trackRetention()

    respondWith(() => ({ envelopes: [] }))

    const { startBotRelay, stopBotRelay } = await loadRelay()

    startBotRelay()

    for (let tick = 0; tick < 4; tick += 1) {
      await pushAndSettle()
    }

    expect(pins.map(pin => pin.route.connectionId)).toEqual(['a', 'b'])
    expect(pins.every(pin => !pin.released)).toBe(true)

    stopBotRelay()
  })

  it('releases exactly the pin of a connection that left the registry', async () => {
    const pins = trackRetention()

    respondWith(() => ({ envelopes: [] }))

    const { startBotRelay, stopBotRelay } = await loadRelay()

    startBotRelay()
    await pushAndSettle()

    hostMock.profileRoutes = vi.fn(async () => [route('a'), route('c')])
    await pushAndSettle()

    expect(pins.filter(pin => pin.released).map(pin => pin.route.connectionId)).toEqual(['b'])
    expect(pins.map(pin => pin.route.connectionId)).toEqual(['a', 'b', 'c'])

    stopBotRelay()
  })

  it('drops every pin on stop, and stays idempotent', async () => {
    const pins = trackRetention()

    respondWith(() => ({ envelopes: [] }))

    const { startBotRelay, stopBotRelay } = await loadRelay()

    startBotRelay()
    await pushAndSettle()
    stopBotRelay()

    expect(pins.every(pin => pin.released)).toBe(true)

    // A second stop releases nothing new — the pins are already gone.
    const releasedCount = pins.filter(pin => pin.released).length

    stopBotRelay()
    expect(pins.filter(pin => pin.released)).toHaveLength(releasedCount)
  })

  it('unpins everything when the peer set drops below two connections', async () => {
    // Retention follows the relay-ELIGIBLE set: with nothing to relay,
    // nothing stays pinned.
    const pins = trackRetention()

    respondWith(() => ({ envelopes: [] }))

    const { startBotRelay, stopBotRelay } = await loadRelay()

    startBotRelay()
    await pushAndSettle()
    expect(pins).toHaveLength(2)

    hostMock.profileRoutes = vi.fn(async () => [route('a')])
    await pushAndSettle()

    expect(pins.every(pin => pin.released)).toBe(true)

    stopBotRelay()
  })

  it('is feature-detected: an older shell without the door is a no-op', async () => {
    hostMock.retainProfileSocket = undefined

    respondWith(() => ({ envelopes: [] }))

    const { startBotRelay, stopBotRelay } = await loadRelay()

    startBotRelay()
    await expect(pushAndSettle()).resolves.toBeUndefined()

    stopBotRelay()
  })
})

describe('the roster loop pushes the OTHER connections’ agents', () => {
  it.each([false, true])('discards a stopped roster fetch (restart=%s)', async restart => {
    let release!: () => void

    const held = new Promise<void>(resolve => {
      release = resolve
    })

    let first = true
    let failB = false

    const calls = respondWith(async call => {
      if (call.method === 'profiles.list') {
        if (call.connectionId === 'b' && failB) {
          throw new Error('temporary profile lookup failure')
        }

        if (call.connectionId === 'b' && first) {
          first = false
          await held

          return { profiles: [{ name: 'stale' }] }
        }

        return { profiles: [{ name: 'current' }] }
      }

      return {}
    })

    const { startBotRelay, stopBotRelay } = await loadRelay()
    startBotRelay()
    await vi.advanceTimersByTimeAsync(0)
    expect(calls.filter(call => call.method === 'profiles.list')).toHaveLength(2)
    stopBotRelay()

    if (restart) {
      startBotRelay()
      await vi.advanceTimersByTimeAsync(0)
      expect(calls.filter(call => call.method === 'bot_relay.roster.sync')).toHaveLength(2)
    }

    release()
    await vi.advanceTimersByTimeAsync(0)
    const syncs = calls.filter(call => call.method === 'bot_relay.roster.sync')
    expect(syncs).toHaveLength(restart ? 2 : 0)
    expect(
      syncs.every(call => (call.params.agents as Array<{ profile: string }>).every(row => row.profile === 'current'))
    ).toBe(true)

    if (restart) {
      // A late old response must not poison the new run's fallback cache.
      failB = true
      await vi.advanceTimersByTimeAsync(60_000)
      const later = calls.filter(call => call.method === 'bot_relay.roster.sync').slice(2)
      expect(later).toHaveLength(2)
      expect(
        later.every(call => (call.params.agents as Array<{ profile: string }>).every(row => row.profile === 'current'))
      ).toBe(true)
    }

    stopBotRelay()
  })

  it('a stale run finishing does not free the restarted run’s busy flag', async () => {
    const holds: Record<string, { release: () => void; promise: Promise<void> }> = {}

    for (const id of ['stale', 'current']) {
      let release!: () => void

      const promise = new Promise<void>(resolve => {
        release = resolve
      })

      holds[id] = { promise, release }
    }

    const seen: Record<string, number> = { a: 0, b: 0 }

    const calls = respondWith(async call => {
      if (call.method === 'profiles.list') {
        seen[call.connectionId] += 1

        // Run 1 parks on b, the restarted run parks on a.
        if (call.connectionId === 'b' && seen.b === 1) {
          await holds.stale.promise
        } else if (call.connectionId === 'a' && seen.a === 2) {
          await holds.current.promise
        }

        return { profiles: [{ name: call.connectionId }] }
      }

      return {}
    })

    const { startBotRelay, stopBotRelay } = await loadRelay()
    const listCount = () => calls.filter(call => call.method === 'profiles.list').length

    startBotRelay()
    await vi.advanceTimersByTimeAsync(0)
    stopBotRelay()
    startBotRelay()
    await vi.advanceTimersByTimeAsync(0)
    expect(listCount()).toBe(4)

    // The stale run lands while the restarted run is still in flight; the
    // next tick must still see that run's busy flag, not start a third.
    holds.stale.release()
    await vi.advanceTimersByTimeAsync(60_000)
    expect(listCount()).toBe(4)

    holds.current.release()
    await vi.advanceTimersByTimeAsync(0)
    stopBotRelay()
  })

  it('does not clear a sole gateway after stopping during label lookup', async () => {
    let release!: () => void

    const held = new Promise<void>(resolve => {
      release = resolve
    })

    hostMock.profileRoutes = vi.fn(async () => [route('a')])
    hostMock.connections = vi.fn(async () => {
      await held

      return []
    })
    const calls = respondWith(() => ({}))
    const { startBotRelay, stopBotRelay } = await loadRelay()
    startBotRelay()
    await vi.advanceTimersByTimeAsync(0)
    expect(hostMock.connections).toHaveBeenCalled()
    stopBotRelay()
    release()
    await vi.advanceTimersByTimeAsync(0)
    expect(calls.filter(call => call.method === 'bot_relay.roster.sync')).toEqual([])
    delete hostMock.connections
  })

  it('gives each gateway a union roster that excludes its own agents', async () => {
    const calls = respondWith(call => {
      if (call.method === 'profiles.list') {
        return { profiles: [{ name: call.connectionId === 'a' ? 'default' : 'ops' }] }
      }

      return {}
    })

    const { startBotRelay, stopBotRelay } = await loadRelay()

    startBotRelay()
    await vi.advanceTimersByTimeAsync(0)

    const syncs = calls.filter(call => call.method === 'bot_relay.roster.sync')

    expect(syncs.map(call => call.connectionId)).toEqual(['a', 'b'])
    expect(syncs[0].params.agents).toEqual([
      expect.objectContaining({ connection_id: 'b', handle: 'ops', profile: 'ops' })
    ])
    // The primary profile is published by its callable alias, never "default".
    expect(syncs[1].params.agents).toEqual([
      expect.objectContaining({ connection_id: 'a', handle: 'hermes', profile: 'default' })
    ])

    stopBotRelay()
  })

  it('never conflates a transient fetch failure with an empty connection', async () => {
    // A live machine whose profiles.list blips must not be pushed as absent:
    // the gateway-side liveness check reads "absent from a fresh roster" as
    // definitively offline and refuses enqueues with a false runtime_offline
    // (#93091 item 2).
    let failB = false

    const calls = respondWith(call => {
      if (call.method === 'profiles.list') {
        if (call.connectionId === 'b' && failB) {
          throw new Error('socket blip')
        }

        return { profiles: [{ name: call.connectionId === 'a' ? 'default' : 'ops' }] }
      }

      return {}
    })

    const { startBotRelay, stopBotRelay } = await loadRelay()

    startBotRelay()
    await vi.advanceTimersByTimeAsync(0)
    calls.length = 0

    failB = true
    await vi.advanceTimersByTimeAsync(60_000)

    const pushedToA = calls.find(call => call.method === 'bot_relay.roster.sync' && call.connectionId === 'a')

    expect(pushedToA?.params.agents).toEqual([expect.objectContaining({ profile: 'ops' })])

    stopBotRelay()
  })

  it.each([
    [{ registry: true }, 'This Mac'],
    [{ registry: false }, 'a']
  ])('names the machine by its registry label (%o -> %s)', async ({ registry }, expected) => {
    // tools/bot_mode_probe.py injects "@handle on <connection_label or connection_id>" into every
    // bot's roster, and tools/bot_relay.py names the machine the same way when it refuses a target
    // as offline. The route carries identity only, so the label has to come from the registry —
    // without it every peer bot addresses its teammates by raw connection id. A Desktop build with
    // no registry rejects the call, and the id stays.
    if (registry) {
      hostMock.connections = vi.fn(async () => [
        { id: 'a', label: 'This Mac' },
        { id: 'b', label: 'Noir (cto)' }
      ])
    } else {
      delete hostMock.connections
    }

    const calls = respondWith(call =>
      call.method === 'profiles.list' ? { profiles: [{ name: call.connectionId }] } : {}
    )

    const { startBotRelay, stopBotRelay } = await loadRelay()

    startBotRelay()
    await vi.advanceTimersByTimeAsync(0)

    const pushedToB = calls.find(call => call.method === 'bot_relay.roster.sync' && call.connectionId === 'b')

    expect(pushedToB?.params.agents).toEqual([
      expect.objectContaining({ connection_id: 'a', connection_label: expected, profile: 'a' })
    ])

    stopBotRelay()
  })

  it('drops the cached rows of a connection that genuinely disconnected', async () => {
    const calls = respondWith(call =>
      call.method === 'profiles.list' ? { profiles: [{ name: call.connectionId }] } : {}
    )

    const { startBotRelay, stopBotRelay } = await loadRelay()

    startBotRelay()
    await vi.advanceTimersByTimeAsync(0)

    // 'b' leaves the registry and 'c' arrives: b's agents must not linger.
    hostMock.profileRoutes = vi.fn(async () => [route('a'), route('c')])
    calls.length = 0
    await vi.advanceTimersByTimeAsync(60_000)

    const pushedToA = calls.find(call => call.method === 'bot_relay.roster.sync' && call.connectionId === 'a')

    expect(pushedToA?.params.agents).toEqual([expect.objectContaining({ profile: 'c' })])

    stopBotRelay()
  })

  it('with a single connection it only clears that gateway’s remote roster — there is no peer to relay to', async () => {
    // The one call is the clear: the gateway may still hold a roster pushed
    // while a second machine was registered (see 'forgets a machine that left').
    hostMock.profileRoutes = vi.fn(async () => [route('a')])

    const calls = respondWith(() => ({}))
    const { startBotRelay, stopBotRelay } = await loadRelay()

    startBotRelay()
    await vi.advanceTimersByTimeAsync(0)

    expect(calls).toEqual([
      expect.objectContaining({ connectionId: 'a', method: 'bot_relay.roster.sync', params: { agents: [] } })
    ])

    await vi.advanceTimersByTimeAsync(60_000)
    expect(calls).toHaveLength(1)

    stopBotRelay()
  })

  it('an empty route list before the registry loads does not spend the one roster clear', async () => {
    hostMock.profileRoutes = vi.fn(async () => [])

    const calls = respondWith(() => ({}))
    const { startBotRelay, stopBotRelay } = await loadRelay()

    startBotRelay()
    await vi.advanceTimersByTimeAsync(0)
    expect(calls).toHaveLength(0)

    // The registry arrives with a single connection: it still gets its clear.
    hostMock.profileRoutes = vi.fn(async () => [route('a')])
    await vi.advanceTimersByTimeAsync(60_000)
    expect(calls).toEqual([
      expect.objectContaining({ connectionId: 'a', method: 'bot_relay.roster.sync', params: { agents: [] } })
    ])

    stopBotRelay()
  })
})

describe('the drain loop wires drain → deliver → reply', () => {
  const envelope = {
    id: 'env-1',
    message: 'status?',
    target_connection: 'b',
    target_profile: 'ops'
  }

  it('delivers on the target’s own socket and posts the reply to the sender', async () => {
    const calls = respondWith(call => {
      if (call.method === 'bot_relay.outbox.drain') {
        return { envelopes: call.connectionId === 'a' ? [envelope] : [] }
      }

      if (call.method === 'bot_relay.deliver') {
        return { status: 'settled', delivery_id: envelope.id, admission_id: 'admission-1', reply: 'all green' }
      }

      return {}
    })

    const { startBotRelay, stopBotRelay } = await loadRelay()

    startBotRelay()
    await pushAndSettle()

    expect(calls.find(call => call.method === 'bot_relay.deliver')).toMatchObject({
      connectionId: 'b',
      params: { id: envelope.id, message: 'status?', profile: 'ops' }
    })

    // #93911: the deliver deadline must outlive the backend's own turn bound.
    const deliverCall = (hostMock.requestProfile as ReturnType<typeof vi.fn>).mock.calls.find(
      ([, method]) => method === 'bot_relay.deliver'
    )

    expect(deliverCall?.[3]).toBe(RELAY_DELIVER_TIMEOUT_MS)
    expect(calls.find(call => call.method === 'bot_relay.reply')).toMatchObject({
      connectionId: 'a',
      params: { id: 'env-1', reply: 'all green' }
    })
    // A delivered background DM is this bot's "good turn".
    expect(clearBotAttentionMock).toHaveBeenCalledWith('b::ops')

    stopBotRelay()
  })

  it('drains every sender profile and delivers on the exact target profile', async () => {
    const ops = { ...route('a'), profile: 'ops', targetProfile: 'ops' }
    hostMock.profileRoutes = vi.fn(async () => [route('a'), ops, route('b')])

    const calls = respondWith(call => {
      if (call.method === 'bot_relay.outbox.drain') {return { envelopes: call.route.profile === 'ops' ? [envelope] : [] }}

      if (call.method === 'bot_relay.deliver') {return {status: 'settled', delivery_id: envelope.id, admission_id: 'admission', reply: 'isolated'}}

      return {}
    })

    const {startBotRelay, stopBotRelay} = await loadRelay()
    startBotRelay()
    await pushAndSettle()
    expect(calls.find(call => call.method === 'bot_relay.deliver')?.route).toEqual({...route('b'), profile: 'ops', targetProfile: 'ops'})
    expect(calls.find(call => call.method === 'bot_relay.reply')?.route).toEqual(ops)
    stopBotRelay()
  })

  it('retries the same envelope after pending or lost ACK without replying early', async () => {
    let attempts = 0
    let drained = false

    const calls = respondWith(call => {
      if (call.method === 'bot_relay.outbox.drain') {
        if (call.connectionId !== 'a' || drained) {return { envelopes: [] }}
        drained = true

        return { envelopes: [envelope] }
      }

      if (call.method === 'bot_relay.deliver') {
        attempts += 1

        if (attempts === 1) {throw new Error('socket lost after commit')}

        return { status: attempts === 2 ? 'queued' : 'settled', delivery_id: envelope.id,
          admission_id: 'exact-admission', reply: attempts === 2 ? '' : 'exact reply' }
      }

      return {}
    })

    const { startBotRelay, stopBotRelay } = await loadRelay()
    startBotRelay()
    await pushAndSettle()
    expect(calls.filter(call => call.method === 'bot_relay.reply')).toHaveLength(0)
    await pushAndSettle()
    expect(calls.filter(call => call.method === 'bot_relay.reply')).toHaveLength(0)
    await pushAndSettle()
    const deliveries = calls.filter(call => call.method === 'bot_relay.deliver')
    expect(deliveries).toHaveLength(3)
    expect(deliveries.every(call => call.params.id === envelope.id)).toBe(true)
    expect(calls.find(call => call.method === 'bot_relay.reply')?.params).toEqual({id: envelope.id, reply: 'exact reply'})
    stopBotRelay()
  })

  it('posts a refused receipt back as the sender’s terminal answer, without an admission', async () => {
    // A same-id resend after the FIFO refused the delivery (nothing committed) answers the
    // declared refused result: terminal, so the refusal reaches the sender instead of staying retained.
    const calls = respondWith(call => {
      if (call.method === 'bot_relay.outbox.drain') {return { envelopes: call.connectionId === 'a' ? [envelope] : [] }}

      if (call.method === 'bot_relay.deliver') {
        return { status: 'failed', refused: true, delivery_id: envelope.id, error: 'Bot Chat delivery refused',
          reason: 'agent_blocked', reply: '' }
      }

      return {}
    })

    const { startBotRelay, stopBotRelay } = await loadRelay()
    startBotRelay()
    await pushAndSettle()
    expect(calls.find(call => call.method === 'bot_relay.reply')?.params).toEqual({
      id: envelope.id, error: 'Bot Chat delivery refused', reason: 'agent_blocked'
    })
    stopBotRelay()
  })

  it('retains an answer with neither an admission nor a refusal', async () => {
    const calls = respondWith(call => {
      if (call.method === 'bot_relay.outbox.drain') {return { envelopes: call.connectionId === 'a' ? [envelope] : [] }}

      if (call.method === 'bot_relay.deliver') {return { status: 'failed', delivery_id: envelope.id, error: 'lost' }}

      return {}
    })

    const { startBotRelay, stopBotRelay } = await loadRelay()
    startBotRelay()
    await pushAndSettle()
    expect(calls.filter(call => call.method === 'bot_relay.reply')).toHaveLength(0)
    stopBotRelay()
  })

  it('tells the target which connection the sender is on, so its author id names the machine', async () => {
    const calls = respondWith(call => {
      if (call.method === 'bot_relay.outbox.drain') {
        return {
          envelopes: call.connectionId === 'a' ? [{ ...envelope, from_handle: 'scout', from_profile: 'scout' }] : []
        }
      }

      return { reply: 'ok' }
    })

    const { startBotRelay, stopBotRelay } = await loadRelay()

    startBotRelay()
    await pushAndSettle()

    expect(calls.find(call => call.method === 'bot_relay.deliver')?.params).toMatchObject({
      from_connection: 'a',
      from_handle: 'scout',
      from_profile: 'scout'
    })

    stopBotRelay()
  })

  it('still posts a reply when the target connection is gone — the waiter must never dangle', async () => {
    const calls = respondWith(call =>
      call.method === 'bot_relay.outbox.drain'
        ? { envelopes: call.connectionId === 'a' ? [{ ...envelope, target_connection: 'ghost' }] : [] }
        : {}
    )

    const { startBotRelay, stopBotRelay } = await loadRelay()

    startBotRelay()
    await pushAndSettle()

    expect(calls.some(call => call.method === 'bot_relay.deliver')).toBe(false)
    expect(calls.find(call => call.method === 'bot_relay.reply')?.params.error).toMatch(
      /'ghost' is not connected to this Desktop right now/
    )

    stopBotRelay()
  })

  it('forwards the gateway’s typed failure reason to both the reply and the badge', async () => {
    // #93091: bot_relay.deliver classifies the failed turn and ships the code
    // in `data.reason`; a classified code beats re-parsing free text.
    const failure = Object.assign(new Error('401 invalid x-api-key'), {
      data: { reason: 'provider_auth_or_access' }
    })

    const calls = respondWith(call => {
      if (call.method === 'bot_relay.outbox.drain') {
        return { envelopes: call.connectionId === 'a' ? [envelope] : [] }
      }

      if (call.method === 'bot_relay.deliver') {
        throw failure
      }

      return {}
    })

    const { startBotRelay, stopBotRelay } = await loadRelay()

    startBotRelay()
    await pushAndSettle()

    expect(calls.find(call => call.method === 'bot_relay.reply')?.params).toMatchObject({
      error: '401 invalid x-api-key',
      id: 'env-1',
      reason: 'provider_auth_or_access'
    })
    expect(noteBotAttentionMock).toHaveBeenCalledWith('b::ops', 'provider_auth_or_access')

    stopBotRelay()
  })

  it('skips an older backend that rejects the drain RPC, and keeps going', async () => {
    const calls = respondWith(call => {
      if (call.method === 'bot_relay.outbox.drain') {
        if (call.connectionId === 'a') {
          throw new Error('unknown method')
        }

        return { envelopes: [] }
      }

      return {}
    })

    const { startBotRelay, stopBotRelay } = await loadRelay()

    startBotRelay()
    await pushAndSettle()

    expect(calls.filter(call => call.method === 'bot_relay.outbox.drain').map(call => call.connectionId)).toEqual([
      'a',
      'b'
    ])

    // Deliberate update (8939 follow-up): the skip is still a skip, but the
    // older-backend call is now NOTED once — the reason a connection never
    // relays must be readable in desktop.log instead of living only in this
    // code comment.
    expect(refusalTraces()).toEqual([
      {
        key: 'a bot_relay.outbox.drain',
        value: 'class=method-missing note=backend predates the bot_relay RPCs; relay skips this connection'
      }
    ])

    stopBotRelay()
  })
})

describe('stop halts both loops', () => {
  it('leaves no timer able to reach the gateway after teardown', async () => {
    const calls = respondWith(() => ({ envelopes: [] }))
    const { startBotRelay, stopBotRelay } = await loadRelay()

    startBotRelay()
    await vi.advanceTimersByTimeAsync(0)
    stopBotRelay()
    calls.length = 0

    await vi.advanceTimersByTimeAsync(5 * 60_000)

    expect(calls).toHaveLength(0)
  })

  it('does not leak a mid-drain rerun into the next start', async () => {
    let release!: () => void

    const held = new Promise<void>(resolve => {
      release = resolve
    })

    let drains = 0

    respondWith(async call => {
      if (call.method === 'bot_relay.outbox.drain') {
        drains += 1

        if (drains === 1) {
          await held
        }
      }

      return { envelopes: [] }
    })

    const { startBotRelay, stopBotRelay } = await loadRelay()

    startBotRelay()
    await pushAndSettle()
    await pushAndSettle()
    stopBotRelay()
    release()
    await vi.advanceTimersByTimeAsync(RELAY_PUSH_DEBOUNCE_MS + 10)

    const afterStop = drains

    startBotRelay()
    await vi.advanceTimersByTimeAsync(RELAY_PUSH_DEBOUNCE_MS + 10)

    expect(drains).toBe(afterStop)

    stopBotRelay()
  })
})

describe('the roster loop forgets a machine that left', () => {
  it('clears each remaining gateway’s remote roster once when the peer set drops below two', async () => {
    const calls = respondWith(call => {
      if (call.method === 'profiles.list') {
        return { profiles: [{ name: call.connectionId === 'a' ? 'default' : 'ops' }] }
      }

      return {}
    })

    const { startBotRelay, stopBotRelay } = await loadRelay()

    startBotRelay()
    await vi.advanceTimersByTimeAsync(0)
    expect(calls.filter(call => call.method === 'bot_relay.roster.sync')).toHaveLength(2)
    calls.length = 0

    // b leaves the registry. Without a push, a's gateway keeps ops in its
    // roster (and as a message_agent target) until a second peer shows up.
    hostMock.profileRoutes = vi.fn(async () => [route('a')])
    await vi.advanceTimersByTimeAsync(60_000)

    const syncs = calls.filter(call => call.method === 'bot_relay.roster.sync')
    expect(syncs).toEqual([expect.objectContaining({ connectionId: 'a', params: { agents: [] } })])

    // Once, not on every tick.
    calls.length = 0
    await vi.advanceTimersByTimeAsync(60_000)
    expect(calls.filter(call => call.method === 'bot_relay.roster.sync')).toEqual([])

    // A returning peer starts the union pushes again.
    hostMock.profileRoutes = vi.fn(async () => [route('a'), route('b')])
    await vi.advanceTimersByTimeAsync(60_000)
    expect(calls.filter(call => call.method === 'bot_relay.roster.sync').map(call => call.connectionId)).toEqual([
      'a',
      'b'
    ])

    stopBotRelay()
  })

  it('retries the clear on the next tick when the push fails, instead of spending it', async () => {
    // The clear is one-shot per sole connection, so spending it before the push lands means a
    // failure is never retried: the surviving gateway keeps the departed machine's agents in every
    // bot's prompt, and as message_agent targets, for the life of the Desktop. requestProfile
    // throws on a socket that is not up yet, not only on a backend too old to have the RPC.
    let clearFails = true

    const calls = respondWith(call => {
      if (call.method === 'profiles.list') {
        return { profiles: [{ name: call.connectionId === 'a' ? 'default' : 'ops' }] }
      }

      if (call.method === 'bot_relay.roster.sync' && clearFails && !(call.params.agents as unknown[]).length) {
        throw new Error('Hermes gateway is not connected')
      }

      return {}
    })

    const { startBotRelay, stopBotRelay } = await loadRelay()

    startBotRelay()
    await vi.advanceTimersByTimeAsync(0)
    calls.length = 0
    hostMock.profileRoutes = vi.fn(async () => [route('a')])

    // b leaves; the clear is attempted and fails.
    await vi.advanceTimersByTimeAsync(60_000)
    expect(calls.filter(call => call.method === 'bot_relay.roster.sync')).toHaveLength(1)
    calls.length = 0

    // Next tick must try again rather than treat the roster as already forgotten.
    clearFails = false
    await vi.advanceTimersByTimeAsync(60_000)
    expect(calls.filter(call => call.method === 'bot_relay.roster.sync')).toEqual([
      expect.objectContaining({ connectionId: 'a', params: { agents: [] } })
    ])

    // And once it lands it is spent, exactly as before.
    calls.length = 0
    await vi.advanceTimersByTimeAsync(60_000)
    expect(calls.filter(call => call.method === 'bot_relay.roster.sync')).toEqual([])

    stopBotRelay()
  })

  it('clears the roster of a sole connection that replaced the previous sole one', async () => {
    const calls = respondWith(call => {
      if (call.method === 'profiles.list') {
        return { profiles: [{ name: call.connectionId === 'a' ? 'default' : 'ops' }] }
      }

      return {}
    })

    const { startBotRelay, stopBotRelay } = await loadRelay()

    startBotRelay()
    await vi.advanceTimersByTimeAsync(0)
    hostMock.profileRoutes = vi.fn(async () => [route('a')])
    await vi.advanceTimersByTimeAsync(60_000)
    calls.length = 0

    // a is swapped for c between ticks — still one connection, but c's
    // gateway has never been told the roster is empty.
    hostMock.profileRoutes = vi.fn(async () => [route('c')])
    await vi.advanceTimersByTimeAsync(60_000)

    expect(calls.filter(call => call.method === 'bot_relay.roster.sync').map(call => call.connectionId)).toEqual(['c'])

    stopBotRelay()
  })
})

describe('the drain loop does not let one delivery hold every other gateway’s mail', () => {
  // A long turn on b (up to RELAY_DELIVER_TIMEOUT_MS) must not stop b's own
  // outbox from being claimed, nor a's delivery from running: the gateway
  // checks envelope age against bot_mode.envelope_ttl_seconds at the claim,
  // and the sender's waiter is finite.
  type RelayEnvelopeFixture = { id: string; message: string; target_connection: string; target_profile: string }
  const toB: RelayEnvelopeFixture = { id: 'env-1', message: 'long job', target_connection: 'b', target_profile: 'ops' }
  const toA: RelayEnvelopeFixture = { id: 'env-2', message: 'quick one', target_connection: 'a', target_profile: 'default' }
  // Canonical `bot_relay.deliver` answers carry the exact delivery identity;
  // a reply without it is retained for recovery, never ACKed to the sender.
  const settled = (id: string, reply: string) => ({ status: 'settled', delivery_id: id, admission_id: `adm-${id}`, reply })

  it('claims every outbox first and delivers to different targets concurrently', async () => {
    let releaseB!: (value: { reply: string }) => void

    const pendingB = new Promise<{ reply: string }>(resolve => {
      releaseB = resolve
    }).then(res => settled(toB.id, res.reply))

    const calls = respondWith(call => {
      if (call.method === 'bot_relay.outbox.drain') {
        return { envelopes: call.connectionId === 'a' ? [toB] : [toA] }
      }

      if (call.method === 'bot_relay.deliver') {
        return call.connectionId === 'b' ? pendingB : settled(toA.id, 'done')
      }

      return {}
    })

    const { startBotRelay, stopBotRelay } = await loadRelay()

    startBotRelay()
    await pushAndSettle()

    // b's turn is still running — yet b's outbox was claimed and its envelope delivered on a.
    expect(calls.filter(call => call.method === 'bot_relay.outbox.drain').map(call => call.connectionId)).toEqual([
      'a',
      'b'
    ])
    expect(calls.filter(call => call.method === 'bot_relay.deliver').map(call => call.connectionId)).toEqual(['b', 'a'])
    expect(calls.find(call => call.method === 'bot_relay.reply')).toMatchObject({
      connectionId: 'b',
      params: { id: 'env-2', reply: 'done' }
    })

    releaseB({ reply: 'finally' })
    await vi.advanceTimersByTimeAsync(10)

    expect(calls.filter(call => call.method === 'bot_relay.reply').map(call => call.params.id)).toEqual([
      'env-2',
      'env-1'
    ])

    stopBotRelay()
  })

  it('claims an envelope that lands DURING a long turn and delivers it now; the same target still queues behind', async () => {
    // Issue step 3: the push arrives while b's turn is running. The claim
    // must not wait for that turn (the TTL clock is running on the gateway),
    // a different target is delivered immediately, and a second envelope for
    // the SAME target profile waits for the running turn, in order.
    let releaseB!: (value: { reply: string }) => void

    const pendingB = new Promise<{ reply: string }>(resolve => {
      releaseB = resolve
    }).then(res => settled(toB.id, res.reply))

    const outbox: Record<string, RelayEnvelopeFixture[]> = { a: [toB], b: [] }

    const calls = respondWith(call => {
      if (call.method === 'bot_relay.outbox.drain') {
        return { envelopes: outbox[call.connectionId].splice(0) }
      }

      if (call.method === 'bot_relay.deliver') {
        return call.params.message === 'long job'
          ? pendingB
          : settled(String(call.params.id), `${call.params.message} done`)
      }

      return {}
    })

    const { startBotRelay, stopBotRelay } = await loadRelay()

    startBotRelay()
    await pushAndSettle()
    expect(calls.filter(call => call.method === 'bot_relay.deliver').map(call => call.params.message)).toEqual([
      'long job'
    ])

    // b's turn is running; gateway b now queues one envelope for a and one more for b/ops.
    outbox.b.push(toA, { ...toB, id: 'env-3', message: 'second' })
    await pushAndSettle()

    expect(calls.filter(call => call.method === 'bot_relay.outbox.drain' && call.connectionId === 'b')).toHaveLength(2)
    expect(calls.filter(call => call.method === 'bot_relay.deliver').map(call => call.params.message)).toEqual([
      'long job',
      'quick one'
    ])

    releaseB({ reply: 'long job done' })
    await vi.advanceTimersByTimeAsync(10)

    expect(calls.filter(call => call.method === 'bot_relay.deliver').map(call => call.params.message)).toEqual([
      'long job',
      'quick one',
      'second'
    ])
    expect(calls.filter(call => call.method === 'bot_relay.reply').map(call => call.params.id)).toEqual([
      'env-2',
      'env-1',
      'env-3'
    ])

    stopBotRelay()
  })
})

describe('a standing refusal is not swallowed as an older backend (8939 follow-up)', () => {
  // The two frames must read differently. A backend that PREDATES the RPC
  // answers -32601 → skip quietly forever. A backend that REFUSES with a typed
  // reason (4001 invalid_params / profile_mismatch) is answering no RIGHT NOW;
  // that must surface as a dev-readable line per connection+reason and escalate
  // when it stands. Neither class changes the retry cadence — the roster loop
  // intentionally retries, and pinning that is part of this card.
  const refusalError = (reason: string) => refusedFrame(reason)

  it('writes one refused line on the first roster rejection, not one per retry', async () => {
    // The roster loop retries every 60s by design; that retry must NOT turn
    // into one log line a minute. The first refusal writes; the repeats are
    // silent until the standing threshold.
    const calls = respondWith(call => {
      if (call.method === 'profiles.list') {
        return { profiles: [{ name: call.connectionId }] }
      }

      if (call.method === 'bot_relay.roster.sync' && call.connectionId === 'a') {
        throw refusalError('invalid_params')
      }

      return {}
    })

    const { startBotRelay, stopBotRelay } = await loadRelay()

    startBotRelay()
    await vi.advanceTimersByTimeAsync(60_000 * 5)

    const refusedLines = refusalTraces().filter(line => line.value.startsWith('class=refused'))

    expect(refusedLines).toEqual([
      { key: 'a bot_relay.roster.sync', value: 'class=refused reason=invalid_params count=1' }
    ])
    // Retried on every tick regardless: retry semantics are unchanged.
    expect(calls.filter(call => call.method === 'bot_relay.roster.sync' && call.connectionId === 'a')).toHaveLength(6)

    stopBotRelay()
  })

  it('distinguishes a live-backend refusal from a predating one', async () => {
    // Same relay, two connections: 'a' predates the RPC (-32601), 'b' refuses
    // with a typed 4001. They must produce different classes — that is the
    // whole point of the card.
    const calls = respondWith(call => {
      if (call.method === 'bot_relay.roster.sync') {
        if (call.connectionId === 'a') {
          throw Object.assign(new Error('Method not found'), { code: -32601 })
        }

        throw refusalError('profile_mismatch')
      }

      return {}
    })

    const { startBotRelay, stopBotRelay } = await loadRelay()

    startBotRelay()
    await vi.advanceTimersByTimeAsync(0)

    const traces = refusalTraces()

    expect(traces.find(line => line.key === 'a bot_relay.roster.sync')?.value).toContain('class=method-missing')
    expect(traces.find(line => line.key === 'b bot_relay.roster.sync')?.value).toContain('class=refused')
    expect(traces.find(line => line.key === 'b bot_relay.roster.sync')?.value).toContain('reason=profile_mismatch')
    expect(calls.filter(call => call.method === 'bot_relay.roster.sync')).toHaveLength(2)

    stopBotRelay()
  })

  it('escalates a standing roster refusal with a visible marker', async () => {
    const calls = respondWith(call => {
      if (call.method === 'bot_relay.roster.sync') {
        throw refusalError('invalid_params')
      }

      return {}
    })

    const { startBotRelay, stopBotRelay } = await loadRelay()

    startBotRelay()
    // ESCALATE_AFTER is 10 and the repeat throttle is 60; drive well past the
    // first threshold and confirm the marker lands on BOTH connections (the
    // counters are per connection+reason, never merged).
    await vi.advanceTimersByTimeAsync(60_000 * 75)

    const standing = refusalTraces().filter(line => line.value.includes('STANDING REFUSAL'))

    expect(standing.length).toBeGreaterThanOrEqual(1)
    expect(new Set(standing.map(line => line.key))).toEqual(new Set([
      'a bot_relay.roster.sync',
      'b bot_relay.roster.sync'
    ]))
    // Throttled, not one a tick: over 75 ticks the lines are 1 + 10(escalate)
    // + 70(one repeat) = 3 per connection, not 75.
    const perConnection = calls.filter(c => c.method === 'bot_relay.roster.sync' && c.connectionId === 'a').length

    expect(perConnection).toBeGreaterThan(60)
    expect(refusalTraces().filter(l => l.key === 'a bot_relay.roster.sync').length).toBeLessThanOrEqual(4)

    stopBotRelay()
  })

  it('resolves a connection once the roster push lands again', async () => {
    let refusing = true

    respondWith(call => {
      if (call.method === 'bot_relay.roster.sync' && refusing) {
        throw refusalError('invalid_params')
      }

      return {}
    })

    const { startBotRelay, stopBotRelay } = await loadRelay()

    startBotRelay()
    await vi.advanceTimersByTimeAsync(60_000 * 2)
    refusing = false
    await vi.advanceTimersByTimeAsync(60_000)

    expect(refusalTraces().some(line => line.value.startsWith('resolved refused:'))).toBe(true)

    stopBotRelay()
  })

  it('a typed refusal on the drain claim is visible and does not stop the loop', async () => {
    const envelope = { id: 'env-1', message: 'status?', target_connection: 'b', target_profile: 'ops' }

    const calls = respondWith(call => {
      if (call.method === 'bot_relay.outbox.drain') {
        if (call.connectionId === 'a') {
          throw refusalError('profile_mismatch')
        }

        return { envelopes: [envelope] }
      }

      return { envelopes: [] }
    })

    const { startBotRelay, stopBotRelay } = await loadRelay()

    startBotRelay()
    await pushAndSettle()

    // b's drain still ran and its envelope still delivered despite a's refusal.
    expect(calls.some(call => call.method === 'bot_relay.deliver')).toBe(true)
    expect(refusalTraces().find(line => line.key === 'a bot_relay.outbox.drain')?.value).toContain(
      'reason=profile_mismatch'
    )

    stopBotRelay()
  })

  it('a standing reply refusal is visible and keeps the envelope pinned for the next drain', async () => {
    // The reply ACK is the LAST leg of the waiter contract. If the sender
    // gateway refuses it (4001), the delivery already settled on the target —
    // swallowing that here strands the sender's waiter on a timeout while the
    // envelope rides every drain forever, exactly the 8939 silence. It is
    // counted like the other relay legs; the pin logic itself is unchanged.
    const envelope = { id: 'env-9', message: 'status?', target_connection: 'b', target_profile: 'ops' }
    let replyFails = true
    let drained = false

    const calls = respondWith(call => {
      if (call.method === 'bot_relay.outbox.drain') {
        if (call.connectionId === 'a' && !drained) {
          drained = true

          return { envelopes: [envelope] }
        }

        return { envelopes: [] }
      }

      if (call.method === 'bot_relay.deliver') {
        return { status: 'settled', delivery_id: envelope.id, admission_id: 'adm-9', reply: 'ok' }
      }

      if (call.method === 'bot_relay.reply' && replyFails) {
        throw refusalError('invalid_params')
      }

      return {}
    })

    const { startBotRelay, stopBotRelay } = await loadRelay()

    startBotRelay()
    await pushAndSettle()

    expect(calls.filter(call => call.method === 'bot_relay.deliver')).toHaveLength(1)
    expect(refusalTraces().filter(line => line.key === 'a bot_relay.reply')).toEqual([
      { key: 'a bot_relay.reply', value: 'class=refused reason=invalid_params count=1' }
    ])

    // The refused ACK leaves the envelope pinned: it rides the next drain.
    await pushAndSettle()
    expect(calls.filter(call => call.method === 'bot_relay.deliver')).toHaveLength(2)

    // Once the sender takes the reply again the ledger resolves — and the pin
    // clears, so the envelope stops riding. (The count is the count of
    // REFUSALS; the third attempt is the success that resolves it.)
    replyFails = false
    await pushAndSettle()
    expect(refusalTraces().map(line => line.value)).toContain('resolved refused:invalid_params after 2 refusals')
    await pushAndSettle()
    expect(calls.filter(call => call.method === 'bot_relay.deliver')).toHaveLength(3)

    stopBotRelay()
  })
})
