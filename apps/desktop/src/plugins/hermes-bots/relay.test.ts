// @vitest-environment jsdom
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
 *
 * Everything is driven through the two real lifecycle doors, `startBotRelay` /
 * `stopBotRelay`; only the SDK `host` and the attention hooks are mocked.
 */

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { RELAY_DELIVER_TIMEOUT_MS, RELAY_REPLY_WAIT_MS } from './relay-budget'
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

beforeEach(() => {
  vi.useFakeTimers()
  vi.clearAllMocks()
  window.localStorage.removeItem(PLUGIN_DECISIONS_KEY)
  hostMock.onEvent = vi.fn(() => vi.fn())
  hostMock.profileRoutes = vi.fn(async () => [route('a'), route('b')])
  hostMock.requestProfile = vi.fn(async () => ({}))
  hostMock.retainProfileSocket = vi.fn(() => vi.fn())
  delete hostMock.connections
  delete hostMock.relayOwnerId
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

  it('subscribes to the outbox event and disposes the subscription on stop', async () => {
    const unsubscribe = vi.fn()

    hostMock.onEvent = vi.fn(() => unsubscribe)

    const { startBotRelay, stopBotRelay } = await loadRelay()

    startBotRelay()
    expect(hostMock.onEvent).toHaveBeenCalledWith('bot_relay.outbox.pending', expect.any(Function))

    stopBotRelay()
    expect(unsubscribe).toHaveBeenCalledTimes(1)
  })
})

describe('the 30s drain does not open a gateway socket with nothing to deliver (#118856)', () => {
  it('does not dial when the push door is present and no route has outbox work', async () => {
    const calls = respondWith(() => ({ envelopes: [] }))
    const { startBotRelay, stopBotRelay } = await loadRelay()

    startBotRelay()
    // The first tick asks each route once (#147756: a claim left by an earlier
    // Desktop is announced by nothing). Idle cost is what follows it.
    await vi.advanceTimersByTimeAsync(RELAY_DRAIN_INTERVAL_MS)
    expect(calls.filter(call => call.method === 'bot_relay.outbox.drain').map(call => call.connectionId)).toEqual(['a', 'b'])
    calls.length = 0

    await vi.advanceTimersByTimeAsync(RELAY_DRAIN_INTERVAL_MS)

    expect(calls.filter(call => call.method === 'bot_relay.outbox.drain')).toHaveLength(0)

    stopBotRelay()
  })

  it('does not dial a route that did not signal outbox work', async () => {
    const calls = respondWith(() => ({ envelopes: [] }))
    const { startBotRelay, stopBotRelay } = await loadRelay()

    startBotRelay()
    // The first tick asks each route once (#147756: a claim left by an earlier
    // Desktop is announced by nothing). Idle cost is what follows it.
    await vi.advanceTimersByTimeAsync(RELAY_DRAIN_INTERVAL_MS)
    expect(calls.filter(call => call.method === 'bot_relay.outbox.drain').map(call => call.connectionId)).toEqual(['a', 'b'])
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
    // bots/roster_probe.py injects "@handle on <connection_label or connection_id>" into every
    // bot's roster, and bots/relay.py names the machine the same way when it refuses a target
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

  it.each([
    [true, 'f'.repeat(32)],
    [false, undefined]
  ])('tells each gateway which Desktop is publishing (registry door: %s)', async (hasDoor, expected) => {
    // Several Desktops can hold a line to one gateway, and each names its own machine `local`, so
    // a roster row and an envelope mean nothing without the Desktop they belong to: the gateway
    // keeps a roster per publisher and hands a Desktop only the envelopes it addressed. A shell
    // without the door sends nothing and keeps the single-Desktop behaviour.
    if (hasDoor) {
      hostMock.relayOwnerId = vi.fn(async () => 'f'.repeat(32))
    } else {
      delete hostMock.relayOwnerId
    }

    const calls = respondWith(call =>
      call.method === 'profiles.list' ? { profiles: [{ name: call.connectionId }] } : { envelopes: [] }
    )

    const { startBotRelay, stopBotRelay } = await loadRelay()

    startBotRelay()
    await vi.advanceTimersByTimeAsync(0)
    await pushAndSettle()

    const sync = calls.find(call => call.method === 'bot_relay.roster.sync')!
    const drain = calls.find(call => call.method === 'bot_relay.outbox.drain')!

    expect(sync.params.desktop).toBe(expected)
    expect(drain.params.desktop).toBe(expected)

    stopBotRelay()
  })

  it('names this Desktop on the roster-clearing push, or the gateway keeps the departed machine', async () => {
    // A gateway replaces only the calling Desktop's rows, so an unnamed clear would leave them.
    hostMock.relayOwnerId = vi.fn(async () => 'f'.repeat(32))
    hostMock.profileRoutes = vi.fn(async () => [route('a')])

    const calls = respondWith(() => ({}))
    const { startBotRelay, stopBotRelay } = await loadRelay()

    startBotRelay()
    await vi.advanceTimersByTimeAsync(0)

    expect(calls.map(call => call.params)).toEqual([{ agents: [], desktop: 'f'.repeat(32) }])

    stopBotRelay()
  })

  it.each([
    [4000, undefined],
    [4001, { reason: 'invalid_params' }]
  ])('asks a gateway that predates the identity without it, from its first refusal on (%s)', async (code, data) => {
    // Remote machines update on their own schedule, and their params are a closed set: the
    // unknown key is refused (4000 on the legacy door, 4001 on the session authority's), and a
    // swallowed refusal would stop the relay to that machine.
    hostMock.relayOwnerId = vi.fn(async () => 'f'.repeat(32))

    const calls = respondWith(call => {
      if (call.connectionId === 'a' && 'desktop' in call.params) {
        throw Object.assign(new Error('invalid params'), { code, data })
      }

      return call.method === 'profiles.list' ? { profiles: [{ name: call.connectionId }] } : { envelopes: [] }
    })

    const { startBotRelay, stopBotRelay } = await loadRelay()

    startBotRelay()
    await vi.advanceTimersByTimeAsync(0)
    await vi.advanceTimersByTimeAsync(60_000)

    const named = (connectionId: string) =>
      calls
        .filter(call => call.method === 'bot_relay.roster.sync' && call.connectionId === connectionId)
        .map(call => call.params.desktop)

    expect(named('a')).toEqual(['f'.repeat(32), undefined, undefined])
    expect(named('b')).toEqual(['f'.repeat(32), 'f'.repeat(32)])

    stopBotRelay()
  })

  it('keeps naming itself to a gateway that refused for another reason', async () => {
    // The session authority answers 4001 for a profile that is still starting, too. Dropping the
    // identity then would leave this Desktop's own envelopes unclaimed once the profile is up.
    hostMock.relayOwnerId = vi.fn(async () => 'f'.repeat(32))

    let refusals = 1

    const calls = respondWith(call => {
      if (call.method === 'bot_relay.roster.sync' && call.connectionId === 'a' && refusals-- > 0) {
        throw Object.assign(new Error('runtime_draining'), { code: 4001, data: { reason: 'runtime_draining' } })
      }

      return call.method === 'profiles.list' ? { profiles: [{ name: call.connectionId }] } : { envelopes: [] }
    })

    const { startBotRelay, stopBotRelay } = await loadRelay()

    startBotRelay()
    await vi.advanceTimersByTimeAsync(0)
    await vi.advanceTimersByTimeAsync(60_000)

    expect(
      calls
        .filter(call => call.method === 'bot_relay.roster.sync' && call.connectionId === 'a')
        .map(call => call.params.desktop)
    ).toEqual(['f'.repeat(32), 'f'.repeat(32)])

    stopBotRelay()
  })

  it('tells peers which machine each row reaches, without passing its install id around', async () => {
    // Two Desktops that register one machine publish the same hash, so a gateway shows it once.
    const calls = respondWith(call =>
      call.method === 'profiles.list' ? { install_id: 'install-of-' + call.connectionId, profiles: [{ name: 'p' }] } : {}
    )

    const { startBotRelay, stopBotRelay } = await loadRelay()

    startBotRelay()
    // The digest settles off the fake clock, so wait for the pushes themselves.
    await vi.waitFor(() => expect(calls.filter(call => call.method === 'bot_relay.roster.sync')).toHaveLength(2))

    const install = (to: string) =>
      (calls.find(call => call.method === 'bot_relay.roster.sync' && call.connectionId === to)!.params.agents as any[])[0]
        .install

    expect(install('a')).toMatch(/^[0-9a-f]{32}$/)
    expect(install('a')).not.toBe(install('b'))
    expect(JSON.stringify(calls.filter(call => call.method === 'bot_relay.roster.sync'))).not.toContain('install-of-')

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

      if (call.method === 'bot_delivery.list') {return { sender: 'ops', deliveries: [] }}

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

  it('does not replay a previous claim on a legacy target when new mail triggers startup', async () => {
    const calls = respondWith(call => {
      if (call.method === 'bot_relay.outbox.drain' && call.connectionId === 'a') {
        return { envelopes: [{ ...envelope, canonical_delivery_v1: true }] }
      }
      if (call.method === 'bot_delivery.list') {throw new Error('method not found')}

      return { reply: 'legacy' }
    })
    const { startBotRelay, stopBotRelay } = await loadRelay()

    startBotRelay()
    await pushAndSettle()
    await vi.advanceTimersByTimeAsync(RELAY_DRAIN_INTERVAL_MS)
    expect(calls.filter(call => call.method === 'bot_relay.deliver')).toHaveLength(0)
    stopBotRelay()
  })

  it('does not replay an identity-less legacy turn on the timer or a later push', async () => {
    const calls = respondWith(call => {
      if (call.method === 'bot_relay.outbox.drain' && call.connectionId === 'a') {return { envelopes: [envelope] }}
      if (call.method === 'bot_relay.deliver') {return { reply: 'legacy' }}

      return {}
    })
    const { startBotRelay, stopBotRelay } = await loadRelay()

    startBotRelay()
    await pushAndSettle()
    await vi.advanceTimersByTimeAsync(RELAY_DRAIN_INTERVAL_MS)
    await pushAndSettle()
    expect(calls.filter(call => call.method === 'bot_relay.deliver')).toHaveLength(1)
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

  it('backs off a failing profile without repeating successful clears on the same connection', async () => {
    hostMock.profileRoutes = vi.fn(async () => [route('a'), route('a', { profile: 'ops' })])
    let offline = true
    const calls = respondWith(async call => {
      if (call.method === 'bot_relay.roster.sync' && call.route.profile === 'ops' && offline) {
        await new Promise(resolve => setTimeout(resolve, 100))
        throw new Error('Gateway is parked')
      }

      return {}
    })
    const clears = () => calls.filter(call => call.method === 'bot_relay.roster.sync').map(call => call.route.profile)
    const { startBotRelay, stopBotRelay } = await loadRelay()

    startBotRelay()
    await vi.advanceTimersByTimeAsync(60_100)
    expect(clears()).toEqual(['default', 'ops', 'ops'])

    // Attempts at minutes 0, 1, 3, 7 and 15. The next delay caps at eight ticks.
    await vi.advanceTimersByTimeAsync(21 * 60_000)
    expect(clears()).toEqual(['default', 'ops', 'ops', 'ops', 'ops', 'ops'])

    offline = false
    await vi.advanceTimersByTimeAsync(60_000)
    expect(clears()).toHaveLength(7)
    await vi.advanceTimersByTimeAsync(8 * 60_000)
    expect(clears()).toHaveLength(7)

    stopBotRelay()
  })

  it.each(['updated', 'removed'] as const)('forgets successes and backoff when a connection is %s', async reason => {
    const off = vi.fn()
    let notify: ((event: { connectionId: string; reason: string }) => void) | undefined
    hostMock.onConnectionsChanged = (listener: typeof notify) => {
      notify = listener

      return off
    }
    hostMock.profileRoutes = vi.fn(async () => [route('a'), route('a', { profile: 'ops' })])
    const calls = respondWith(call => {
      if (call.method === 'bot_relay.roster.sync' && call.route.profile === 'ops') {
        throw new Error('Gateway is parked')
      }

      return {}
    })
    const { startBotRelay, stopBotRelay } = await loadRelay()

    try {
      startBotRelay()
      await vi.advanceTimersByTimeAsync(15 * 60_000)
      calls.length = 0

      notify?.({ connectionId: 'b', reason })
      notify?.({ connectionId: 'a', reason: 'saved' })
      await vi.advanceTimersByTimeAsync(60_000)
      expect(calls.filter(call => call.method === 'bot_relay.roster.sync')).toHaveLength(0)
      notify?.({ connectionId: 'a', reason })
      await vi.advanceTimersByTimeAsync(60_000)
      expect(calls.filter(call => call.method === 'bot_relay.roster.sync').map(call => call.route.profile)).toEqual([
        'default',
        'ops'
      ])
    } finally {
      stopBotRelay()
      delete hostMock.onConnectionsChanged
    }

    expect(off).toHaveBeenCalledOnce()
  })

  it('does not remember a late roster clear from the previous endpoint', async () => {
    let notify: ((event: { connectionId: string; reason: string }) => void) | undefined
    hostMock.onConnectionsChanged = (listener: typeof notify) => {
      notify = listener

      return vi.fn()
    }
    hostMock.connections = vi.fn(async () => [{ id: 'a' }])
    hostMock.profileRoutes = vi.fn(async () => [route('a')])
    const calls = respondWith(async call => {
      if (call.method === 'bot_relay.roster.sync') {
        await new Promise(resolve => setTimeout(resolve, 100))
      }

      return {}
    })
    const { startBotRelay, stopBotRelay } = await loadRelay()

    try {
      startBotRelay()
      await vi.advanceTimersByTimeAsync(50)
      notify?.({ connectionId: 'a', reason: 'updated' })
      await vi.advanceTimersByTimeAsync(2 * 60_000)
      expect(calls.filter(call => call.method === 'bot_relay.roster.sync')).toHaveLength(2)
    } finally {
      stopBotRelay()
      delete hostMock.onConnectionsChanged
    }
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

  it('does not start the cross-connection relay inside a relayed browser pop-out window', async () => {
    document.documentElement.dataset.hermesDesktopHost = 'browser'
    window.history.replaceState(null, '', '/?win=secondary&connectionId=mini&profile=default#/m1')
    hostMock.profileRoutes = vi.fn(async () => [
      { connectionId: 'local', profile: 'default' },
      { connectionId: 'mini', profile: 'default' }
    ])
    hostMock.requestProfile = vi.fn(async () => ({}))

    try {
      const { startBotRelay, stopBotRelay } = await loadRelay()
      startBotRelay()
      await vi.advanceTimersByTimeAsync(1_000)

      expect(hostMock.profileRoutes).not.toHaveBeenCalled()
      expect(hostMock.requestProfile).not.toHaveBeenCalled()
      expect(hostMock.onEvent).not.toHaveBeenCalled()
      stopBotRelay()
    } finally {
      delete document.documentElement.dataset.hermesDesktopHost
      window.history.replaceState(null, '', '/#/')
    }
  })

  it('keeps the cross-connection relay running in native Electron secondary session windows', async () => {
    delete document.documentElement.dataset.hermesDesktopHost
    window.history.replaceState(null, '', '/?win=secondary&connectionId=mini&profile=default#/m1')
    hostMock.profileRoutes = vi.fn(async () => [
      { connectionId: 'local', profile: 'default' },
      { connectionId: 'mini', profile: 'default' }
    ])
    hostMock.requestProfile = vi.fn(async () => ({}))

    try {
      const { startBotRelay, stopBotRelay } = await loadRelay()
      startBotRelay()
      await vi.advanceTimersByTimeAsync(1_000)

      expect(hostMock.profileRoutes).toHaveBeenCalled()
      expect(hostMock.onEvent).toHaveBeenCalledWith('bot_relay.outbox.pending', expect.any(Function))
      stopBotRelay()
    } finally {
      window.history.replaceState(null, '', '/#/')
    }
  })
})

describe('a reply that settles after admission reaches the sender on its own (#147756)', () => {
  // Both gateways by contract, not scripted per call. The sender offers a fresh
  // envelope once, then replays every claimed one without a reply, and keeps
  // the first reply per id. The target admits one turn per id and answers
  // `queued` until `finished` holds that turn's reply. The outbox signal fires
  // for a new envelope only, so nothing below fires it after the send.
  const MINUTE = 60_000
  const first = { canonical_delivery_v1: true, id: 'env-1', message: 'status?', target_connection: 'b', target_profile: 'default' }
  const second = { ...first, id: 'env-2' }

  function gateways() {
    const state = {
      claimed: [] as (typeof first)[],
      dropNextDeliver: false,
      finished: new Map<string, string>(),
      outbox: [] as (typeof first)[],
      replies: [] as Record<string, unknown>[],
      turns: new Map<string, number>()
    }

    const calls = respondWith(call => {
      // v0.22.5 already advertises durable admission, but predates bot_delivery.list.
      if (call.method === 'runtime.describe') {return { capabilities: ['durable-admission-v1'] }}

      if (call.method === 'bot_relay.outbox.drain' && call.connectionId === 'a') {
        const answered = new Set(state.replies.map(reply => reply.id))
        const offered = [...state.claimed.filter(row => !answered.has(row.id)), ...state.outbox]

        state.claimed.push(...state.outbox.splice(0))

        return { envelopes: offered }
      }

      if (call.method === 'bot_relay.deliver') {
        const id = String(call.params.id)

        state.turns.set(id, state.turns.get(id) ?? 1)

        if (state.dropNextDeliver) {
          state.dropNextDeliver = false

          throw new Error('socket closed')
        }

        const reply = state.finished.get(id)

        return { status: reply === undefined ? 'queued' : 'settled', delivery_id: id, admission_id: `adm-${id}`, reply: reply ?? '' }
      }

      if (call.method === 'bot_relay.reply' && !state.replies.some(reply => reply.id === call.params.id)) {
        state.replies.push(call.params)
      }

      return {}
    })

    return Object.assign(state, { deliveries: () => calls.filter(call => call.method === 'bot_relay.deliver').length })
  }

  async function send(state: ReturnType<typeof gateways>, envelope: typeof first) {
    state.outbox.push(envelope)
    await pushAndSettle(1, { connectionId: 'a' })
  }

  it('posts the reply under the same id with no further outbox event, and runs the turn once', async () => {
    const state = gateways()
    const { startBotRelay, stopBotRelay } = await loadRelay()

    startBotRelay()
    await send(state, first)
    expect(state.replies).toEqual([])

    await vi.advanceTimersByTimeAsync(3 * MINUTE)
    state.finished.set(first.id, 'all green')
    await vi.advanceTimersByTimeAsync(MINUTE)

    expect(state.replies).toEqual([{ id: first.id, reply: 'all green' }])
    expect(state.turns.get(first.id)).toBe(1)

    const asked = state.deliveries()

    await vi.advanceTimersByTimeAsync(5 * MINUTE)
    expect(state.deliveries()).toBe(asked)
    stopBotRelay()
  })

  it('survives a check that fails in transit', async () => {
    const state = gateways()
    const { startBotRelay, stopBotRelay } = await loadRelay()

    startBotRelay()
    await send(state, first)
    state.dropNextDeliver = true
    await vi.advanceTimersByTimeAsync(MINUTE)
    state.finished.set(first.id, 'all green')
    await vi.advanceTimersByTimeAsync(MINUTE)

    expect(state.replies).toEqual([{ id: first.id, reply: 'all green' }])
    stopBotRelay()
  })

  it('does not hold a second message to the same bot behind the first turn', async () => {
    const state = gateways()
    const { startBotRelay, stopBotRelay } = await loadRelay()

    startBotRelay()
    await send(state, first)
    await vi.advanceTimersByTimeAsync(5 * MINUTE)
    await send(state, second)
    state.finished.set(second.id, 'quick')
    await vi.advanceTimersByTimeAsync(5000)

    expect(state.replies).toEqual([{ id: second.id, reply: 'quick' }])
    stopBotRelay()
  })

  it('waits out a target connection that drops mid-turn instead of reporting it gone', async () => {
    const state = gateways()
    const { startBotRelay, stopBotRelay } = await loadRelay()

    startBotRelay()
    await send(state, first)
    ;(hostMock.profileRoutes as ReturnType<typeof vi.fn>).mockImplementation(async () => [route('a'), route('c')])
    await vi.advanceTimersByTimeAsync(MINUTE)
    expect(state.replies).toEqual([])

    state.finished.set(first.id, 'still here')
    ;(hostMock.profileRoutes as ReturnType<typeof vi.fn>).mockImplementation(async () => [route('a'), route('b')])
    await vi.advanceTimersByTimeAsync(MINUTE)

    expect(state.replies).toEqual([{ id: first.id, reply: 'still here' }])
    stopBotRelay()
  })

  it('stops asking once the sender has stopped waiting', async () => {
    const state = gateways()
    const { startBotRelay, stopBotRelay } = await loadRelay()

    startBotRelay()
    await send(state, first)
    await vi.advanceTimersByTimeAsync(RELAY_REPLY_WAIT_MS + MINUTE)

    const asked = state.deliveries()

    await vi.advanceTimersByTimeAsync(10 * MINUTE)
    expect(state.deliveries()).toBe(asked)
    expect(state.replies).toEqual([])
    stopBotRelay()
  })

  it('keeps the original deadline after a lost first answer and a disconnect', async () => {
    const state = gateways()
    const { startBotRelay, stopBotRelay } = await loadRelay()
    const old = { ...first, created_at: (Date.now() - RELAY_REPLY_WAIT_MS + 25_000) / 1000 }

    startBotRelay()
    state.dropNextDeliver = true
    await send(state, old)
    ;(hostMock.profileRoutes as ReturnType<typeof vi.fn>).mockResolvedValue([route('a'), route('c')])
    await vi.advanceTimersByTimeAsync(5000)
    expect(state.replies).toEqual([])
    ;(hostMock.profileRoutes as ReturnType<typeof vi.fn>).mockResolvedValue([route('a'), route('b')])
    await vi.advanceTimersByTimeAsync(25_000)
    const asked = state.deliveries()

    expect(asked).toBeGreaterThan(1)
    await vi.advanceTimersByTimeAsync(MINUTE)
    expect(state.deliveries()).toBe(asked)
    stopBotRelay()
  })

  it('recovers a claim an earlier Desktop left, without rerunning its turn', async () => {
    const state = gateways()

    state.claimed.push(first)
    state.turns.set(first.id, 1)
    state.finished.set(first.id, 'done while you were away')

    const { startBotRelay, stopBotRelay } = await loadRelay()

    startBotRelay()
    await vi.advanceTimersByTimeAsync(MINUTE)

    expect(state.replies).toEqual([{ id: first.id, reply: 'done while you were away' }])
    expect(state.turns.get(first.id)).toBe(1)
    stopBotRelay()
  })

  it('recovers a claim when its sender connection rejoins', async () => {
    const state = gateways()
    const { startBotRelay, stopBotRelay } = await loadRelay()

    startBotRelay()
    await vi.advanceTimersByTimeAsync(MINUTE)
    ;(hostMock.profileRoutes as ReturnType<typeof vi.fn>).mockImplementation(async () => [route('b'), route('c')])
    await vi.advanceTimersByTimeAsync(MINUTE)

    state.claimed.push(first)
    state.finished.set(first.id, 'back')
    ;(hostMock.profileRoutes as ReturnType<typeof vi.fn>).mockImplementation(async () => [route('a'), route('b')])
    await vi.advanceTimersByTimeAsync(MINUTE)

    expect(state.replies).toEqual([{ id: first.id, reply: 'back' }])
    stopBotRelay()
  })

  it('skips host.profileRoutes on drain and cleared sole-connection ticks when fewer than two connections exist', async () => {
    vi.useFakeTimers()
    const connections = [{ id: 'local', label: 'This machine' }]
    hostMock.connections = vi.fn(async () => [...connections])
    const profileRoutes = vi.fn(async () => connections.map(entry => route(entry.id)))
    hostMock.profileRoutes = profileRoutes
    hostMock.requestProfile = vi.fn(async () => ({ ok: true }))
    hostMock.onEvent = vi.fn(() => () => undefined)

    const { startBotRelay, stopBotRelay } = await loadRelay()

    startBotRelay()
    await vi.advanceTimersByTimeAsync(0)
    // One initial read clears the sole connection's stale relay roster.
    expect(profileRoutes).toHaveBeenCalledTimes(1)

    // Five idle minutes with a single connection: zero additional profileRoutes polls.
    await vi.advanceTimersByTimeAsync(5 * 60_000)
    expect(profileRoutes).toHaveBeenCalledTimes(1)

    // Once a second connection joins, the next tick enumerates routes again.
    connections.push({ id: 'vps', label: 'VPS' })
    await vi.advanceTimersByTimeAsync(RELAY_DRAIN_INTERVAL_MS)
    expect(profileRoutes.mock.calls.length).toBeGreaterThanOrEqual(2)

    stopBotRelay()
    delete hostMock.connections
  })
})