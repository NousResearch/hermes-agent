// @vitest-environment jsdom
import { registryBackendScopeKey } from '@hermes/shared'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { deferred } from '../test/deferred'

import { gatewayState } from './gateway-registry-state'

// Bot-relay socket retention (#93594): the desktop bot relay RPCs every
// registered connection on its drain loop through requestGatewayForAgent's
// per-request lease. With nothing else holding the entry, the refcount hit 0
// after every tick and the pooled socket was disposed — a fresh WebSocket
// dial + teardown per registered connection every 4 seconds, flooding the
// gateway logs with connect/disconnect pairs. retainGatewayForRelay pins the
// route's pooled entry for the relay's active lifetime; releasing (stopBotRelay
// / plugin dispose) restores dispose-at-refcount-0. Local routes are exempt so
// the idle reaper can still reclaim spawned local backends.

const gatewayMocks = vi.hoisted(() => ({
  constructions: 0,
  connect: vi.fn(async (_wsUrl: string): Promise<void> => undefined),
  setConnection: vi.fn(),
  setGatewayState: vi.fn()
}))

vi.mock('@/hermes', () => ({
  setApiRequestConnection: vi.fn(),
  HermesGateway: class {
    connectionState = 'closed'
    constructor() {
      gatewayMocks.constructions += 1
    }
    connect = async (wsUrl: string): Promise<void> => {
      await gatewayMocks.connect(wsUrl)
      this.connectionState = 'open'
    }
    close = (): void => {
      this.connectionState = 'closed'
    }
    request = async (): Promise<unknown> => ({})
    onEvent = vi.fn(() => () => {})
    onState = vi.fn(() => () => {})
  }
}))
vi.mock('@/store/session', () => ({
  setConnection: gatewayMocks.setConnection,
  setGatewayState: gatewayMocks.setGatewayState
}))
vi.mock('@/store/notify-baseline', () => ({ markNativeNotifyBaseline: vi.fn() }))

const {
  closeSecondaryGateways,
  configureGatewayRegistry,
  disposeSecondariesForConnection,
  ensureActiveGatewayOpen,
  openGatewayForAgent,
  pruneSecondaryGateways,
  reconnectSecondaryGateways,
  requestGatewayForAgent,
  retainGatewayForAgent,
  retainGatewayForRelay,
  setPrimaryGateway
} = await import('./gateway')

const agentConn = {
  authMode: 'token',
  baseUrl: 'https://homelab.invalid',
  mode: 'remote',
  profile: 'research',
  token: 'fake-test-token',
  wsUrl: 'wss://homelab.invalid/api/ws?token=fake-test-token'
}

function installDesktop(): void {
  ;(window as unknown as { hermesDesktop: unknown }).hermesDesktop = {
    getConnection: vi.fn(async () => agentConn),
    getConnectionFor: vi.fn(async () => agentConn)
  }
}

beforeEach(() => {
  configureGatewayRegistry({ onEvent: vi.fn() })
  setPrimaryGateway({ connectionState: 'open' } as never, 'default')
  installDesktop()
  gatewayMocks.constructions = 0
})

afterEach(() => {
  closeSecondaryGateways()
  vi.clearAllMocks()
  delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
})

describe('background dials on a shared connection', () => {
  afterEach(() => {
    vi.useRealTimers()
    gatewayMocks.connect.mockReset().mockResolvedValue(undefined)
  })

  function holdDials() {
    vi.useFakeTimers()
    const gates = Array.from({ length: 6 }, () => deferred())

    for (const gate of gates) {
      gatewayMocks.connect.mockImplementationOnce(() => gate.promise)
    }

    return gates
  }

  it('limits redials after a connection edit until each sibling settles', async () => {
    await Promise.all(Array.from({ length: 6 }, (_, i) => openGatewayForAgent('a', `edit${i}`)))
    expect(gatewayMocks.connect).toHaveBeenCalledTimes(6)
    gatewayMocks.connect.mockClear()
    const gates = holdDials()
    disposeSecondariesForConnection('a', { redial: true })
    await vi.advanceTimersByTimeAsync(0)
    await vi.dynamicImportSettled()
    expect(gatewayMocks.connect).toHaveBeenCalledTimes(4)
    gates[0].resolve()
    await vi.advanceTimersByTimeAsync(0)
    await vi.dynamicImportSettled()
    expect(gatewayMocks.connect).toHaveBeenCalledTimes(5)
    gates.forEach(gate => gate.resolve())
    await vi.advanceTimersByTimeAsync(0)
    await vi.dynamicImportSettled()
    expect(gatewayMocks.connect).toHaveBeenCalledTimes(6)
  })

  it('limits background retains but lets a user turn dial immediately', async () => {
    const gates = holdDials()
    const retains = gates.map((_, i) => retainGatewayForAgent('a', `p${i}`))
    await vi.advanceTimersByTimeAsync(0)
    expect(gatewayMocks.connect).toHaveBeenCalledTimes(4)
    const turn = retainGatewayForAgent('a', 'active', { userTurn: true })
    await vi.advanceTimersByTimeAsync(0)
    expect(gatewayMocks.connect).toHaveBeenCalledTimes(5)
    gates[4].resolve()
    const release = await turn
    release()
    for (const i of [0, 1]) {
      gates[i].resolve()
      await vi.advanceTimersByTimeAsync(0)
      expect(gatewayMocks.connect).toHaveBeenCalledTimes(6 + i)
    }
    gates.forEach(gate => gate.resolve())
    const releases = await Promise.all(retains)
    releases.forEach(drop => drop())
  })

  it('releases a background retain when its connection is removed during a slot wait', async () => {
    const gates = holdDials()
    const polls = ['a', 'b', 'c', 'd'].map(profile => requestGatewayForAgent('a', profile, 'profiles.list'))
    await vi.advanceTimersByTimeAsync(0)
    const removed = retainGatewayForAgent('a', 'e')
    await vi.advanceTimersByTimeAsync(0)
    const entry = gatewayState().secondaries.get(registryBackendScopeKey('a', 'e'))!
    expect(entry.activeRequests).toBe(1)
    expect(gatewayMocks.connect).toHaveBeenCalledTimes(4)
    disposeSecondariesForConnection('a')
    gates.forEach(gate => gate.resolve())
    await Promise.all(polls)
    await expect(removed).rejects.toThrow(/parked/)
    expect(gatewayMocks.connect).toHaveBeenCalledTimes(4)
    expect(entry.activeRequests).toBe(0)
  })

  it('does not dial a request canceled as its slot wait completes', async () => {
    const gates = holdDials()
    const polls = ['a', 'b', 'c', 'd'].map(profile => requestGatewayForAgent('a', profile, 'profiles.list'))
    const controller = new AbortController()
    const canceled = requestGatewayForAgent('a', 'e', 'profiles.list', {}, undefined, controller.signal)
    await vi.advanceTimersByTimeAsync(0)
    expect(gatewayMocks.connect).toHaveBeenCalledTimes(4)
    const sibling = gatewayState().secondaries.get(registryBackendScopeKey('a', 'a'))!.connectPromise
    gates[0].resolve()
    await sibling
    // Exactly two ticks put the abort after the wait's listener detaches and before the waiter resumes.
    await Promise.resolve()
    await Promise.resolve()
    controller.abort()
    gates.forEach(gate => gate.resolve())
    const results = await Promise.allSettled([...polls, canceled])
    expect(gatewayMocks.connect).toHaveBeenCalledTimes(4)
    expect(results[4]).toMatchObject({ status: 'rejected', reason: controller.signal.reason })
  })

  it('opens one more profile per freed dial and serves the whole roster', async () => {
    const gates = holdDials()
    const requests = gates.map((_, i) => requestGatewayForAgent('a', `p${i}`, 'bot_relay.roster.sync'))
    await vi.advanceTimersByTimeAsync(0)
    expect(gatewayMocks.connect).toHaveBeenCalledTimes(4)

    gates[0].resolve()
    await vi.advanceTimersByTimeAsync(0)
    expect(gatewayMocks.connect).toHaveBeenCalledTimes(5)

    gates.forEach(gate => gate.resolve())
    await Promise.all(requests)
    expect(gatewayMocks.connect).toHaveBeenCalledTimes(6)
  })

  it('lets another connection and a foreground dial through, including a poll joining that dial', async () => {
    const gates = holdDials()
    const polls = ['a', 'b', 'c', 'd', 'waiting'].map(profile => requestGatewayForAgent('a', profile, 'profiles.list'))
    await vi.advanceTimersByTimeAsync(0)
    const other = requestGatewayForAgent('b', 'a', 'profiles.list')
    const open = requestGatewayForAgent('a', 'active', 'profiles.list', {}, undefined, undefined, {
      spawnPriority: 'foreground'
    })
    const join = requestGatewayForAgent('a', 'active', 'profiles.list')
    await vi.advanceTimersByTimeAsync(0)
    expect(gatewayMocks.connect).toHaveBeenCalledTimes(6)
    gates[4].resolve()
    gates[5].resolve()
    await Promise.all([other, open, join])
    gates.forEach(gate => gate.resolve())
    await Promise.all(polls)
  })

  it('rechecks cooldown after a sibling fails instead of dialing the waiting profile', async () => {
    const gates = holdDials()
    const results = Promise.allSettled(gates.map((_, i) => requestGatewayForAgent('a', `p${i}`, 'profiles.list')))
    await vi.advanceTimersByTimeAsync(0)
    gates[0].reject(new Error('offline'))
    gates.slice(1).forEach(gate => gate.resolve())
    for (const result of (await results).slice(4)) {
      expect(result).toMatchObject({ status: 'rejected', reason: { message: expect.stringMatching(/reconnecting/) } })
    }
    expect(gatewayMocks.connect).toHaveBeenCalledTimes(4)
  })

  it('does not dial queued requests after cancellation or connection removal', async () => {
    const gates = holdDials()
    const controller = new AbortController()
    const polls = ['a', 'b', 'c', 'd'].map(profile => requestGatewayForAgent('a', profile, 'profiles.list'))
    const canceled = requestGatewayForAgent('a', 'e', 'profiles.list', {}, undefined, controller.signal)
    const removed = requestGatewayForAgent('a', 'f', 'profiles.list')
    await vi.advanceTimersByTimeAsync(0)
    expect(gatewayMocks.connect).toHaveBeenCalledTimes(4)
    controller.abort()
    await expect(canceled).rejects.toBe(controller.signal.reason)
    disposeSecondariesForConnection('a')
    gates.forEach(gate => gate.resolve())
    await Promise.all(polls)
    await expect(removed).rejects.toThrow(/parked/)
    expect(gatewayMocks.connect).toHaveBeenCalledTimes(4)
  })

  function recoverRoster() {
    const gates = holdDials()
    const releases = gates.map((_, i) => retainGatewayForRelay('a', `p${i}`))
    reconnectSecondaryGateways()

    return { gates, releases }
  }

  it('starts the next recovery dial as soon as a slot frees without backing off', async () => {
    const { gates, releases } = recoverRoster()
    await vi.advanceTimersByTimeAsync(0)
    expect(gatewayMocks.connect).toHaveBeenCalledTimes(4)
    expect(gatewayState().secondaries.get('conn:a::p4')?.reconnectAttempt).toBe(0)
    gates[0].resolve()
    await vi.advanceTimersByTimeAsync(0)
    expect(gatewayMocks.connect).toHaveBeenCalledTimes(5)
    gates.forEach(gate => gate.resolve())
    await vi.advanceTimersByTimeAsync(0)
    expect(gatewayMocks.connect).toHaveBeenCalledTimes(6)
    releases.forEach(release => release())
  })

  it('lets the viewed scope reconnect or poll while four siblings are dialing', async () => {
    const { gates, releases } = recoverRoster()
    await vi.advanceTimersByTimeAsync(0)
    expect(gatewayMocks.connect).toHaveBeenCalledTimes(4)
    const g = gatewayState()
    g.activeKey = 'conn:a::p4'
    const open = ensureActiveGatewayOpen({ explicit: false })
    await vi.advanceTimersByTimeAsync(0)
    expect(gatewayMocks.connect).toHaveBeenCalledTimes(5)
    g.activeKey = 'conn:a::p5'
    const poll = requestGatewayForAgent('a', 'p5', 'profiles.list')
    await vi.advanceTimersByTimeAsync(0)
    expect(gatewayMocks.connect).toHaveBeenCalledTimes(6)
    gates.forEach(gate => gate.resolve())
    await Promise.all([open, poll])
    releases.forEach(release => release())
  })
})

describe('bot-relay gateway retention (#93594)', () => {
  it('a retained relay route holds ONE persistent socket across multiple drain ticks', async () => {
    const release = retainGatewayForRelay('homelab', 'research')

    for (let tick = 0; tick < 5; tick += 1) {
      await requestGatewayForAgent('homelab', 'research', 'bot_relay.outbox.drain', {})
    }

    expect(gatewayMocks.constructions).toBe(1)
    expect(gatewayMocks.connect).toHaveBeenCalledTimes(1)

    release()
  })

  it('release (stopBotRelay) drops retention: the socket is disposed and the next tick redials', async () => {
    const release = retainGatewayForRelay('homelab', 'research')

    await requestGatewayForAgent('homelab', 'research', 'bot_relay.outbox.drain', {})
    expect(gatewayMocks.constructions).toBe(1)

    release()

    // With retention gone (and no in-flight lease), the entry was disposed —
    // a later drain tick constructs a fresh gateway again.
    await requestGatewayForAgent('homelab', 'research', 'bot_relay.outbox.drain', {})
    expect(gatewayMocks.constructions).toBe(2)
  })

  it('release is once-only and counted: double-release cannot strip a second retainer', async () => {
    const first = retainGatewayForRelay('homelab', 'research')
    const second = retainGatewayForRelay('homelab', 'research')

    first()
    first() // once-only: must not decrement again

    await requestGatewayForAgent('homelab', 'research', 'bot_relay.outbox.drain', {})
    await requestGatewayForAgent('homelab', 'research', 'bot_relay.outbox.drain', {})
    expect(gatewayMocks.constructions).toBe(1)

    second()
  })

  it('the live-work pruner does not evict a relay-retained route between ticks', async () => {
    const release = retainGatewayForRelay('homelab', 'research')

    await requestGatewayForAgent('homelab', 'research', 'bot_relay.outbox.drain', {})

    // Empty keep-set: everything idle is evictable — except the relay pin.
    pruneSecondaryGateways(new Set())

    await requestGatewayForAgent('homelab', 'research', 'bot_relay.outbox.drain', {})
    expect(gatewayMocks.constructions).toBe(1)

    release()

    // After release the same prune reclaims it.
    pruneSecondaryGateways(new Set())
    await requestGatewayForAgent('homelab', 'research', 'bot_relay.outbox.drain', {})
    expect(gatewayMocks.constructions).toBe(2)
  })

  it('local routes are exempt: retention is a no-op so the idle reaper can reclaim spawned backends', () => {
    // Pinning a local route would keep the secondaries touch-loop pinging its
    // Electron-spawned backend forever, defeating the idle reaper
    // (gateway.ts local-backend lifecycle). Both the null/legacy and explicit
    // `local` source ids must decline the pin.
    const releaseNull = retainGatewayForRelay(null, 'research')
    const releaseLocal = retainGatewayForRelay('local', 'research')

    // No entry was created or pinned — nothing dials, nothing retains.
    expect(gatewayMocks.constructions).toBe(0)

    releaseNull()
    releaseLocal()
  })
})
