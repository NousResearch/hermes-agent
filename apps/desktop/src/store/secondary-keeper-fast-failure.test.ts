// @vitest-environment jsdom
/**
 * Secondary keeper fast-failure budget. Real renderer gateway store and real window keeper; only the
 * Electron bridge and the WebSocket class are simulated (src/test/secondary-keeper-world.ts).
 * Control safety, refusals, unstable sockets, nudges and the counting gates are in
 * secondary-keeper-control-safety.test.ts.
 *
 * Which resets are intended:
 *   - AUTOMATIC redials never refill the budget: not the keeper's, not a focus, visibility, online or
 *     power-resume nudge. Five fast failures park the scope; the keeper revives it slowly (60 s, then
 *     120 s, 240 s, capped at 300 s, one dial each). A socket that lived past the stable-open window
 *     makes the next outage a fresh five.
 *   - A PERSON's actions refill it on purpose: a user open (openGatewayForAgent foreground), Reconnect
 *     (explicit), switching to the scope, and any request made against the VIEWED secondary
 *     (ensureActiveGatewayOpen). That is the same rule the stall budget already has. A person's Stop or
 *     follow-up on a parked scope revives it for one dial only (see the control-safety tests).
 *   - Foreground calls reach only the scope that is being viewed. A background kept connection (the
 *     case of a non-primary login while another login is the active gateway) is never re-armed by them.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $fleetRoster } from '@/store/fleet-roster'
import {
  activeGatewayConnectionId,
  ensureActiveGatewayOpen,
  ensureGatewayForAgent,
  gatewayRouteState,
  openGatewayForAgent
} from '@/store/gateway'
import { keepRoute } from '@/store/gateway-kept-routes'
import { startPersistentGateways } from '@/store/gateway-persistence'
import { gatewayState } from '@/store/gateway-registry-state'
import { ACTIVE_GATEWAY_OPEN_WAIT_MS } from '@/store/gateway-socket-entry'
import { requestForSessionProfile } from '@/store/session-request-router'
import {
  dialsFor,
  gapsOf,
  JOHN,
  type KeeperWorld,
  NetworkSocket,
  OTHER,
  PRIMARY,
  registryOf,
  SESSION_ID,
  setupKeeperWorld,
  teardownKeeperWorld
} from '@/test/secondary-keeper-world'

let world: KeeperWorld
let stop: () => void = () => undefined

beforeEach(async () => {
  world = await setupKeeperWorld()
})

afterEach(() => {
  stop()
  stop = () => undefined
  teardownKeeperWorld(world)
})

const johnEntry = () => gatewayState().secondaries.get(gatewayRouteState(JOHN, 'default').key)

describe('secondary keeper: automatic fast failures', () => {
  it('1. are bounded: five dials, then the keeper parks the scope and retries it only slowly', async () => {
    stop = startPersistentGateways()
    await vi.advanceTimersByTimeAsync(120_000)
    const firstTwoMinutes = dialsFor(world, JOHN).length
    await vi.advanceTimersByTimeAsync(10 * 60_000)

    expect(world.dials.every(dial => dial.id === JOHN)).toBe(true)
    expect(firstTwoMinutes).toBeLessThanOrEqual(6)
    expect(world.dials.length).toBeLessThanOrEqual(12)
  })

  it('2. get a slow revive: one dial after the park delay, then a doubling wait, capped at five minutes', async () => {
    stop = startPersistentGateways()
    await vi.advanceTimersByTimeAsync(30 * 60_000)

    const wait = gapsOf(dialsFor(world, JOHN))
    expect(dialsFor(world, JOHN).length).toBeGreaterThanOrEqual(8)
    // The first four gaps are the ladder (15 s ceiling). Then the park waits 60 s, 120 s, 240 s, 300 s;
    // the keeper's 30 s tick can add up to 30 s to each.
    expect(wait.slice(0, 4).every(ms => ms <= 15_000)).toBe(true)
    expect(wait[4]).toBeGreaterThanOrEqual(60_000)
    expect(wait[4]).toBeLessThanOrEqual(90_000)
    expect(wait[5]).toBeGreaterThanOrEqual(120_000)
    expect(wait[5]).toBeLessThanOrEqual(150_000)
    expect(wait[6]).toBeGreaterThanOrEqual(240_000)
    expect(Math.max(...wait.slice(4))).toBeLessThanOrEqual(330_000)
  })

  it('3. restart their count after a success', async () => {
    let failures = 0
    world.answers[JOHN] = () => (failures++ < 4 ? 'fail' : 'ok')
    stop = startPersistentGateways()
    await vi.advanceTimersByTimeAsync(90_000)
    expect(dialsFor(world, JOHN).length).toBe(5)
    expect(world.sockets().some(socket => socket.readyState === NetworkSocket.OPEN)).toBe(true)

    // The socket lives, then drops; every later dial fails fast. The budget must be a fresh five.
    world.answers[JOHN] = () => 'fail'
    await vi.advanceTimersByTimeAsync(60_000)
    world.sockets().forEach(socket => socket.networkDrop())
    const before = dialsFor(world, JOHN).length
    // The redial after a drop imports the session store first; let that settle under fake timers.
    await vi.advanceTimersByTimeAsync(20_000)
    await vi.dynamicImportSettled()
    await vi.advanceTimersByTimeAsync(100_000)
    const afterDrop = dialsFor(world, JOHN).length - before
    expect(afterDrop).toBeGreaterThanOrEqual(5)
    expect(afterDrop).toBeLessThanOrEqual(6)
  })

  it('4. a manual open re-arms a parked scope with a full fresh budget', async () => {
    stop = startPersistentGateways()
    await vi.advanceTimersByTimeAsync(40_000)
    expect(dialsFor(world, JOHN).length).toBe(5)
    await vi.advanceTimersByTimeAsync(20_000)
    expect(dialsFor(world, JOHN).length).toBe(5) // parked: nothing automatic inside the park delay

    // User action: a foreground open dials at once, even though the keeper has parked it.
    await openGatewayForAgent(JOHN, 'default', { spawnPriority: 'foreground' }).catch(() => undefined)
    expect(dialsFor(world, JOHN).length).toBe(6)

    // The open re-armed the entry: the keeper's next tick restarts the ladder with five more dials,
    // then it parks again (a fresh budget, not the single dial a still-spent budget would allow).
    await vi.advanceTimersByTimeAsync(60_000)
    expect(dialsFor(world, JOHN).length).toBe(11)
  })

  it('5. roster updates neither dial a parked scope nor shorten its park', async () => {
    stop = startPersistentGateways()
    await vi.advanceTimersByTimeAsync(40_000)
    const parkedAt = Date.now()
    const atPark = dialsFor(world, JOHN).length

    for (let second = 0; second < 50; second += 5) {
      $fleetRoster.set({ at: second } as never)
      await vi.advanceTimersByTimeAsync(1_000)
    }

    expect(Date.now() - parkedAt).toBeLessThan(60_000)
    expect(dialsFor(world, JOHN).length).toBe(atPark)
  })

  it('6. leave the primary alone and keep other connections and profiles separate', async () => {
    $connectionsRegistry.set(registryOf([PRIMARY, JOHN, OTHER]))
    // OTHER fails four times (one short of the budget), then answers: it must never park.
    let otherFailures = 0
    world.answers[OTHER] = () => (otherFailures++ < 4 ? 'fail' : 'ok')
    // A second kept profile scope on JOHN, driven the way the keeper drives the home route.
    const releaseWork = keepRoute(JOHN, 'work')

    const workTimer = setInterval(
      () => void openGatewayForAgent(JOHN, 'work', { automaticReconnect: true }).catch(() => undefined),
      30_000
    )

    void openGatewayForAgent(JOHN, 'work', { automaticReconnect: true }).catch(() => undefined)
    stop = startPersistentGateways()
    await vi.advanceTimersByTimeAsync(5 * 60_000)

    expect(world.dials.some(dial => dial.id === PRIMARY)).toBe(false)
    // The primary's own socket was never touched by the secondary budget.
    expect(world.primary.connectionState).toBe('open')
    // OTHER reached its fifth dial and was answered: its failures were not summed with JOHN's.
    expect(dialsFor(world, OTHER).length).toBe(5)
    expect(world.sockets().length).toBeGreaterThan(0)
    // Each JOHN profile scope parked on its OWN fifth failure (a shared counter would park at the sum).
    expect(dialsFor(world, JOHN, 'default').length).toBeGreaterThanOrEqual(5)
    expect(dialsFor(world, JOHN, 'work').length).toBeGreaterThanOrEqual(5)
    expect(dialsFor(world, JOHN, 'default').length).toBeLessThanOrEqual(7)
    expect(dialsFor(world, JOHN, 'work').length).toBeLessThanOrEqual(7)
    clearInterval(workTimer)
    releaseWork()
  })

  it('7. no revive once the keeper has released the route (the connection left the registry)', async () => {
    stop = startPersistentGateways()
    await vi.advanceTimersByTimeAsync(40_000)
    const atPark = dialsFor(world, JOHN).length
    $connectionsRegistry.set(registryOf([PRIMARY]))
    await vi.advanceTimersByTimeAsync(20 * 60_000)
    expect(dialsFor(world, JOHN).length).toBe(atPark)
  })

  it('8. a timeout (stalled dial) keeps its own, unchanged budget of three', async () => {
    const { TimeoutError } = await import('@/lib/with-timeout')

    ;(window as unknown as { hermesDesktop: { getConnectionFor: unknown } }).hermesDesktop.getConnectionFor = vi.fn(
      async ({ connectionId, profile }: { connectionId: string; profile: string }) => {
        world.dials.push({ at: Date.now(), id: connectionId, profile })
        throw new TimeoutError('Timed out connecting to profile "default"')
      }
    )
    stop = startPersistentGateways()
    await vi.advanceTimersByTimeAsync(5 * 60_000)
    expect(dialsFor(world, JOHN).length).toBe(5)
  })
})

describe('secondary keeper: a running background turn', () => {
  it('9. survives five fast failures: the scope stays registered, the keeper stays quiet while parked, and the outage is replayed after the revive', async () => {
    world.answers[JOHN] = () => 'ok'
    stop = startPersistentGateways()
    await vi.advanceTimersByTimeAsync(10)
    expect(world.sockets().length).toBe(1)

    // A whole-turn lease on JOHN's route: the background turn the window is not looking at.
    const owner = { connectionId: JOHN, mode: 'remote' as const, profile: 'default' }
    const ambient = vi.fn(async () => Promise.reject(new Error('ambient route must not be used')))

    const submitted = requestForSessionProfile(owner, ambient, 'prompt.submit', {
      session_id: SESSION_ID,
      text: 'Continue the already-bound background session'
    })

    await vi.advanceTimersByTimeAsync(10)
    await expect(submitted).resolves.toEqual({ status: 'streaming' })
    world.publish('message.start')
    // The turn runs on a socket that lives past the stable-open window before the network drops it.
    await vi.advanceTimersByTimeAsync(6_000)

    // The socket drops and every redial fails fast, five times.
    world.answers[JOHN] = () => 'fail'
    const droppedAt = Date.now()
    const dialsBefore = dialsFor(world, JOHN).length
    world.sockets().forEach(socket => socket.networkDrop())
    await vi.advanceTimersByTimeAsync(20_000)
    await vi.dynamicImportSettled()
    await vi.advanceTimersByTimeAsync(20_000)

    expect(dialsFor(world, JOHN).length - dialsBefore).toBe(5)
    // Parked, not disposed: the entry (and so the turn's lease target) is still registered.
    expect(johnEntry()).toBeDefined()
    expect(johnEntry()?.wantOpen).toBe(false)

    // Events that happen during the outage are only recoverable by session.events.since after the revive.
    world.publish('message.delta', { text: 'during outage' })
    const quietUntil = droppedAt + 55_000
    await vi.advanceTimersByTimeAsync(Math.max(0, quietUntil - Date.now()))
    expect(dialsFor(world, JOHN).length - dialsBefore).toBe(5)

    // The host answers again before the first revive.
    world.answers[JOHN] = () => 'ok'
    world.onEvent.mockClear()
    await vi.advanceTimersByTimeAsync(40_000)
    await vi.dynamicImportSettled()
    await vi.advanceTimersByTimeAsync(10_000)

    const recoveredAfterMs = Date.now() - droppedAt
    expect(recoveredAfterMs).toBeLessThanOrEqual(150_000)
    expect(world.sockets().some(socket => socket.readyState === NetworkSocket.OPEN)).toBe(true)
    expect(world.onEvent).toHaveBeenCalledWith(
      expect.objectContaining({ type: 'message.delta', session_id: SESSION_ID, connectionId: JOHN })
    )

    // The turn then finishes normally on the recovered socket.
    world.publish('message.complete', { text: 'finished' })
    expect(world.onEvent).toHaveBeenCalledWith(
      expect.objectContaining({ type: 'message.complete', session_id: SESSION_ID, connectionId: JOHN })
    )
    expect(ambient).not.toHaveBeenCalled()
    // And a revived, answered scope is fully healthy: its budget is fresh again.
    expect(johnEntry()?.wantOpen).toBe(true)
  })

  it('9b. the worst case is slower, not lost: a host that answers just after a failed revive is redialled at the next, doubled park delay', async () => {
    world.answers[JOHN] = () => 'ok'
    stop = startPersistentGateways()
    await vi.advanceTimersByTimeAsync(10)

    const submitted = requestForSessionProfile(
      { connectionId: JOHN, mode: 'remote' as const, profile: 'default' },
      vi.fn(async () => Promise.reject(new Error('ambient route must not be used'))),
      'prompt.submit',
      { session_id: SESSION_ID, text: 'Continue the already-bound background session' }
    )

    await vi.advanceTimersByTimeAsync(10)
    await submitted
    world.publish('message.start')
    // The turn runs on a socket that lives past the stable-open window before the network drops it.
    await vi.advanceTimersByTimeAsync(6_000)
    world.answers[JOHN] = () => 'fail'
    const droppedAt = Date.now()
    world.sockets().forEach(socket => socket.networkDrop())
    await vi.advanceTimersByTimeAsync(20_000)
    await vi.dynamicImportSettled()
    // The first revive fails too (host still down); the park delay doubles.
    await vi.advanceTimersByTimeAsync(80_000)
    world.publish('message.delta', { text: 'during outage' })
    world.answers[JOHN] = () => 'ok'
    world.onEvent.mockClear()
    // Documented consequence of the default: the host is back at 100 s, but the next dial is the 120 s park delay.
    let openedAfterMs = -1

    for (let second = 0; second < 300 && openedAfterMs < 0; second++) {
      await vi.advanceTimersByTimeAsync(1_000)
      await vi.dynamicImportSettled()

      if (world.sockets().some(socket => socket.readyState === NetworkSocket.OPEN)) {
        openedAfterMs = Date.now() - droppedAt
      }
    }

    expect(openedAfterMs).toBeGreaterThan(150_000)
    expect(openedAfterMs).toBeLessThanOrEqual(240_000)
    expect(world.onEvent).toHaveBeenCalledWith(
      expect.objectContaining({ type: 'message.delta', session_id: SESSION_ID, connectionId: JOHN })
    )
    world.publish('message.complete', { text: 'finished' })
    expect(world.onEvent).toHaveBeenCalledWith(
      expect.objectContaining({ type: 'message.complete', session_id: SESSION_ID, connectionId: JOHN })
    )
  })
})

describe('secondary keeper: foreground resets are intended, automatic ones are not', () => {
  /** JOHN is open and shown in the window (the viewed secondary); then it drops and fails fast. */
  async function viewJohnThenDropIt() {
    world.answers[JOHN] = () => 'ok'
    stop = startPersistentGateways()
    await vi.advanceTimersByTimeAsync(10)
    await expect(ensureGatewayForAgent(JOHN, 'default')).resolves.toBe(true)
    expect(activeGatewayConnectionId()).toBe(JOHN)
    world.answers[JOHN] = () => 'fail'
    world.sockets().forEach(socket => socket.networkDrop())
    await vi.advanceTimersByTimeAsync(20_000)
    await vi.dynamicImportSettled()
    await vi.advanceTimersByTimeAsync(20_000)
  }

  /**
   * One request made against the viewed scope. ensureActiveGatewayOpen waits out an in-flight
   * activation (ACTIVE_GATEWAY_OPEN_WAIT_MS) on timers, so the clock is advanced past it.
   * Returns how many dials the call itself made before it began to wait.
   */
  async function foregroundRequest() {
    const before = dialsFor(world, JOHN).length
    const settled = ensureActiveGatewayOpen()
    await vi.advanceTimersByTimeAsync(0)
    const atOnce = dialsFor(world, JOHN).length - before
    await vi.advanceTimersByTimeAsync(ACTIVE_GATEWAY_OPEN_WAIT_MS + 500)
    await expect(settled).resolves.toBeNull()

    return atOnce
  }

  it('10. a request against the viewed secondary re-arms it on purpose (a foreground reset), and the keeper alone does not', async () => {
    await viewJohnThenDropIt()
    const atPark = dialsFor(world, JOHN).length
    expect(johnEntry()?.wantOpen).toBe(false)

    // Automatic only: nothing dials while parked.
    await vi.advanceTimersByTimeAsync(10_000)
    expect(dialsFor(world, JOHN).length).toBe(atPark)

    // A foreground request (a user action on the viewed scope) dials at once and refills the budget:
    // it is the first dial of a fresh five; the keeper's ladder adds four, then parks again.
    expect(await foregroundRequest()).toBe(1)
    await vi.advanceTimersByTimeAsync(40_000)
    expect(dialsFor(world, JOHN).length).toBe(atPark + 5)
    expect(johnEntry()?.wantOpen).toBe(false)
    await vi.advanceTimersByTimeAsync(40_000)
    expect(dialsFor(world, JOHN).length).toBe(atPark + 5)
  })

  it('11. repeated foreground calls on the viewed secondary each dial and each refill the budget (documented limit: the cap holds against the keeper, not against foreground callers)', async () => {
    await viewJohnThenDropIt()
    const atPark = dialsFor(world, JOHN).length

    // Six requests, ten seconds apart, as a busy view might make while the host is down.
    const perCall: number[] = []

    for (let call = 0; call < 6; call++) {
      const before = dialsFor(world, JOHN).length
      expect(await foregroundRequest()).toBe(1)
      await vi.advanceTimersByTimeAsync(10_000)
      perCall.push(dialsFor(world, JOHN).length - before)
    }

    // Pinned, not loose: each request is its own dial plus the ladder up to the next park (three or four
    // more), never more than the budget of five, so six requests cost 21 dials in all. The cap holds
    // against the keeper, not against a caller that keeps asking for the viewed scope.
    expect(perCall).toEqual([4, 3, 4, 3, 4, 3])
    expect(dialsFor(world, JOHN).length - atPark).toBe(21)

    // Once the calls stop, the keeper's budget applies again and the scope parks and stays parked.
    await vi.advanceTimersByTimeAsync(60_000)
    const settled = dialsFor(world, JOHN).length
    await vi.advanceTimersByTimeAsync(40_000)
    expect(dialsFor(world, JOHN).length).toBe(settled)
    expect(johnEntry()?.wantOpen).toBe(false)
  })

  it('12. foreground calls on another, viewed scope never re-arm a background kept secondary', async () => {
    // JOHN is the kept background connection; the primary (root) is the viewed gateway.
    stop = startPersistentGateways()
    await vi.advanceTimersByTimeAsync(40_000)
    const atPark = dialsFor(world, JOHN).length
    expect(atPark).toBe(5)

    // ensureActiveGatewayOpen answers for the primary and touches no secondary.
    for (let call = 0; call < 10; call++) {
      await ensureActiveGatewayOpen()
      await vi.advanceTimersByTimeAsync(2_000)
    }

    expect(dialsFor(world, JOHN).length).toBe(atPark)
    expect(johnEntry()?.wantOpen).toBe(false)
    expect(world.sockets().length).toBe(0)
  })
})
