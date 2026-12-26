// @vitest-environment jsdom
/**
 * Secondary keeper fast-failure budget: control safety, refusals, unstable sockets, nudges, gates.
 * Same world as secondary-keeper-fast-failure.test.ts: real renderer gateway store and keeper; only the
 * Electron bridge and the WebSocket class are simulated. Failures are instant and the clock is fake, so
 * counts are shapes, not production timings.
 *
 * Rules these tests pin:
 *   - A person's CLICKED Stop (session.interrupt carrying the app's own USER_STOP marker) on a budget-parked
 *     scope revives it for ONE dial, at most once per PERSON_REVIVE_MIN_INTERVAL_MS, and the revived dial
 *     is counted so a failing one parks the scope again. A prompt revives it the same way through its own
 *     lease retain (retainGatewayForAgent with userTurn). The method name alone never does: an interrupt
 *     without the marker (a bot round, a session removal, /stop), a steer, a redirect and every poll meet
 *     the park. Steer and redirect carry no person marker in this build, so they stay refused (pinned).
 *   - A refusal that waits for the user (unserved profile, Cloud sign-in, reauth) is respected: it
 *     is never turned into a timed retry.
 *   - A socket that opens and dies within the stable-open window is a failed attempt, not a success.
 *   - Automatic nudges (focus, visibility, online, power resume) never refill the budget or redial a
 *     parked scope; the user's own Reconnect or Retry does.
 *   - A running turn's lease on a parked scope (a fast-failure park or a stall park) is revived by its own
 *     timer after the keeper let go; a disposed scope or a released lease is never revived.
 */
import { GatewayReauthRequiredError } from '@hermes/shared'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { USER_STOP } from '@/api/pending-stops'
import { UnservedProfileError } from '@/lib/browser-served-profiles'
import { CloudSignInRequiredError } from '@/lib/browser-transport'
import { TimeoutError } from '@/lib/with-timeout'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import {
  disposeSecondariesForConnection,
  ensureActiveGatewayOpen,
  ensureGatewayForAgent,
  gatewayRouteState,
  reconnectSecondaryGateways,
  retainGatewayForAgent
} from '@/store/gateway'
import { PERSON_REVIVE_MIN_INTERVAL_MS } from '@/store/gateway-dial-failures'
import { startPersistentGateways } from '@/store/gateway-persistence'
import { gatewayState } from '@/store/gateway-registry-state'
import { ACTIVE_GATEWAY_OPEN_WAIT_MS } from '@/store/gateway-socket-entry'
import { releaseTurnLeasesForScope } from '@/store/gateway-turn-leases'
import { requestForSessionProfile } from '@/store/session-request-router'
import {
  dialsFor,
  fastFailure,
  JOHN,
  type KeeperWorld,
  NetworkSocket,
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

const OWNER = { connectionId: JOHN, mode: 'remote' as const, profile: 'default' }
const ambient = vi.fn(async () => Promise.reject(new Error('ambient route must not be used')))
const johnEntry = () => gatewayState().secondaries.get(gatewayRouteState(JOHN, 'default').key)
const isOpenNow = () => world.sockets().some(socket => socket.readyState === NetworkSocket.OPEN)

type Fields = {
  fastDials?: number
  fastParked?: boolean
  personReviveAt?: null | number
  revivedFromPark?: boolean
  stallRetryAt: null | number
  wantOpen: boolean
}
const fields = () => johnEntry() as unknown as Fields

/** Advance the fake clock and let the session-store dynamic import a redial awaits settle. */
async function advance(ms: number): Promise<void> {
  await vi.advanceTimersByTimeAsync(ms)
  await vi.dynamicImportSettled()
}

/** Settle one request made through the session router and report how it ended. */
async function settleRequest(promise: Promise<unknown>): Promise<{ error?: string; ok: boolean }> {
  const outcome: { error?: string; ok: boolean; settled: boolean } = { ok: false, settled: false }

  void promise.then(
    () => Object.assign(outcome, { ok: true, settled: true }),
    (error: Error) => Object.assign(outcome, { error: error.message, settled: true })
  )
  await advance(100)

  return outcome.settled ? { error: outcome.error, ok: outcome.ok } : { error: 'still pending', ok: false }
}

/** A running background turn on JOHN, then a drop and five fast failures. Returns the drop time. */
async function runningTurnThenOutage(): Promise<number> {
  world.answers[JOHN] = () => 'ok'
  stop = startPersistentGateways()
  await vi.advanceTimersByTimeAsync(10)
  const submitted = requestForSessionProfile(OWNER, ambient, 'prompt.submit', { session_id: SESSION_ID, text: 'go' })
  await vi.advanceTimersByTimeAsync(10)
  await submitted
  world.publish('message.start')
  // The turn runs on a socket that lives past the stable-open window before the network drops it.
  await advance(6_000)
  world.answers[JOHN] = () => 'fail'
  const droppedAt = Date.now()
  world.sockets().forEach(socket => socket.networkDrop())
  await advance(20_000)
  await advance(20_000)

  return droppedAt
}

const STOP = { session_id: SESSION_ID, [USER_STOP]: true }

/** Fast failure on every dial, or a timeout on every dial, or the world's own answer. */
type DialMode = 'timeout' | 'world'

/** Replace the main-process dial with one that can answer with a timeout; record every dial. */
function dialMode(initial: DialMode): { set: (mode: DialMode) => void } {
  const desktop = (window as unknown as { hermesDesktop: { getConnectionFor: (args: never) => Promise<unknown> } })
    .hermesDesktop

  const original = desktop.getConnectionFor
  let mode = initial

  desktop.getConnectionFor = vi.fn(async (args: { connectionId: string; profile: string }) => {
    if (mode === 'timeout') {
      world.dials.push({ at: Date.now(), id: args.connectionId, profile: args.profile })

      throw new TimeoutError('Timed out connecting to profile "default"')
    }

    return original(args as never)
  })

  return { set: next => (mode = next) }
}

/** A running background turn, then a drop and three TIMEOUT dials: the scope is stall-parked. */
async function runningTurnThenStallOutage(): Promise<{ droppedAt: number; set: (mode: DialMode) => void }> {
  world.answers[JOHN] = () => 'ok'
  stop = startPersistentGateways()
  await vi.advanceTimersByTimeAsync(10)
  const submitted = requestForSessionProfile(OWNER, ambient, 'prompt.submit', { session_id: SESSION_ID, text: 'go' })
  await vi.advanceTimersByTimeAsync(10)
  await submitted
  world.publish('message.start')
  await advance(6_000)
  const dials = dialMode('timeout')
  const droppedAt = Date.now()
  world.sockets().forEach(socket => socket.networkDrop())
  await advance(60_000)

  return { droppedAt, set: dials.set }
}

describe('R1: a person keeps control of a running turn while its scope is parked', () => {
  it('a clicked Stop (USER_STOP) is accepted at once when the host is back, for one dial', async () => {
    await runningTurnThenOutage()
    expect(fields().wantOpen).toBe(false)
    world.answers[JOHN] = () => 'ok'
    const dialsBefore = dialsFor(world, JOHN).length

    const stopResult = await settleRequest(requestForSessionProfile(OWNER, ambient, 'session.interrupt', STOP))

    expect(stopResult).toEqual({ error: undefined, ok: true })
    expect(dialsFor(world, JOHN).length - dialsBefore).toBe(1)
    expect(isOpenNow()).toBe(true)
  })

  it('an interrupt WITHOUT the marker (bot round, session removal, /stop) meets the park', async () => {
    await runningTurnThenOutage()
    world.answers[JOHN] = () => 'ok'
    const dialsBefore = dialsFor(world, JOHN).length

    const result = await settleRequest(
      requestForSessionProfile(OWNER, ambient, 'session.interrupt', { session_id: SESSION_ID })
    )

    expect(result.ok).toBe(false)
    expect(result.error).toContain('is parked')
    expect(dialsFor(world, JOHN).length).toBe(dialsBefore)
  })

  for (const method of ['session.steer', 'session.redirect', 'prompt.submit', 'session.control.read'] as const) {
    it(`${method} through the plain request path meets the park (the name alone revives nothing)`, async () => {
      await runningTurnThenOutage()
      world.answers[JOHN] = () => 'ok'
      const dialsBefore = dialsFor(world, JOHN).length

      // A held lease (the running turn's) means no lease retain is made for a prompt, so only the name
      // could have revived it. Steer and redirect carry no person marker in this build: refused, pinned.
      const result = await settleRequest(
        requestForSessionProfile(OWNER, ambient, method, { session_id: SESSION_ID, text: 'x' })
      )

      expect(result.ok).toBe(false)
      expect(result.error).toContain('is parked')
      expect(dialsFor(world, JOHN).length).toBe(dialsBefore)
    })
  }

  it('a real user submit (staging retain with userTurn, then prompt.submit) is accepted', async () => {
    await runningTurnThenOutage()
    world.answers[JOHN] = () => 'ok'

    // submit.ts retains the owner's socket for staging before prompt.submit takes its turn lease.
    const retained = retainGatewayForAgent(JOHN, 'default', { userTurn: true })
    await advance(100)
    const release = await retained
    const result = await settleRequest(
      requestForSessionProfile(OWNER, ambient, 'prompt.submit', { session_id: SESSION_ID, text: 'follow up' })
    )

    release()
    expect(result.ok).toBe(true)
    expect(isOpenNow()).toBe(true)
  })

  it('a first prompt on another session (a new lease retain) is accepted too', async () => {
    await runningTurnThenOutage()
    world.answers[JOHN] = () => 'ok'

    const result = await settleRequest(
      requestForSessionProfile(OWNER, ambient, 'prompt.submit', { session_id: 'second-session', text: 'new' })
    )

    expect(result.ok).toBe(true)
    expect(isOpenNow()).toBe(true)
  })

  it('a poll still meets the park: refused every time, no dial', async () => {
    await runningTurnThenOutage()
    world.answers[JOHN] = () => 'ok'
    const dialsBefore = dialsFor(world, JOHN).length

    for (let poll = 0; poll < 20; poll++) {
      const result = await settleRequest(
        requestForSessionProfile(OWNER, ambient, 'session.control.read', { session_id: SESSION_ID })
      )
      expect(result.ok).toBe(false)
      expect(result.error).toContain('is parked')
      await advance(1_000)
    }

    expect(dialsFor(world, JOHN).length).toBe(dialsBefore)
    expect(fields().wantOpen).toBe(false)
  })

  it('a second Stop inside the person-revival interval is refused, the next one after it is accepted', async () => {
    await runningTurnThenOutage()
    const dialsBefore = dialsFor(world, JOHN).length

    const first = await settleRequest(requestForSessionProfile(OWNER, ambient, 'session.interrupt', STOP))
    expect(first.ok).toBe(false) // the host is still down: the revived dial failed and was counted
    expect(fields().wantOpen).toBe(false)
    const afterFirst = dialsFor(world, JOHN).length
    expect(afterFirst - dialsBefore).toBe(1)

    world.answers[JOHN] = () => 'ok'
    await advance(PERSON_REVIVE_MIN_INTERVAL_MS / 2)
    const second = await settleRequest(requestForSessionProfile(OWNER, ambient, 'session.interrupt', STOP))
    expect(second.ok).toBe(false)
    expect(second.error).toContain('is parked')
    expect(dialsFor(world, JOHN).length).toBe(afterFirst)

    await advance(PERSON_REVIVE_MIN_INTERVAL_MS / 2 + 1_000)
    const third = await settleRequest(requestForSessionProfile(OWNER, ambient, 'session.interrupt', STOP))
    expect(third.ok).toBe(true)
  })

  /** One request every 3 s for 10 minutes against a host that stays down; returns the dials after the park. */
  async function requestLoop(send: () => Promise<unknown>): Promise<number> {
    await runningTurnThenOutage()
    const atPark = dialsFor(world, JOHN).length

    for (let request = 0; request < 200; request++) {
      void send().catch(() => undefined)
      await advance(3_000)
    }

    return dialsFor(world, JOHN).length - atPark
  }

  it('a loop of clicked Stops against a dead host costs about one dial per interval (RED: 67 in rev3)', async () => {
    const dials = await requestLoop(() => requestForSessionProfile(OWNER, ambient, 'session.interrupt', STOP))

    // 600 s / 30 s = 20 revivals (measured: 20 dials; rev3 measured 67). The keeper's own slow revives
    // fall inside the same dials because a person's revival also restarts the park.
    expect(dials).toBeLessThanOrEqual(22)
    expect(fields().wantOpen).toBe(false)
  })

  it('a loop of failing prompts against a dead host costs about one dial per interval (RED: 220 in rev3)', async () => {
    const dials = await requestLoop(() =>
      requestForSessionProfile(OWNER, ambient, 'prompt.submit', { session_id: 'looping-session', text: 'again' })
    )

    // Measured: 20 dials; rev3 measured 220.
    expect(dials).toBeLessThanOrEqual(22)
    expect(fields().wantOpen).toBe(false)
  })

  it("a loop of unmarked interrupts, steers and polls costs only the keeper's own slow retries", async () => {
    let turn = 0

    const dials = await requestLoop(() => {
      turn += 1

      return requestForSessionProfile(
        OWNER,
        ambient,
        ['session.interrupt', 'session.steer', 'session.redirect', 'session.info'][turn % 4]!,
        { session_id: SESSION_ID, text: 'x' }
      )
    })

    // Measured: 3 dials (the keeper alone); rev3 measured about the same for polls and 67 for interrupts.
    expect(dials).toBeLessThanOrEqual(4)
  })

  it('a clicked Stop on a STALL-parked scope is accepted at once when the host is back', async () => {
    const { set } = await runningTurnThenStallOutage()
    expect(fields().wantOpen).toBe(false)
    world.answers[JOHN] = () => 'ok'
    set('world')

    const result = await settleRequest(requestForSessionProfile(OWNER, ambient, 'session.interrupt', STOP))

    expect(result.ok).toBe(true)
    expect(isOpenNow()).toBe(true)
  })

  it('a loop of clicked Stops against a stalling host is bounded too (the stall budget counts the revived dial)', async () => {
    await runningTurnThenStallOutage()
    const atPark = dialsFor(world, JOHN).length

    for (let request = 0; request < 200; request++) {
      void requestForSessionProfile(OWNER, ambient, 'session.interrupt', STOP).catch(() => undefined)
      await advance(3_000)
    }

    expect(dialsFor(world, JOHN).length - atPark).toBeLessThanOrEqual(22) // measured: 20
  })
})

describe('R2: a leased running turn is revived by its own timer after the keeper lets go', () => {
  it('reopens the socket and replays the outage events', async () => {
    const droppedAt = await runningTurnThenOutage()
    expect(fields().wantOpen).toBe(false)
    // The keeper stops keeping the route (the primary now serves it, or it left the registry).
    $connectionsRegistry.set(registryOf([PRIMARY]))
    world.answers[JOHN] = () => 'ok'
    world.publish('message.delta', { text: 'during outage' })
    world.onEvent.mockClear()
    let openedAfterMs = -1

    for (let second = 0; second < 600 && openedAfterMs < 0; second++) {
      await advance(1_000)

      if (isOpenNow()) {
        openedAfterMs = Date.now() - droppedAt
      }
    }

    expect(openedAfterMs).toBeGreaterThan(0)
    expect(openedAfterMs).toBeLessThanOrEqual(150_000)
    expect(world.onEvent).toHaveBeenCalledWith(
      expect.objectContaining({ type: 'message.delta', session_id: SESSION_ID, connectionId: JOHN })
    )
    world.publish('message.complete', { text: 'finished' })
    expect(world.onEvent).toHaveBeenCalledWith(
      expect.objectContaining({ type: 'message.complete', connectionId: JOHN })
    )
  })

  it('a STALL park (three timeouts) is revived by the lease timer too, after the keeper let go', async () => {
    const { droppedAt, set } = await runningTurnThenStallOutage()
    expect(fields().wantOpen).toBe(false)
    expect(fields().fastParked).toBe(false) // a stall park, not a fast-failure park
    expect(fields().stallRetryAt).not.toBeNull()
    $connectionsRegistry.set(registryOf([PRIMARY]))
    world.answers[JOHN] = () => 'ok'
    set('world')
    let openedAfterMs = -1

    for (let second = 0; second < 600 && openedAfterMs < 0; second++) {
      await advance(1_000)

      if (isOpenNow()) {
        openedAfterMs = Date.now() - droppedAt
      }
    }

    expect(openedAfterMs).toBeGreaterThan(0)
    expect(openedAfterMs).toBeLessThanOrEqual(200_000)
  })

  it('a stall-parked scope with no turn lease stays quiet once the keeper let go', async () => {
    const { set } = await runningTurnThenStallOutage()
    releaseTurnLeasesForScope(gatewayRouteState(JOHN, 'default').key)
    $connectionsRegistry.set(registryOf([PRIMARY]))
    const atPark = dialsFor(world, JOHN).length
    world.answers[JOHN] = () => 'ok'
    set('world')
    await advance(20 * 60_000)

    expect(dialsFor(world, JOHN).length).toBe(atPark)
    expect(isOpenNow()).toBe(false)
  })

  it('a lease released before the timer falls due: no dial, and nothing re-arms it', async () => {
    await runningTurnThenOutage()
    $connectionsRegistry.set(registryOf([PRIMARY]))
    await advance(10_000)
    releaseTurnLeasesForScope(gatewayRouteState(JOHN, 'default').key)
    const atRelease = dialsFor(world, JOHN).length
    world.answers[JOHN] = () => 'ok'
    await advance(20 * 60_000)

    expect(dialsFor(world, JOHN).length).toBe(atRelease)
    expect(fields().wantOpen).toBe(false)
    expect(isOpenNow()).toBe(false)
  })

  it('a connection disposed while parked and leased: the entry is gone and nothing ever dials again', async () => {
    await runningTurnThenOutage()
    $connectionsRegistry.set(registryOf([PRIMARY]))
    await advance(10_000)
    const timersBefore = vi.getTimerCount()
    disposeSecondariesForConnection(JOHN)
    const atDispose = dialsFor(world, JOHN).length
    world.answers[JOHN] = () => 'ok'

    expect(johnEntry()).toBeUndefined()
    expect(vi.getTimerCount()).toBeLessThan(timersBefore) // the entry's revive timer was cleared
    await advance(20 * 60_000)

    expect(dialsFor(world, JOHN).length).toBe(atDispose)
    expect(isOpenNow()).toBe(false)
  })

  it('a late close event on a parked entry that was already disposed arms no timer and dials nothing', async () => {
    await runningTurnThenOutage()
    $connectionsRegistry.set(registryOf([PRIMARY]))
    await advance(10_000)
    const entry = johnEntry() as unknown as { gateway: { setState: (state: string) => void } }
    disposeSecondariesForConnection(JOHN)
    expect(johnEntry()).toBeUndefined()
    const timersAfterDispose = vi.getTimerCount()
    const atDispose = dialsFor(world, JOHN).length
    world.answers[JOHN] = () => 'ok'

    // A parked entry keeps its listener after disposal (disposeSecondary returns early when wantOpen is false).
    entry.gateway.setState('connecting')
    entry.gateway.setState('closed')

    expect(vi.getTimerCount()).toBe(timersAfterDispose)
    await advance(20 * 60_000)
    expect(dialsFor(world, JOHN).length).toBe(atDispose)
    expect(johnEntry()).toBeUndefined()
  })

  it('does not revive a parked scope that no turn holds once the keeper let go', async () => {
    stop = startPersistentGateways()
    await advance(40_000)
    const atPark = dialsFor(world, JOHN).length
    $connectionsRegistry.set(registryOf([PRIMARY]))
    world.answers[JOHN] = () => 'ok'
    await advance(20 * 60_000)

    expect(dialsFor(world, JOHN).length).toBe(atPark)
    expect(isOpenNow()).toBe(false)
  })
})

describe('R3: a refusal that waits for the user is never turned into a timed retry', () => {
  const refusals: [string, () => Error][] = [
    ['unserved profile', () => new UnservedProfileError('default')],
    ['Cloud sign-in required', () => new CloudSignInRequiredError(JOHN, 'portal_signin_required')],
    ['gateway sign-in again', () => new GatewayReauthRequiredError('Sign in again')]
  ]

  for (const [label, refusal] of refusals) {
    it(`${label} on the fifth failure: stays parked, no revive, no further dial`, async () => {
      let calls = 0

      ;(window as unknown as { hermesDesktop: { getConnectionFor: unknown } }).hermesDesktop.getConnectionFor = vi.fn(
        async ({ connectionId, profile }: { connectionId: string; profile: string }) => {
          world.dials.push({ at: Date.now(), id: connectionId, profile })
          calls += 1

          throw calls <= 4 ? fastFailure() : refusal()
        }
      )
      stop = startPersistentGateways()
      await advance(60_000)
      expect(dialsFor(world, JOHN).length).toBe(5)
      await advance(20 * 60_000)

      expect(dialsFor(world, JOHN).length).toBe(5)
      expect(fields().wantOpen).toBe(false)
      expect(fields().stallRetryAt).toBeNull()
      expect(fields().fastParked).toBe(false)
    })
  }
})

describe("R3b: a person's Stop does not lift a refusal park", () => {
  it('stays refused, no dial, no timed retry', async () => {
    let calls = 0

    ;(window as unknown as { hermesDesktop: { getConnectionFor: unknown } }).hermesDesktop.getConnectionFor = vi.fn(
      async ({ connectionId, profile }: { connectionId: string; profile: string }) => {
        world.dials.push({ at: Date.now(), id: connectionId, profile })
        calls += 1

        throw calls <= 4 ? fastFailure() : new UnservedProfileError('default')
      }
    )
    stop = startPersistentGateways()
    await advance(60_000)
    const atPark = dialsFor(world, JOHN).length

    const result = await settleRequest(requestForSessionProfile(OWNER, ambient, 'session.interrupt', STOP))

    expect(result.ok).toBe(false)
    expect(result.error).toContain('is parked')
    expect(dialsFor(world, JOHN).length).toBe(atPark)
    expect(fields().stallRetryAt).toBeNull()
  })
})

describe('R4: a socket that opens and dies at once is a failed attempt, not a success', () => {
  /** Every open socket is dropped `lifeMs` after it opens; runs for `totalMs`. */
  async function acceptThenClose(lifeMs: number, totalMs: number): Promise<void> {
    const openedAt = new Map<NetworkSocket, number>()

    for (let elapsed = 0; elapsed < totalMs; elapsed += 1_000) {
      await advance(1_000)

      for (const socket of world.sockets().filter(candidate => candidate.readyState === NetworkSocket.OPEN)) {
        const since = openedAt.get(socket) ?? Date.now()
        openedAt.set(socket, since)

        if (Date.now() - since >= lifeMs) {
          socket.networkDrop()
        }
      }
    }
  }

  it('parks after five and then retries only slowly (a reset at open would never get here)', async () => {
    world.answers[JOHN] = () => 'ok'
    stop = startPersistentGateways()
    await acceptThenClose(1_000, 12 * 60_000)

    // Installed behaviour on this shape: 95 dials in 12 minutes.
    expect(dialsFor(world, JOHN).length).toBeGreaterThanOrEqual(5)
    expect(dialsFor(world, JOHN).length).toBeLessThanOrEqual(12)
  })

  it('a leased turn whose socket keeps dying is revived by its timer after the keeper lets go', async () => {
    world.answers[JOHN] = () => 'ok'
    stop = startPersistentGateways()
    await vi.advanceTimersByTimeAsync(10)
    const submitted = requestForSessionProfile(OWNER, ambient, 'prompt.submit', { session_id: SESSION_ID, text: 'go' })
    await vi.advanceTimersByTimeAsync(10)
    await submitted
    world.publish('message.start')

    for (let second = 0; second < 30 && fields().wantOpen; second++) {
      await advance(1_000)
      world
        .sockets()
        .filter(socket => socket.readyState === NetworkSocket.OPEN)
        .forEach(socket => socket.networkDrop())
    }

    expect(fields().wantOpen).toBe(false)
    expect(fields().fastParked).toBe(true)
    $connectionsRegistry.set(registryOf([PRIMARY]))
    let openedAfterMs = -1
    const parkedAt = Date.now()

    for (let second = 0; second < 300 && openedAfterMs < 0; second++) {
      await advance(1_000)

      if (isOpenNow()) {
        openedAfterMs = Date.now() - parkedAt
      }
    }

    expect(openedAfterMs).toBeGreaterThan(0)
    expect(openedAfterMs).toBeLessThanOrEqual(130_000)
  })

  it('a socket that lived past the stable-open window starts a fresh count', async () => {
    world.answers[JOHN] = () => 'ok'
    stop = startPersistentGateways()
    // Three quick deaths (below the budget of five), one stable life, then three more quick deaths:
    // six unstable closes in all, never five in a row.
    await acceptThenClose(1_000, 6_000)
    const quick = dialsFor(world, JOHN).length
    expect(quick).toBeGreaterThanOrEqual(3)
    expect(fields().wantOpen).toBe(true)
    await acceptThenClose(6_000, 30_000)
    await acceptThenClose(1_000, 6_000)
    expect(fields().wantOpen).toBe(true)
  })
})

describe("R5: automatic nudges never refill the budget; the user's own Reconnect does", () => {
  it('focus, visibility and online nudges do not redial a parked scope', async () => {
    stop = startPersistentGateways()
    await advance(40_000)
    const atPark = dialsFor(world, JOHN).length
    expect(fields().wantOpen).toBe(false)

    for (let nudge = 0; nudge < 20; nudge++) {
      reconnectSecondaryGateways()
      reconnectSecondaryGateways({ forceOpenSockets: true })
      await advance(2_000)
    }

    expect(dialsFor(world, JOHN).length).toBe(atPark)
    expect(fields().wantOpen).toBe(false)
  })

  it('nudges during an outage cannot hold the ladder open: the budget still runs out', async () => {
    stop = startPersistentGateways()

    for (let nudge = 0; nudge < 30; nudge++) {
      reconnectSecondaryGateways()
      await advance(1_000)
    }

    await advance(60_000)
    expect(dialsFor(world, JOHN).length).toBeLessThanOrEqual(7)
    expect(fields().wantOpen).toBe(false)
  })

  it("mid-outage the user's Retry refills the count and an automatic nudge does not", async () => {
    stop = startPersistentGateways()
    await advance(1_500)
    expect(dialsFor(world, JOHN).length).toBe(4)
    reconnectSecondaryGateways() // automatic: one dial of its own, the count carries on (the fifth)
    await advance(60_000)
    const automatic = dialsFor(world, JOHN).length
    expect(automatic).toBe(5)
    expect(fields().wantOpen).toBe(false)
  })

  it("mid-outage the user's explicit Retry starts a fresh count of five", async () => {
    stop = startPersistentGateways()
    await advance(1_500)
    expect(dialsFor(world, JOHN).length).toBe(4)
    reconnectSecondaryGateways({ explicit: true }) // a fresh count: its own dial and four more make five
    await advance(60_000)
    expect(dialsFor(world, JOHN).length).toBe(9)
    expect(fields().wantOpen).toBe(false)
  })

  it("the user's own Reconnect (explicit) dials at once with a fresh budget", async () => {
    stop = startPersistentGateways()
    await advance(40_000)
    const atPark = dialsFor(world, JOHN).length

    reconnectSecondaryGateways({ explicit: true })
    await advance(100)
    expect(dialsFor(world, JOHN).length).toBe(atPark + 1)
    await advance(40_000)
    // The explicit nudge's dial was an ordinary automatic dial: one plus four more, then parked again.
    expect(dialsFor(world, JOHN).length).toBe(atPark + 5)
    expect(fields().wantOpen).toBe(false)
  })
})

describe('gates: only automatic dials of a kept route count', () => {
  it('a user Reconnect dial (wake) does not use the budget up', async () => {
    world.answers[JOHN] = () => 'ok'
    stop = startPersistentGateways()
    await advance(10)
    await expect(ensureGatewayForAgent(JOHN, 'default')).resolves.toBe(true)
    world.answers[JOHN] = () => 'fail'
    world.sockets().forEach(socket => socket.networkDrop())
    await advance(40_000)
    const atPark = dialsFor(world, JOHN).length
    expect(fields().wantOpen).toBe(false)

    const settled = ensureActiveGatewayOpen({ explicit: true })
    await advance(ACTIVE_GATEWAY_OPEN_WAIT_MS + 500)
    await settled
    await advance(40_000)

    // One explicit dial (not counted), then a full budget of five automatic dials.
    expect(dialsFor(world, JOHN).length - atPark).toBe(6)
  })

  it('a route nobody keeps stays on the ordinary unbounded ladder', async () => {
    // No keeper: the scope is opened on demand and its ladder is the only thing redialling it.
    await ensureGatewayForAgent(JOHN, 'default').catch(() => undefined)
    await advance(2 * 60_000)

    expect(dialsFor(world, JOHN).length).toBeGreaterThanOrEqual(15)
    expect(fields().wantOpen).toBe(true)
  })

  it('a timeout keeps its own budget of three and is not counted as a fast failure', async () => {
    ;(window as unknown as { hermesDesktop: { getConnectionFor: unknown } }).hermesDesktop.getConnectionFor = vi.fn(
      async ({ connectionId, profile }: { connectionId: string; profile: string }) => {
        world.dials.push({ at: Date.now(), id: connectionId, profile })
        throw new TimeoutError('Timed out connecting to profile "default"')
      }
    )
    stop = startPersistentGateways()
    await advance(5 * 60_000)

    expect(dialsFor(world, JOHN).length).toBe(5)
    expect(fields().fastDials).toBe(0)
  })
})

/** Hold the next dial until open() is called; the dial then goes on to the world's own answer. */
function holdNextDial(): { open: () => void } {
  const desktop = (window as unknown as { hermesDesktop: { getConnectionFor: (args: never) => Promise<unknown> } })
    .hermesDesktop
  const original = desktop.getConnectionFor
  let release: () => void = () => undefined
  const held = new Promise<void>(resolve => {
    release = resolve
  })

  desktop.getConnectionFor = vi.fn(async (args: { connectionId: string; profile: string }) => {
    await held

    return original(args as never)
  })

  return { open: () => release() }
}

/** The state RED found: parked, the keeper has let the route go, a running turn still holds its lease. */
async function parkedThenKeeperReleased(): Promise<void> {
  await runningTurnThenOutage()
  expect(fields().wantOpen).toBe(false)
  $connectionsRegistry.set(registryOf([PRIMARY]))
}

describe('N1: a revived dial re-parks the scope even after the keeper let the route go', () => {
  it('one clicked Stop, then a poll every 3 s for 10 minutes, costs a handful of dials (RED: 81)', async () => {
    await parkedThenKeeperReleased()
    const atPark = dialsFor(world, JOHN).length
    void requestForSessionProfile(OWNER, ambient, 'session.interrupt', STOP).catch(() => undefined)

    for (let poll = 0; poll < 200; poll++) {
      await advance(3_000)
      void requestForSessionProfile(OWNER, ambient, 'session.control.read', { session_id: SESSION_ID }).catch(
        () => undefined
      )
    }

    // Measured: 3 dials (the Stop's, then the lease timer's own retries); rev4 measured 81, installed about 140.
    expect(dialsFor(world, JOHN).length - atPark).toBeLessThanOrEqual(6)
    expect(fields().wantOpen).toBe(false)
    expect(fields().fastParked).toBe(true)
  })

  it('an automatic focus nudge during a person-revived in-flight dial keeps the revival flag, so a failed dial re-parks', async () => {
    await parkedThenKeeperReleased()
    world.answers[JOHN] = () => 'fail'
    const gate = holdNextDial()
    void requestForSessionProfile(OWNER, ambient, 'session.interrupt', STOP).catch(() => undefined)
    await advance(10)

    expect(fields().wantOpen).toBe(true)
    expect(fields().revivedFromPark).toBe(true)

    reconnectSecondaryGateways()
    await advance(10)

    // The automatic nudge re-arms for a dial, but it must not clear the revival flag: the in-flight
    // revived dial is still the one dial a revival allows, so its failure must park the scope again.
    expect(fields().revivedFromPark).toBe(true)

    gate.open()
    await advance(100)

    expect(fields().wantOpen).toBe(false)
    expect(fields().fastParked).toBe(true)
  })

  it('a revived dial that opens and dies inside the stable window is counted and re-parks', async () => {
    await parkedThenKeeperReleased()
    world.answers[JOHN] = () => 'ok'
    const result = await settleRequest(requestForSessionProfile(OWNER, ambient, 'session.interrupt', STOP))

    expect(result.ok).toBe(true)
    expect(isOpenNow()).toBe(true)
    expect(fields().revivedFromPark).toBe(true)
    const dialsAfterRevival = dialsFor(world, JOHN).length

    world
      .sockets()
      .filter(socket => socket.readyState === NetworkSocket.OPEN)
      .forEach(socket => socket.networkDrop())
    await advance(100)

    expect(fields().wantOpen).toBe(false)
    expect(fields().fastParked).toBe(true)
    expect(dialsFor(world, JOHN).length).toBe(dialsAfterRevival)
  })

  it('a revived dial that lives past the stable window then drops clears the flag and counts', async () => {
    await parkedThenKeeperReleased()
    world.answers[JOHN] = () => 'ok'
    const result = await settleRequest(requestForSessionProfile(OWNER, ambient, 'session.interrupt', STOP))

    expect(result.ok).toBe(true)
    expect(fields().revivedFromPark).toBe(true)
    await advance(60_000)
    expect(isOpenNow()).toBe(true)

    world
      .sockets()
      .filter(socket => socket.readyState === NetworkSocket.OPEN)
      .forEach(socket => socket.networkDrop())
    await advance(100)

    expect(fields().revivedFromPark).toBe(false)
    expect(fields().fastDials).toBe(0)
    expect(fields().fastParked).toBe(false)
  })

  it('the lease timer alone, host down for 20 minutes, redials on the park pace (RED: 158)', async () => {
    await parkedThenKeeperReleased()
    const atPark = dialsFor(world, JOHN).length
    await advance(20 * 60_000)

    // Measured: 5 dials in 20 minutes on the 60 s doubling pace; rev4 measured 158, installed 160.
    expect(dialsFor(world, JOHN).length - atPark).toBeLessThanOrEqual(8)
    expect(fields().wantOpen).toBe(false)
    expect(fields().fastParked).toBe(true)
  })

  it('an explicit foreground open of the released route clears the revival: no arbitrary park of a viewed route', async () => {
    await parkedThenKeeperReleased()
    await ensureGatewayForAgent(JOHN, 'default').catch(() => undefined)
    await advance(2 * 60_000)

    expect(fields().revivedFromPark).toBe(false)
    expect(fields().wantOpen).toBe(true)
    expect(fields().fastParked).toBe(false)
    expect(dialsFor(world, JOHN).length).toBeGreaterThanOrEqual(10)
  })

  it('a scope that was never parked and is not kept is still never parked by failures', async () => {
    // The route nobody keeps: ordinary ladder, not a park (the revival flag is false).
    await ensureGatewayForAgent(JOHN, 'default').catch(() => undefined)
    expect(fields().revivedFromPark).toBe(false)
    await advance(2 * 60_000)

    expect(fields().wantOpen).toBe(true)
    expect(fields().fastParked).toBe(false)
  })
})

/** Advance second by second until the keeper has just parked the scope, and stop there. */
async function advanceUntilParked(): Promise<void> {
  for (let second = 0; second < 120 && fields().wantOpen !== false; second++) {
    await advance(1_000)
  }

  expect(fields().wantOpen).toBe(false)
}

describe('N2: a revival that reaches no dial spends nothing', () => {
  async function runningTurnThenImmediateStop(): Promise<{
    atPark: number
    result: { error?: string; ok: boolean }
    stallParksBefore: number
  }> {
    world.answers[JOHN] = () => 'ok'
    stop = startPersistentGateways()
    await vi.advanceTimersByTimeAsync(10)
    const submitted = requestForSessionProfile(OWNER, ambient, 'prompt.submit', { session_id: SESSION_ID, text: 'go' })
    await vi.advanceTimersByTimeAsync(10)
    await submitted
    world.publish('message.start')
    await advance(6_000)
    world.answers[JOHN] = () => 'fail'
    world.sockets().forEach(socket => socket.networkDrop())
    await advanceUntilParked()
    const atPark = dialsFor(world, JOHN).length
    const stallParksBefore = (fields() as unknown as { stallParks: number }).stallParks
    const result = await settleRequest(requestForSessionProfile(OWNER, ambient, 'session.interrupt', STOP))

    return { atPark, result, stallParksBefore }
  }

  it('a Stop the moment after the park meets the cooldown: no dial, park exactly as before, interval unspent', async () => {
    const { atPark, result, stallParksBefore } = await runningTurnThenImmediateStop()

    expect(result.ok).toBe(false)
    expect(result.error).toContain('reconnecting')
    expect(dialsFor(world, JOHN).length - atPark).toBe(0)
    expect(fields().wantOpen).toBe(false)
    expect(fields().fastParked).toBe(true)
    expect(fields().revivedFromPark).toBe(false)
    expect((fields() as unknown as { stallParks: number }).stallParks).toBe(stallParksBefore)
    expect(fields().personReviveAt).toBeNull()
  })

  it('the next Stop, once the cooldown is over but well inside 30 s, is still allowed one dial', async () => {
    await runningTurnThenImmediateStop()
    const atFirst = dialsFor(world, JOHN).length
    world.answers[JOHN] = () => 'ok'
    await advance(16_000)
    const second = await settleRequest(requestForSessionProfile(OWNER, ambient, 'session.interrupt', STOP))

    expect(second.ok).toBe(true)
    expect(dialsFor(world, JOHN).length - atFirst).toBe(1)
  })

  it('the park pace is not doubled by a Stop that dialled nothing', async () => {
    await runningTurnThenImmediateStop()
    const entry = fields() as unknown as { stallParks: number; stallRetryAt: number }

    // One park so far (the keeper's), so the retry stays on the first rung of the 60 s doubling.
    expect(entry.stallParks).toBe(1)
    expect(entry.stallRetryAt - Date.now()).toBeLessThanOrEqual(90_000)
  })
})

describe('marker: only a real USER_STOP marker counts as a person', () => {
  for (const [label, marker] of [
    ['false', false],
    ['the string "true"', 'true'],
    ['the number 1', 1],
    ['null', null],
    ['undefined', undefined]
  ] as const) {
    it(`[USER_STOP]: ${label} meets the park: no dial`, async () => {
      await runningTurnThenOutage()
      world.answers[JOHN] = () => 'ok'
      const dialsBefore = dialsFor(world, JOHN).length

      const result = await settleRequest(
        requestForSessionProfile(OWNER, ambient, 'session.interrupt', { session_id: SESSION_ID, [USER_STOP]: marker })
      )

      expect(result.ok).toBe(false)
      expect(result.error).toContain('is parked')
      expect(dialsFor(world, JOHN).length).toBe(dialsBefore)
    })
  }

  it('the pin object the routing layer swaps in for the marker is a person (one dial)', async () => {
    await runningTurnThenOutage()
    world.answers[JOHN] = () => 'ok'
    const dialsBefore = dialsFor(world, JOHN).length
    const gateway = (johnEntry() as unknown as { gateway: { pinRoutedStop: (p: Record<string, unknown>) => unknown } })
      .gateway

    // The real client (api/client.ts pinRoutedStop) answers `{ ...params, [USER_STOP]: <the params object> }`
    // for a canonical session; the mock client does not pin, so this stands in for it with the same shape.
    const pinSpy = vi.spyOn(gateway, 'pinRoutedStop').mockImplementation(params => ({ ...params, [USER_STOP]: params }))

    await settleRequest(requestForSessionProfile(OWNER, ambient, 'session.interrupt', { ...STOP }))

    expect(pinSpy).toHaveBeenCalled()
    expect(dialsFor(world, JOHN).length - dialsBefore).toBe(1)
  })
})

describe('rate bound: no parallel double revival', () => {
  it('a Stop and a prompt retain made in the same tick share one dial', async () => {
    await runningTurnThenOutage()
    world.answers[JOHN] = () => 'ok'
    const dialsBefore = dialsFor(world, JOHN).length

    const stopped = settleRequest(requestForSessionProfile(OWNER, ambient, 'session.interrupt', STOP))
    const retained = retainGatewayForAgent(JOHN, 'default', { userTurn: true })
    await advance(200)
    const release = await retained
    await stopped
    release()

    expect(dialsFor(world, JOHN).length - dialsBefore).toBe(1)
  })
})
