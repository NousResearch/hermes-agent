import { JsonRpcGatewayError, LIVENESS_PROBE_TIMEOUT_MS, LIVENESS_REPROBE_DELAY_MS } from '@hermes/shared'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { deferred } from '../../../test/deferred'

import { createPrimaryRecoveryHandler, createWakeRecovery, joinInFlightPrimaryReconnect } from './wake-recovery'

beforeEach(() => {
  vi.useFakeTimers()
})

afterEach(() => {
  vi.useRealTimers()
})

describe('createWakeRecovery', () => {
  it('redials for forced recovery even when the joined ordinary dial connected', async () => {
    const wake = {
      isReconnecting: vi.fn().mockReturnValueOnce(true).mockReturnValue(false),
      awaitActiveDial: () => Promise.resolve({ connected: true, reauthError: null })
    }

    await expect(joinInFlightPrimaryReconnect(wake, { forceRevalidate: true, isCurrent: () => true })).resolves.toBe(
      'redial'
    )
  })

  it('coalesces concurrent probes and rapid wakes during the 3s reprobe delay into one spaced two-strike sequence', async () => {
    let workingSessionCount = 1
    let open = true
    const probes: Array<ReturnType<typeof deferred<unknown>>> = []

    const onReprobeForceClose = vi.fn(() => {
      open = false
      recovery.noteSocketClosed()
    })

    const recovery = createWakeRecovery({
      canProbe: () => open,
      canReconnect: () => !open,
      getWorkingSessionCount: () => workingSessionCount,
      onReprobeForceClose,
      probe: () => {
        const next = deferred<unknown>()
        probes.push(next)

        return next.promise
      }
    })

    const p1 = recovery.probeLiveness()
    const p2 = recovery.probeLiveness()
    expect(probes).toHaveLength(1)

    probes[0].reject(new Error('timeout 1'))
    const [o1, o2] = await Promise.all([p1, p2])
    expect(o1.status).toBe('deferred')
    expect(o2.status).toBe('deferred')
    expect(onReprobeForceClose).not.toHaveBeenCalled()

    await vi.advanceTimersByTimeAsync(1_500)
    const duringDelay = await recovery.probeLiveness()
    expect(duringDelay.status).toBe('deferred')
    expect(probes).toHaveLength(1)

    await vi.advanceTimersByTimeAsync(LIVENESS_REPROBE_DELAY_MS - 1_500)
    expect(probes).toHaveLength(2)

    const joined = recovery.probeLiveness()
    expect(probes).toHaveLength(2)

    probes[1].reject(new Error('timeout 2'))
    const joinedOutcome = await joined
    expect(joinedOutcome.status).toBe('dead')
    expect(onReprobeForceClose).toHaveBeenCalledTimes(1)
    expect(recovery.consumeForceClose(joinedOutcome.token)).toBe(false)

    open = true
    recovery.noteSocketOpen()
    workingSessionCount = 1

    const fresh = recovery.probeLiveness()
    expect(probes).toHaveLength(3)
    probes[2].reject(new Error('fresh timeout'))
    expect((await fresh).status).toBe('deferred')
    expect(onReprobeForceClose).toHaveBeenCalledTimes(1)
  })

  it('gives an idle socket one re-probe after a passive wake, then closes it if still silent', async () => {
    const probes: Array<ReturnType<typeof deferred<unknown>>> = []
    const onReprobeForceClose = vi.fn()

    const recovery = createWakeRecovery({
      canProbe: () => true,
      canReconnect: () => false,
      getWorkingSessionCount: () => 0,
      onReprobeForceClose,
      probe: () => {
        const next = deferred<unknown>()
        probes.push(next)

        return next.promise
      }
    })

    const wakeUnanswered = async () => {
      const focus = recovery.probeLiveness('focus')
      const visibility = recovery.probeLiveness('visibility')
      probes.at(-1)!.reject(new Error('gateway busy'))
      expect((await focus).status).toBe('deferred')
      expect((await visibility).status).toBe('deferred')
      await vi.advanceTimersByTimeAsync(LIVENESS_REPROBE_DELAY_MS)
    }

    // Busy: the re-probe is answered, and the next wake starts a clean streak.
    await wakeUnanswered()
    expect(probes).toHaveLength(2)
    probes[1].resolve({})
    await vi.advanceTimersByTimeAsync(0)
    expect(onReprobeForceClose).not.toHaveBeenCalled()

    // Dead: silent through the re-probe too.
    await wakeUnanswered()
    expect(probes).toHaveLength(4)
    probes[3].reject(new Error('still silent'))
    await vi.advanceTimersByTimeAsync(0)
    expect(onReprobeForceClose).toHaveBeenCalledTimes(1)
  })

  it('upgrades a shared passive probe when a strong wake signal joins it', async () => {
    const probe = deferred<unknown>()

    const recovery = createWakeRecovery({
      canProbe: () => true,
      canReconnect: () => false,
      getWorkingSessionCount: () => 0,
      onReprobeForceClose: vi.fn(),
      probe: () => probe.promise
    })

    const focus = recovery.probeLiveness('focus')
    const online = recovery.probeLiveness('online')
    probe.reject(new Error('transport dead'))
    const [focusOutcome, onlineOutcome] = await Promise.all([focus, online])

    expect(focusOutcome.status).toBe('dead')
    expect(onlineOutcome.status).toBe('dead')
    expect(recovery.consumeForceClose(focusOutcome.token)).toBe(true)
  })

  it('treats -32601 as alive and resets the failure streak after recovery', async () => {
    const probes: Array<ReturnType<typeof deferred<unknown>>> = []
    const onReprobeForceClose = vi.fn()

    const recovery = createWakeRecovery({
      canProbe: () => true,
      canReconnect: () => false,
      getWorkingSessionCount: () => 1,
      onReprobeForceClose,
      probe: () => {
        const next = deferred<unknown>()
        probes.push(next)

        return next.promise
      }
    })

    const first = recovery.probeLiveness()
    probes[0].reject(new Error('timeout'))
    expect((await first).status).toBe('deferred')

    await vi.advanceTimersByTimeAsync(LIVENESS_REPROBE_DELAY_MS)
    expect(probes).toHaveLength(2)
    probes[1].reject(new JsonRpcGatewayError('Method not found', { code: -32601 }))
    await Promise.resolve()
    await Promise.resolve()

    const next = recovery.probeLiveness()
    expect(probes).toHaveLength(3)
    probes[2].reject(new Error('later timeout'))
    expect((await next).status).toBe('deferred')
    expect(onReprobeForceClose).not.toHaveBeenCalled()
  })

  it('fences stale probes across socket generations and route changes without clobbering a newer probe', async () => {
    const probes: Array<ReturnType<typeof deferred<unknown>>> = []

    const recovery = createWakeRecovery({
      canProbe: () => true,
      canReconnect: () => false,
      getWorkingSessionCount: () => 0,
      onReprobeForceClose: vi.fn(),
      probe: () => {
        const next = deferred<unknown>()
        probes.push(next)

        return next.promise
      }
    })

    const oldSocketProbe = recovery.probeLiveness()
    expect(probes).toHaveLength(1)

    recovery.noteSocketClosed()
    recovery.noteSocketOpen()

    const newSocketProbe = recovery.probeLiveness()
    expect(probes).toHaveLength(2)

    probes[0].reject(new Error('old timeout'))
    const oldOutcome = await oldSocketProbe
    expect(oldOutcome.status).toBe('stale')
    expect(recovery.consumeForceClose(oldOutcome.token)).toBe(false)

    const coalescedOnNew = recovery.probeLiveness()
    expect(probes).toHaveLength(2)

    recovery.noteRouteChange()
    probes[1].reject(new Error('old route timeout'))
    const [oNew, oCoalesced] = await Promise.all([newSocketProbe, coalescedOnNew])
    expect(oNew.status).toBe('stale')
    expect(oCoalesced.status).toBe('stale')
    expect(recovery.isRouteCurrent(oNew.token)).toBe(false)
  })

  it('lets a waiting reconnect go on past a stuck gateway, and still closes on a later dead verdict', async () => {
    const probe = deferred<unknown>()
    const onReprobeForceClose = vi.fn()

    const recovery = createWakeRecovery({
      canProbe: () => true,
      canReconnect: () => false,
      getWorkingSessionCount: () => 0,
      onReprobeForceClose,
      probe: () => probe.promise
    })

    const waiting = recovery.probeLiveness()
    await vi.advanceTimersByTimeAsync(LIVENESS_PROBE_TIMEOUT_MS * 2)
    expect((await waiting).status).toBe('deferred')
    expect(onReprobeForceClose).not.toHaveBeenCalled()

    probe.reject(new Error('dead'))
    await vi.advanceTimersByTimeAsync(0)
    expect(onReprobeForceClose).toHaveBeenCalledOnce()
  })

  it('consumes a dead verdict force-close at most once across coalesced callers', async () => {
    const probe = deferred<unknown>()

    const recovery = createWakeRecovery({
      canProbe: () => true,
      canReconnect: () => false,
      getWorkingSessionCount: () => 0,
      onReprobeForceClose: vi.fn(),
      probe: () => probe.promise
    })

    const a = recovery.probeLiveness()
    const b = recovery.probeLiveness()

    probe.reject(new Error('dead'))
    const [oa, ob] = await Promise.all([a, b])

    expect(oa.status).toBe('dead')
    expect(ob.status).toBe('dead')
    expect(recovery.consumeForceClose(oa.token)).toBe(true)
    expect(recovery.consumeForceClose(ob.token)).toBe(false)
  })

  it('does not wedge inFlightProbe if probe() throws synchronously', async () => {
    let calls = 0

    const recovery = createWakeRecovery({
      canProbe: () => true,
      canReconnect: () => false,
      getWorkingSessionCount: () => 0,
      onReprobeForceClose: vi.fn(),
      probe: () => {
        calls += 1

        if (calls === 1) {
          throw new Error('sync transport error')
        }

        return Promise.resolve({ ok: true })
      }
    })

    const first = await recovery.probeLiveness()
    expect(first.status).toBe('dead')

    const second = await recovery.probeLiveness()
    expect(second.status).toBe('alive')
    expect(calls).toBe(2)
  })

  it('retains one foreground wake nudge during reconnecting and enforces route, open, reauth, and paired-wake rules', () => {
    let canReconnect = true

    const recovery = createWakeRecovery({
      canProbe: () => false,
      canReconnect: () => canReconnect,
      getWorkingSessionCount: () => 0,
      onReprobeForceClose: vi.fn(),
      probe: () => Promise.resolve({ ok: true })
    })

    const backoffAttempt = recovery.beginReconnectAttempt('backoff')
    expect(backoffAttempt).not.toBeNull()
    expect(recovery.isReconnecting()).toBe(true)
    expect(recovery.beginReconnectAttempt('wake')).toBeNull()
    expect(recovery.noteWakeWhileReconnecting('visibility')).toBe(true)
    expect(recovery.noteWakeWhileReconnecting('focus')).toBe(true)
    expect(recovery.finishReconnectAttempt(backoffAttempt!)).toBe('prompt')
    expect(recovery.isReconnecting()).toBe(false)

    const promptAttempt = recovery.beginReconnectAttempt('wake')
    expect(promptAttempt).not.toBeNull()
    expect(recovery.noteWakeWhileReconnecting('focus')).toBe(false)
    expect(recovery.finishReconnectAttempt(promptAttempt!)).toBe('backoff')

    const wakeOfflineAttempt = recovery.beginReconnectAttempt('wake')
    expect(recovery.noteWakeWhileReconnecting('online')).toBe(true)
    expect(recovery.finishReconnectAttempt(wakeOfflineAttempt!)).toBe('prompt')

    const stalledWakeAttempt = recovery.beginReconnectAttempt('wake')
    vi.advanceTimersByTime(300)
    expect(recovery.noteWakeWhileReconnecting('focus')).toBe(true)
    expect(recovery.finishReconnectAttempt(stalledWakeAttempt!)).toBe('prompt')

    const openingAttempt = recovery.beginReconnectAttempt('backoff')
    expect(recovery.noteWakeWhileReconnecting('visibility')).toBe(true)
    recovery.noteSocketOpen()
    canReconnect = false
    expect(recovery.finishReconnectAttempt(openingAttempt!)).toBe('none')

    canReconnect = true
    const oldRouteAttempt = recovery.beginReconnectAttempt('backoff')
    expect(recovery.noteWakeWhileReconnecting('visibility')).toBe(true)
    recovery.noteRouteChange()
    expect(recovery.finishReconnectAttempt(oldRouteAttempt!)).toBe('backoff')

    const reauthAttempt = recovery.beginReconnectAttempt('manual')
    expect(recovery.noteWakeWhileReconnecting('focus')).toBe(true)
    canReconnect = false
    expect(recovery.noteWakeWhileReconnecting('online')).toBe(false)
    expect(recovery.finishReconnectAttempt(reauthAttempt!)).toBe('none')

    canReconnect = true
    const disposedAttempt = recovery.beginReconnectAttempt('backoff')
    expect(recovery.noteWakeWhileReconnecting('visibility')).toBe(true)
    recovery.dispose()
    expect(recovery.isReconnecting()).toBe(false)
    canReconnect = false
    expect(recovery.finishReconnectAttempt(disposedAttempt!)).toBe('none')
  })

  it('tracks an active dial across request-driven attempts, retains wake nudges, and settles on finish, route change, or dispose', async () => {
    const recovery = createWakeRecovery({
      canProbe: () => false,
      canReconnect: () => true,
      getWorkingSessionCount: () => 0,
      onReprobeForceClose: vi.fn(),
      probe: () => Promise.resolve({ ok: true })
    })

    expect(recovery.awaitActiveDial()).toBeNull()

    const requestAttempt = recovery.beginReconnectAttempt('request')
    expect(requestAttempt).not.toBeNull()
    const dial1 = recovery.awaitActiveDial()
    expect(dial1).not.toBeNull()
    expect(recovery.awaitActiveDial()).toBe(dial1)

    expect(recovery.noteWakeWhileReconnecting('visibility')).toBe(true)
    expect(recovery.noteWakeWhileReconnecting('focus')).toBe(true)

    recovery.settleReconnectDial(requestAttempt!, { connected: false, reauthError: null })
    await expect(dial1).resolves.toEqual({ connected: false, reauthError: null })
    expect(recovery.awaitActiveDial()).toBeNull()
    expect(recovery.finishReconnectAttempt(requestAttempt!)).toBe('prompt')

    const earlyExitAttempt = recovery.beginReconnectAttempt('backoff')
    const dial2 = recovery.awaitActiveDial()
    expect(recovery.finishReconnectAttempt(earlyExitAttempt!)).toBe('backoff')
    await expect(dial2).resolves.toEqual({ connected: false, reauthError: null })

    const routeChangeAttempt = recovery.beginReconnectAttempt('backoff')
    const dial3 = recovery.awaitActiveDial()
    recovery.noteRouteChange()
    await expect(dial3).resolves.toEqual({ connected: false, reauthError: null })
    expect(recovery.awaitActiveDial()).toBeNull()
    expect(recovery.finishReconnectAttempt(routeChangeAttempt!)).toBe('backoff')

    const disposedAttempt = recovery.beginReconnectAttempt('request')
    const dial4 = recovery.awaitActiveDial()
    recovery.dispose()
    await expect(dial4).resolves.toEqual({ connected: false, reauthError: null })
    expect(recovery.finishReconnectAttempt(disposedAttempt!)).toBe('backoff')
  })

  it('createPrimaryRecoveryHandler coalesces concurrent callers, respects reauth and availability, and skips duplicate dials during post-dial refresh', async () => {
    let open = false
    let unavailable = false
    let reauthError: unknown = null
    let started = 0
    let activeToken: ReturnType<typeof recovery.beginReconnectAttempt> = null

    const gateway = { id: 'primary' }
    const recovery = createWakeRecovery({
      canProbe: () => open,
      canReconnect: () => !open && !unavailable && !reauthError,
      getWorkingSessionCount: () => 0,
      onReprobeForceClose: vi.fn(),
      probe: () => Promise.resolve({ ok: true })
    })

    const recover = createPrimaryRecoveryHandler({
      gateway,
      getReauthError: () => reauthError,
      isOpen: () => open,
      isUnavailable: () => unavailable,
      startRequestReconnect: () => {
        started += 1
        activeToken = recovery.beginReconnectAttempt('request')
      },
      wakeRecovery: recovery
    })

    const first = recover()
    const second = recover()
    expect(started).toBe(1)
    expect(activeToken).not.toBeNull()

    open = true
    recovery.settleReconnectDial(activeToken!, { connected: true, reauthError: null })
    await expect(Promise.all([first, second])).resolves.toEqual([
      { gateway, reauthError: null },
      { gateway, reauthError: null }
    ])

    open = false
    await expect(recover()).resolves.toEqual({ gateway: null, reauthError: null })
    expect(started).toBe(1)

    recovery.finishReconnectAttempt(activeToken!)

    reauthError = Object.assign(new Error('Sign in again'), { needsOauthLogin: true })
    await expect(recover()).resolves.toEqual({ gateway: null, reauthError })
    expect(started).toBe(1)

    reauthError = null
    unavailable = true
    await expect(recover()).resolves.toEqual({ gateway: null, reauthError: null })
    expect(started).toBe(1)

    open = true
    await expect(recover()).resolves.toEqual({ gateway, reauthError: null })
  })
})
