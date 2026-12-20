// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { createClientSessionState } from '@/lib/chat-runtime'

import type { PresenceSnapshot } from '../../electron/presence'

import { $browserNotificationPermission } from './browser-notification-permission'
import { $gateway } from './gateway'
import {
  $nativeNotifyPrefs,
  __resetTrackedDesktopChatSessionsForTests,
  setNativeNotifyEnabled,
  setNativeNotifyKind
} from './native-notifications'
import {
  createPresenceReporter,
  PRESENCE_REPORT_MS,
  presenceEvidence,
  type PresenceInputs,
  type PresenceReporterDeps,
  startPresenceReporter
} from './presence'
import { $activeSessionId, $selectedStoredSessionId } from './session'
import { $sessionStates } from './session-states'

const NOW = Date.UTC(2026, 10, 20, 12)

function fakeChannel(clientActivity = true, clientActivityConnection = true) {
  const calls: Record<string, unknown>[] = []

  return {
    calls,
    clientActivity,
    clientActivityConnection,
    connectionState: 'open',
    request: vi.fn(async (method: string, params: Record<string, unknown>) => {
      if (method === 'client.activity') {
        calls.push(params)
      }

      return {} as never
    })
  }
}

let seq = 0

function fakeSystem(initial: Pick<PresenceSnapshot, 'idleSeconds' | 'locked' | 'suspended' | 'system'>) {
  let snapshot: PresenceSnapshot = { ...initial, sampledAt: Date.now(), seq: ++seq }
  const listeners = new Set<(next: PresenceSnapshot) => void>()

  return {
    get: vi.fn(async () => snapshot),
    onChange: (callback: (next: PresenceSnapshot) => void) => {
      listeners.add(callback)

      return () => void listeners.delete(callback)
    },
    // What main would push; `get` keeps answering the newest value.
    push: (next: Partial<PresenceSnapshot>) => {
      snapshot = { ...snapshot, sampledAt: Date.now(), seq: ++seq, ...next }
      listeners.forEach(listener => listener(snapshot))
    },
    set: (next: Partial<PresenceSnapshot>) =>
      void (snapshot = { ...snapshot, sampledAt: Date.now(), seq: ++seq, ...next })
  }
}

interface View {
  canAlert: boolean
  focused: boolean
  sessionId: null | string
  visible: boolean
}

function harness({
  channel = fakeChannel(),
  system,
  view: initial = {}
}: { channel?: ReturnType<typeof fakeChannel>; system?: ReturnType<typeof fakeSystem>; view?: Partial<View> } = {}) {
  const view: View = { canAlert: true, focused: true, sessionId: 's1', visible: true, ...initial }
  const target = new EventTarget()

  const deps: PresenceReporterDeps = {
    canAlert: () => view.canAlert,
    focused: () => view.focused,
    inputTarget: target,
    system,
    view: () => (view.sessionId ? { channel, kind: 'session', sessionId: view.sessionId } : { channel, kind: 'none' }),
    visible: () => view.visible
  }

  const reporter = createPresenceReporter(deps)

  return {
    channel,
    reporter,
    view,
    input: () => target.dispatchEvent(new Event('keydown')),
    settle: async (ms = 0) => {
      await vi.advanceTimersByTimeAsync(ms)
    }
  }
}

beforeEach(() => {
  vi.useFakeTimers()
  vi.setSystemTime(NOW)
})

afterEach(() => void vi.useRealTimers())

const page = (overrides: Partial<PresenceInputs> = {}): PresenceInputs => ({
  focused: true,
  lastPageInputAt: NOW - 10_000,
  locked: false,
  now: NOW,
  suspended: false,
  system: false,
  systemIdleSeconds: null,
  visible: true,
  ...overrides
})

describe('presenceEvidence', () => {
  it('uses the OS idle clock whatever this window is doing, and page input otherwise', () => {
    expect(presenceEvidence(page({ system: true, systemIdleSeconds: 5, visible: false, focused: false }))).toEqual({
      active: true,
      basis: 'system',
      idleSeconds: 5
    })
    expect(presenceEvidence(page({ system: true, systemIdleSeconds: 5, locked: true })).active).toBe(false)
    expect(presenceEvidence(page({ system: true, systemIdleSeconds: 5, suspended: true })).active).toBe(false)
    expect(presenceEvidence(page({ lastPageInputAt: null, system: true, systemIdleSeconds: 61 })).active).toBe(false)
    // Live DOM input inside a visible, focused, unlocked window blends with a lagging OS idle clock.
    expect(presenceEvidence(page({ system: true, systemIdleSeconds: 120, lastPageInputAt: NOW - 4_000 }))).toEqual({
      active: true,
      basis: 'system',
      idleSeconds: 4
    })
    expect(presenceEvidence(page({ system: true, systemIdleSeconds: 120, focused: false })).active).toBe(false)
    expect(presenceEvidence(page({ system: true, systemIdleSeconds: 120, visible: false })).active).toBe(false)

    expect(presenceEvidence(page())).toEqual({ active: true, basis: 'page', idleSeconds: 10 })
    expect(presenceEvidence(page({ lastPageInputAt: NOW - 61_000 })).active).toBe(false)
    // Focus and visibility are never evidence: no input means nothing to report.
    expect(presenceEvidence(page({ lastPageInputAt: null }))).toEqual({
      active: false,
      basis: 'page',
      idleSeconds: null
    })
    expect(presenceEvidence(page({ visible: false })).active).toBe(false)
  })
})

describe('createPresenceReporter', () => {
  it('reports once when the user becomes active, then refreshes every 30s on continued input', async () => {
    const { channel, input, settle } = harness()

    await settle()
    expect(channel.calls).toEqual([])

    input()
    await settle()
    expect(channel.calls).toEqual([{ basis: 'page', can_alert: true, idle_seconds: 0, sessions: ['s1'] }])

    for (let second = 1; second < 30; second += 1) {
      await settle(1000)
      input()
      await settle(0)
    }

    expect(channel.calls).toHaveLength(1)
    await settle(1000)
    input()
    await settle(0)
    expect(channel.calls).toHaveLength(2)

    // Walking away: one final active report while idle < 60s, then silence.
    await settle(300_000)
    expect(channel.calls).toHaveLength(3)
    expect(channel.calls.every(call => (call.idle_seconds as number) < 60)).toBe(true)
  })

  it('sends nothing to a backend that did not advertise client_activity', async () => {
    const { channel, input, settle } = harness({ channel: fakeChannel(false) })

    input()
    await settle(120_000)

    expect(channel.request).not.toHaveBeenCalled()
  })

  it('reports connection-level activity without a session in view when primary channel is usable', async () => {
    const { channel, input, settle } = harness({ view: { sessionId: null } })

    input()
    await settle(60_000)

    expect(channel.calls).toEqual([
      { basis: 'page', can_alert: true, idle_seconds: 0, sessions: [] },
      { basis: 'page', can_alert: true, idle_seconds: 45, sessions: [] }
    ])
  })

  it('reports nothing when no usable channel is present', async () => {
    const target = new EventTarget()
    const reporter = createPresenceReporter({
      canAlert: () => true,
      focused: () => true,
      inputTarget: target,
      view: () => ({ channel: null, kind: 'none' }),
      visible: () => true
    })

    target.dispatchEvent(new Event('keydown'))
    await vi.advanceTimersByTimeAsync(60_000)
    reporter.stop()
  })

  it('reports connection-level activity on an unroutable view when backed by the shared primary channel', async () => {
    const channel = fakeChannel()
    const system = fakeSystem({ system: true, idleSeconds: 4, locked: false, suspended: false })
    const target = new EventTarget()
    let canAlert = true

    const reporter = createPresenceReporter({
      canAlert: sessionId => {
        expect(sessionId).toBeNull()

        return canAlert
      },
      focused: () => false,
      inputTarget: target,
      system,
      view: () => ({ channel, kind: 'unroutable' }),
      visible: () => false
    })

    await vi.advanceTimersByTimeAsync(0)
    canAlert = false
    reporter.refresh()
    await vi.advanceTimersByTimeAsync(0)
    reporter.stop()

    expect(channel.calls).toEqual([
      { basis: 'system', can_alert: true, idle_seconds: 4, sessions: [] },
      { basis: 'system', can_alert: false, idle_seconds: 4, sessions: [] }
    ])
  })

  describe('a session-only backend (client_activity without client_activity_connection)', () => {
    it('gets no periodic empty claims on Settings or a draft, only the one-time leave withdrawal', async () => {
      const channel = fakeChannel(true, false)
      const system = fakeSystem({ system: true, idleSeconds: 1, locked: false, suspended: false })
      const { reporter, settle, view } = harness({ channel, system })

      await settle()
      view.sessionId = null
      reporter.refresh()
      await settle()
      const afterLeave = channel.calls.length

      // Repeated ticks on a non-chat view, user still active: nothing more, so input the backend
      // saw (a submit) is never erased by a frame it would read as a withdrawal.
      for (let tick = 0; tick < 5; tick += 1) {
        reporter.refresh()
        await settle(PRESENCE_REPORT_MS)
      }

      reporter.stop()

      expect(channel.calls.slice(0, afterLeave)).toEqual([
        { basis: 'system', can_alert: true, idle_seconds: 1, sessions: ['s1'] },
        expect.objectContaining({ can_alert: false, sessions: [] })
      ])
      expect(channel.calls).toHaveLength(afterLeave)
      expect(channel.calls.filter(call => call.can_alert === true && (call.sessions as string[]).length === 0)).toEqual(
        []
      )
    })

    it('never sends an empty claim on a shared-primary unroutable view', async () => {
      const channel = fakeChannel(true, false)
      const system = fakeSystem({ system: true, idleSeconds: 4, locked: false, suspended: false })

      const reporter = createPresenceReporter({
        canAlert: () => true,
        focused: () => true,
        inputTarget: new EventTarget(),
        system,
        view: () => ({ channel, kind: 'unroutable' }),
        visible: () => true
      })

      await vi.advanceTimersByTimeAsync(PRESENCE_REPORT_MS * 3)
      reporter.stop()

      expect(channel.calls).toEqual([])
    })

    it('still gets named claims and away on lock', async () => {
      const channel = fakeChannel(true, false)
      const system = fakeSystem({ system: true, idleSeconds: 2, locked: false, suspended: false })
      const { reporter, settle } = harness({ channel, system })

      await settle()
      system.push({ locked: true })
      await settle()
      reporter.stop()

      expect(channel.calls).toEqual([
        { basis: 'system', can_alert: true, idle_seconds: 2, sessions: ['s1'] },
        expect.objectContaining({ away: true, sessions: [] })
      ])
    })

    it('away on lock still reaches it from a non-chat view', async () => {
      const channel = fakeChannel(true, false)
      const system = fakeSystem({ system: true, idleSeconds: 2, locked: false, suspended: false })
      const { reporter, settle } = harness({ channel, system, view: { sessionId: null } })

      await settle()
      system.push({ locked: true })
      await settle()
      reporter.stop()

      expect(channel.calls).toEqual([expect.objectContaining({ away: true, sessions: [] })])
    })
  })

  it('stops connection-level claims when the connection reopens on a session-only backend', async () => {
    const channel = { ...fakeChannel(true, true) }
    const system = fakeSystem({ system: true, idleSeconds: 1, locked: false, suspended: false })
    const { reporter, settle } = harness({ channel, system, view: { sessionId: null } })

    await settle()
    expect(channel.calls).toEqual([{ basis: 'system', can_alert: true, idle_seconds: 1, sessions: [] }])

    // Reconnected to an older backend: the shared channel resets the flag for the new connection.
    channel.clientActivityConnection = false
    reporter.reconnected()

    for (let tick = 0; tick < 4; tick += 1) {
      reporter.refresh()
      await settle(PRESENCE_REPORT_MS)
    }

    reporter.stop()

    expect(channel.calls.filter(call => call.can_alert === true)).toHaveLength(1)
  })

  it('sends away on both told channel and primary channel when locked', async () => {
    const primary = fakeChannel()
    const remote = fakeChannel()
    const system = fakeSystem({ system: true, idleSeconds: 2, locked: false, suspended: false })
    const target = new EventTarget()

    const reporter = createPresenceReporter({
      canAlert: () => true,
      focused: () => true,
      inputTarget: target,
      primaryChannel: () => primary,
      system,
      view: () => ({ channel: remote, kind: 'session', sessionId: 's1' }),
      visible: () => true
    })

    await vi.advanceTimersByTimeAsync(0)
    system.push({ locked: true })
    await vi.advanceTimersByTimeAsync(0)
    reporter.stop()

    expect(remote.calls).toEqual([
      { basis: 'system', can_alert: true, idle_seconds: 2, sessions: ['s1'] },
      expect.objectContaining({ away: true, basis: 'system', sessions: [] })
    ])
    expect(primary.calls).toEqual([expect.objectContaining({ away: true, basis: 'system', sessions: [] })])
  })

  it('stops sending active claims when idle on a non-chat view, and withdraws if can_alert flips false', async () => {
    const system = fakeSystem({ system: true, idleSeconds: 5, locked: false, suspended: false })
    const { channel, settle, view } = harness({ system, view: { sessionId: null } })

    await settle()
    expect(channel.calls).toEqual([{ basis: 'system', can_alert: true, idle_seconds: 5, sessions: [] }])

    // Idle >= 60s with can_alert unchanged: no extra calls (lets gateway timer expire naturally).
    system.push({ idleSeconds: 90 })
    await settle(60_000)
    expect(channel.calls).toHaveLength(1)

    // While idle, can_alert turns false: withdraws explicitly with can_alert: false.
    view.canAlert = false
    system.push({ idleSeconds: 160 })
    await settle()
    expect(channel.calls).toEqual([
      { basis: 'system', can_alert: true, idle_seconds: 5, sessions: [] },
      { basis: 'system', can_alert: false, idle_seconds: 160, sessions: [] }
    ])
  })

  it('page tier ignores input while the document is hidden', async () => {
    const { channel, input, settle, view } = harness({ view: { visible: false } })

    input()
    await settle(60_000)
    view.visible = true
    await settle(15_000)

    expect(channel.calls).toEqual([])
  })

  it('system tier reports while the window is unfocused and hidden', async () => {
    const system = fakeSystem({ system: true, idleSeconds: 3, locked: false, suspended: false })
    const { channel, settle } = harness({ system, view: { canAlert: false, focused: false, visible: false } })

    await settle()

    expect(channel.calls).toEqual([{ basis: 'system', can_alert: false, idle_seconds: 3, sessions: ['s1'] }])
  })

  it('system tier: input in this window after an idle spell asks the OS clock again at once', async () => {
    const system = fakeSystem({ system: true, idleSeconds: 120, locked: false, suspended: false })
    const { channel, input, settle } = harness({ system })

    await settle()
    expect(channel.calls).toEqual([])

    // The user is back and touches this window: the OS clock restarts, and main has not polled yet.
    system.set({ idleSeconds: 0 })
    input()
    await settle(100)
    // Not before the OS has had a moment to count that input.
    expect(channel.calls).toEqual([])
    await settle(200)

    // The fresh sample dates from the input, a quarter of a second ago.
    expect(channel.calls).toEqual([{ basis: 'system', can_alert: true, idle_seconds: 0.25, sessions: ['s1'] }])
  })

  it('system tier: unfocused input in this window is not evidence, and asks the OS clock at most once a second', async () => {
    // Input while unfocused does not blend with the OS idle clock; the wake check stays capped at 1/s.
    const system = fakeSystem({ system: true, idleSeconds: 120, locked: false, suspended: false })
    const { channel, input, settle } = harness({ system, view: { focused: false } })

    await settle()
    const asked = system.get.mock.calls.length

    for (let tenth = 0; tenth < 50; tenth += 1) {
      input()
      await settle(100)
    }

    expect(channel.calls).toEqual([])
    expect(system.get.mock.calls.length - asked).toBeGreaterThanOrEqual(4)
    expect(system.get.mock.calls.length - asked).toBeLessThanOrEqual(6)
  })

  it('system tier: focused DOM input overrides a lagging OS idle clock once evaluated', async () => {
    const system = fakeSystem({ system: true, idleSeconds: 120, locked: false, suspended: false })
    const { channel, input, settle } = harness({ system })

    await settle()
    expect(channel.calls).toEqual([])

    input()
    await settle(300)
    expect(channel.calls).toEqual([expect.objectContaining({ basis: 'system', can_alert: true, sessions: ['s1'] })])
    expect(channel.calls[0].idle_seconds as number).toBeLessThan(1)
  })

  it('fires the 45s heartbeat despite 1ms IPC latency via the jitter guard', async () => {
    let seqNum = 0
    const system = {
      get: vi.fn(() => {
        const delay = seqNum === 0 ? 2 : 1
        // Age idle time with each 15s tick (no new input) so only the 45s heartbeat triggers.
        const idleSeconds = seqNum * 15

        return new Promise<PresenceSnapshot>(resolve =>
          setTimeout(
            () =>
              resolve({
                idleSeconds,
                locked: false,
                sampledAt: Date.now(),
                seq: ++seqNum,
                suspended: false,
                system: true
              }),
            delay
          )
        )
      }),
      onChange: () => () => undefined
    }
    const channel = fakeChannel()
    const reporter = createPresenceReporter({
      canAlert: () => true,
      focused: () => true,
      inputTarget: new EventTarget(),
      system,
      view: () => ({ channel, kind: 'session', sessionId: 's1' }),
      visible: () => true
    })

    // First report settles at t=2ms; the 30s tick sees no new input and stays quiet; the 45s ticker
    // fires at t=45_000ms and settles at t=45_001ms (44_999ms later < 45_000ms), firing via jitter guard.
    await vi.advanceTimersByTimeAsync(2)
    expect(channel.calls).toHaveLength(1)

    await vi.advanceTimersByTimeAsync(30_000)
    expect(channel.calls).toHaveLength(1)

    await vi.advanceTimersByTimeAsync(14_999)
    expect(channel.calls).toHaveLength(2)
    reporter.stop()
  })

  it('refreshes on fresh input while active when reportedInputAt is >= 30s old and idleSeconds dropped', async () => {
    const { channel, input, reporter, settle } = harness()

    // Input at t=0 -> report { idle_seconds: 0 } (reportedInputAt=0).
    input()
    await settle(0)
    // At t=45s, ticker sends { idle_seconds: 45 } (at=45s, reportedInputAt=0, idleSeconds=45).
    await settle(45_000)
    expect(channel.calls).toHaveLength(2)
    expect(channel.calls[1].idle_seconds).toBe(45)

    // At t=46s (only 1s after last.at, still active < 60s), user types again: reportedInputAt is
    // 46s old (>= 30s) and idleSeconds dropped from 45 to 0, so it reports immediately.
    await settle(1_000)
    input()
    await settle(0)
    expect(channel.calls).toHaveLength(3)
    expect(channel.calls[2].idle_seconds).toBe(0)
    reporter.stop()
  })

  it('page clock: refreshes at t=35s when the prior report at t=0 already had idle_seconds 0', async () => {
    const { channel, input, reporter, settle } = harness()

    input()
    await settle(0)
    expect(channel.calls).toEqual([{ basis: 'page', can_alert: true, idle_seconds: 0, sessions: ['s1'] }])

    await settle(35_000)
    expect(channel.calls).toHaveLength(1)

    input()
    await settle(0)
    expect(channel.calls).toHaveLength(2)
    expect(channel.calls[1].idle_seconds).toBe(0)
    reporter.stop()
  })

  it('system clock: refreshes at t=35s when the prior report had idle_seconds 0 and stops repeated IPC polls', async () => {
    const system = fakeSystem({ system: true, idleSeconds: 0, locked: false, suspended: false })
    const { channel, input, reporter, settle } = harness({ system })

    await settle(0)
    expect(channel.calls).toEqual([{ basis: 'system', can_alert: true, idle_seconds: 0, sessions: ['s1'] }])

    // Advance without input so OS idle ages past 30s without tripping the stale-input refresh.
    system.set({ idleSeconds: 15 })
    await settle(15_000)
    system.set({ idleSeconds: 30 })
    await settle(15_000)
    expect(channel.calls).toHaveLength(1)

    // Keydown at t=35s refreshes OS idle back to 0: must send a 2nd report after PRESENCE_WAKE_MS
    // (250ms, so reported idle_seconds is 0.25 rather than stalling on `idleSeconds < last.idleSeconds`).
    await settle(5_000)
    system.set({ idleSeconds: 0 })
    input()
    await settle(300)
    expect(channel.calls).toHaveLength(2)
    expect(channel.calls[1].idle_seconds).toBe(0.25)

    // Subsequent keydowns before the next 15s tick (t=45s) do not trigger repeated system.get() IPCs.
    const getsAfterRefresh = system.get.mock.calls.length

    for (let second = 0; second < 8; second += 1) {
      await settle(1_000)
      input()
      await settle(0)
    }

    expect(system.get.mock.calls.length).toBe(getsAfterRefresh)
    expect(channel.calls).toHaveLength(2)
    reporter.stop()
  })

  it('flush() emits synchronously with idle_seconds 0 when visible and focused, bypassing wake timer and async system.get', async () => {
    let resolveGet: (next: PresenceSnapshot) => void = () => undefined
    let seqNum = 0
    const system = {
      get: vi.fn(
        () =>
          new Promise<PresenceSnapshot>(resolve => {
            resolveGet = resolve
          })
      ),
      onChange: () => () => undefined
    }
    const channel = fakeChannel()
    const target = new EventTarget()
    const reporter = createPresenceReporter({
      canAlert: () => true,
      focused: () => true,
      inputTarget: target,
      system,
      view: () => ({ channel, kind: 'session', sessionId: 's1' }),
      visible: () => true
    })

    resolveGet({
      idleSeconds: 120,
      locked: false,
      sampledAt: Date.now(),
      seq: ++seqNum,
      suspended: false,
      system: true
    })
    await Promise.resolve()
    expect(channel.calls).toEqual([])

    const getsBefore = system.get.mock.calls.length
    // Synchronous call: no timers or awaits!
    reporter.flush()
    expect(channel.calls).toEqual([{ basis: 'system', can_alert: true, idle_seconds: 0, sessions: ['s1'] }])
    // Still triggers async reconciliation with main afterward.
    expect(system.get.mock.calls.length).toBe(getsBefore + 1)
    reporter.stop()
  })

  it('flush() does not fabricate idle_seconds 0 when unfocused or locked', async () => {
    const system = fakeSystem({ system: true, idleSeconds: 120, locked: false, suspended: false })
    const { channel, reporter, settle, view } = harness({ system, view: { focused: false } })

    await settle()
    reporter.flush()
    expect(channel.calls).toEqual([])

    view.focused = true
    system.push({ locked: true })
    await settle()
    const countAfterAway = channel.calls.length
    reporter.flush()
    expect(channel.calls).toHaveLength(countAfterAway)
    reporter.stop()
  })

  it('logs rate-limited warnings on rejected client.activity and retries with bounded backoff, skipping permanent codes', async () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined)
    const channel = fakeChannel()
    channel.request.mockRejectedValue(Object.assign(new Error('temporary outage'), { code: 4503 }))
    const system = fakeSystem({ system: true, idleSeconds: 1, locked: false, suspended: false })
    const { reporter, settle } = harness({ channel, system })

    await settle(0)
    // Initial send at t=0, retries at +2s, +6s, +14s (3 bounded retries before the 15s tick).
    await settle(14_999)
    expect(channel.request).toHaveBeenCalledTimes(4)
    expect(warn).toHaveBeenCalledTimes(1)
    reporter.stop()

    // Non-retryable RPC errors (4000, 4001, -32601) do not schedule backoff retries.
    for (const code of [4000, 4001, -32601]) {
      const permanent = fakeChannel()
      permanent.request.mockRejectedValue(Object.assign(new Error('bad request'), { code }))
      const perm = harness({
        channel: permanent,
        system: fakeSystem({ system: true, idleSeconds: 1, locked: false, suspended: false })
      })
      await perm.settle(14_999)
      expect(permanent.request).toHaveBeenCalledTimes(1)
      perm.reporter.stop()
    }

    warn.mockRestore()
  })

  it('resets only the channel whose socketIdentity changed without re-sending on an unchanged channel', async () => {
    const sockA1 = {}
    const sockB1 = {}
    const sockB2 = {}
    const a = { ...fakeChannel(), socketIdentity: sockA1 as object }
    const b = { ...fakeChannel(), socketIdentity: sockB1 as object }
    const system = fakeSystem({ system: true, idleSeconds: 1, locked: false, suspended: false })
    const reporter = createPresenceReporter({
      canAlert: () => true,
      focused: () => true,
      inputTarget: new EventTarget(),
      system,
      view: () => ({
        entries: [
          { channel: a, sessions: ['sa'] },
          { channel: b, sessions: ['sb'] }
        ],
        kind: 'sessions'
      }),
      visible: () => true
    })

    await vi.advanceTimersByTimeAsync(0)
    expect(a.calls).toHaveLength(1)
    expect(b.calls).toHaveLength(1)

    b.socketIdentity = sockB2
    reporter.refresh()
    await vi.advanceTimersByTimeAsync(0)
    expect(a.calls).toHaveLength(1)
    expect(b.calls).toHaveLength(2)
    reporter.stop()
  })

  it('system tier: input while the user is already active asks nothing extra', async () => {
    const system = fakeSystem({ system: true, idleSeconds: 3, locked: false, suspended: false })
    const { channel, input, settle } = harness({ system })

    await settle()
    const asked = system.get.mock.calls.length

    for (let tenth = 0; tenth < 50; tenth += 1) {
      input()
      await settle(100)
    }

    expect(system.get.mock.calls.length).toBe(asked)
    expect(channel.calls).toHaveLength(1)
  })

  it('sends away exactly once on lock, and again only after a later active report', async () => {
    const system = fakeSystem({ system: true, idleSeconds: 2, locked: false, suspended: false })
    const { channel, settle } = harness({ system })

    await settle()
    system.push({ locked: true })
    system.push({ suspended: true })
    await settle(120_000)

    const away = expect.objectContaining({ away: true, basis: 'system', sessions: [] })
    expect(channel.calls).toEqual([expect.objectContaining({ sessions: ['s1'] }), away])

    system.push({ idleSeconds: 1, locked: false, suspended: false })
    system.push({ suspended: true })
    expect(channel.calls).toEqual([
      expect.objectContaining({ sessions: ['s1'] }),
      away,
      expect.objectContaining({ sessions: ['s1'] }),
      away
    ])
  })

  it('reports at once when the session in view changes or can_alert flips', async () => {
    const system = fakeSystem({ system: true, idleSeconds: 1, locked: false, suspended: false })
    const { channel, reporter, settle, view } = harness({ system })

    await settle()
    view.sessionId = 's2'
    reporter.refresh()
    await settle()
    reporter.refresh()
    await settle()
    view.canAlert = false
    reporter.refresh()
    await settle()

    expect(channel.calls.map(call => [call.sessions, call.can_alert])).toEqual([
      [['s1'], true],
      [['s2'], true],
      [['s2'], false]
    ])
  })

  it('swallows a refused report', async () => {
    const channel = fakeChannel()
    channel.request.mockRejectedValue(new Error('invalid params for client.activity'))
    const system = fakeSystem({ system: true, idleSeconds: 1, locked: false, suspended: false })
    const { settle } = harness({ channel, system })

    await settle(60_000)

    expect(channel.request).toHaveBeenCalled()
  })
})

/** A connection whose every `client.activity` answer the test settles by hand. */
function heldChannel() {
  const pending: { params: Record<string, unknown>; reject: (error: Error) => void; resolve: () => void }[] = []

  const channel = {
    ...fakeChannel(),
    request: vi.fn(
      (_method: string, params: Record<string, unknown>) =>
        new Promise<never>((resolve, reject) => pending.push({ params, reject, resolve: () => resolve({} as never) }))
    )
  }

  return { channel, pending, sent: () => pending.map(call => call.params) }
}

describe('a report counts as told only once the connection accepted it', () => {
  it('a rejected withdrawal keeps the old claim and is sent again on the next evaluation', async () => {
    const { channel, pending, sent } = heldChannel()
    const system = fakeSystem({ system: true, idleSeconds: 1, locked: false, suspended: false })
    const { reporter, settle, view } = harness({ channel: channel as never, system })

    await settle()
    pending[0].resolve()
    view.sessionId = null
    reporter.refresh()
    await settle()
    pending[1].reject(new Error('timed out'))
    await settle()
    reporter.refresh()
    await settle()
    pending[2]?.resolve()
    await settle()
    reporter.refresh()
    await settle()

    expect(sent().map(call => call.sessions)).toEqual([['s1'], [], []])
  })

  it('a rejected away is sent again while the screen stays locked', async () => {
    const { channel, pending, sent } = heldChannel()
    const system = fakeSystem({ system: true, idleSeconds: 1, locked: false, suspended: false })
    const { reporter, settle } = harness({ channel: channel as never, system })

    await settle()
    pending[0].resolve()
    system.push({ locked: true })
    await settle()
    pending[1].reject(new Error('timed out'))
    await settle()
    reporter.refresh()
    await settle()
    pending[2]?.resolve()
    await settle()
    reporter.refresh()
    await settle()

    expect(sent().map(call => [call.sessions, call.away])).toEqual([
      [['s1'], undefined],
      [[], true],
      [[], true]
    ])
  })

  it('overlapping failures fall back to the last statement the connection accepted', async () => {
    const { channel, pending, sent } = heldChannel()
    const system = fakeSystem({ system: true, idleSeconds: 1, locked: false, suspended: false })
    const { reporter, settle, view } = harness({ channel: channel as never, system })

    // A: a claim for s1, accepted.
    await settle()
    pending[0].resolve()
    // B: a withdrawal, still in flight.
    view.sessionId = null
    reporter.refresh()
    await settle()
    // C: the claim again, also in flight.
    view.sessionId = 's1'
    reporter.refresh()
    await settle()
    // Both fail: the connection still holds A's claim.
    pending[1].reject(new Error('timed out'))
    await settle()
    pending[2].reject(new Error('timed out'))
    await settle()
    view.sessionId = null
    reporter.refresh()
    await settle()

    expect(sent().map(call => call.sessions)).toEqual([['s1'], [], ['s1'], []])
  })

  it('an older report rejected after a newer one was accepted changes nothing', async () => {
    const { channel, pending, sent } = heldChannel()
    const system = fakeSystem({ system: true, idleSeconds: 1, locked: false, suspended: false })
    const { reporter, settle, view } = harness({ channel: channel as never, system })

    await settle()
    view.sessionId = 's2'
    reporter.refresh()
    await settle()
    pending[1].resolve()
    pending[0].reject(new Error('timed out'))
    await settle()
    reporter.refresh()
    await settle()

    expect(sent().map(call => call.sessions)).toEqual([['s1'], ['s2']])
  })
})

describe("main's answer about OS notifications", () => {
  afterEach(() => {
    delete (window as { hermesDesktop?: unknown }).hermesDesktop
    window.location.hash = ''
    $gateway.set(null)
    $activeSessionId.set(null)
    $selectedStoredSessionId.set(null)
    $sessionStates.set({})
    setNativeNotifyKind('turnDone', true)
  })

  /** A background Desktop window on a chat, with "Response ready" on; main answers when told to. */
  function backgroundWindow() {
    let answer: (supported: boolean) => void = () => undefined
    const reply = new Promise<boolean>(resolve => (answer = resolve))
    const notifySupported = vi.fn(() => reply)
    window.hermesDesktop = { notify: vi.fn(async () => true), notifySupported } as never
    vi.spyOn(document, 'hasFocus').mockReturnValue(false)
    setNativeNotifyKind('turnDone', true)
    const channel = fakeChannel()
    $gateway.set(channel as never)
    window.location.hash = '#/stored-1'
    $selectedStoredSessionId.set('stored-1')
    $activeSessionId.set('s1')
    $sessionStates.set({ s1: createClientSessionState('stored-1') })

    return { answer, channel, notifySupported, reply }
  }

  it('claims nothing it cannot show until main answers, then reports the answer at once', async () => {
    const { answer, channel, reply } = backgroundWindow()
    const stop = startPresenceReporter()

    document.dispatchEvent(new Event('pointerdown'))
    await vi.advanceTimersByTimeAsync(0)
    expect(channel.calls.map(call => call.can_alert)).toEqual([false])

    // No tick and no input: the answer alone re-reads presence.
    answer(true)
    await reply
    await vi.advanceTimersByTimeAsync(0)
    stop()

    expect(channel.calls.map(call => call.can_alert)).toEqual([false, true])
  })

  it('asks main once per window, however often presence is read', async () => {
    const { answer, notifySupported, reply } = backgroundWindow()
    const stop = startPresenceReporter()

    for (const type of ['pointerdown', 'keydown', 'visibilitychange']) {
      document.dispatchEvent(new Event(type))
      await vi.advanceTimersByTimeAsync(0)
    }

    answer(true)
    await reply
    window.dispatchEvent(new Event('blur'))
    await vi.advanceTimersByTimeAsync(20_000)
    stop()

    expect(notifySupported).toHaveBeenCalledTimes(1)
  })
})

describe('can_alert from this window', () => {
  const cases = [
    // [host, focused, turn-done notification on, browser permission, can_alert]
    ['desktop', true, false, 'default', true],
    ['desktop', false, true, 'default', true],
    ['desktop', false, false, 'default', false],
    ['webapp', true, false, 'denied', true],
    ['webapp', false, true, 'granted', true],
    ['webapp', false, true, 'denied', false],
    ['webapp', false, false, 'granted', false]
  ] as const

  afterEach(() => {
    delete (window as { hermesDesktop?: unknown }).hermesDesktop
    delete document.documentElement.dataset.hermesDesktopHost
    vi.unstubAllGlobals()
    window.location.hash = ''
    $gateway.set(null)
    $activeSessionId.set(null)
    $selectedStoredSessionId.set(null)
    $sessionStates.set({})
    setNativeNotifyEnabled(true)
    setNativeNotifyKind('turnDone', true)
    __resetTrackedDesktopChatSessionsForTests()
  })

  it.each(cases)(
    '%s, focused %s, turn-done %s, permission %s -> %s',
    async (host, focused, turnDone, permission, expected) => {
      if (host === 'webapp') {
        document.documentElement.dataset.hermesDesktopHost = 'browser'
        // The live permission the browser bridge checks, not only the cached store.
        vi.stubGlobal('isSecureContext', true)
        vi.stubGlobal('Notification', { permission })
      }

      vi.spyOn(document, 'hasFocus').mockReturnValue(focused)
      setNativeNotifyKind('turnDone', turnDone)
      $browserNotificationPermission.set(permission)
      expect($nativeNotifyPrefs.get().kinds.turnDone).toBe(turnDone)

      const channel = fakeChannel()
      $gateway.set(channel as never)
      window.location.hash = '#/stored-1'
      $selectedStoredSessionId.set('stored-1')
      $activeSessionId.set('s1')
      $sessionStates.set({ s1: createClientSessionState('stored-1') })
      // The host can show notifications (Desktop: main says so; a browser asks its permission).
      const supported = Promise.resolve(true)
      window.hermesDesktop = { notify: vi.fn(async () => true), notifySupported: () => supported } as never
      const stop = startPresenceReporter()
      await supported

      document.dispatchEvent(new Event('pointerdown'))
      await vi.advanceTimersByTimeAsync(0)
      stop()

      expect(channel.calls).toEqual([{ basis: 'page', can_alert: expected, idle_seconds: 0, sessions: ['s1'] }])
    }
  )

  it.each(cases)(
    'non-chat view (Settings): %s, focused %s, turn-done %s, permission %s -> %s',
    async (host, focused, turnDone, permission, expected) => {
      if (host === 'webapp') {
        document.documentElement.dataset.hermesDesktopHost = 'browser'
        vi.stubGlobal('isSecureContext', true)
        vi.stubGlobal('Notification', { permission })
      }

      vi.spyOn(document, 'hasFocus').mockReturnValue(focused)
      setNativeNotifyKind('turnDone', turnDone)
      $browserNotificationPermission.set(permission)

      const channel = fakeChannel()
      $gateway.set(channel as never)
      window.location.hash = '#/settings/notifications'
      const supported = Promise.resolve(true)
      window.hermesDesktop = { notify: vi.fn(async () => true), notifySupported: () => supported } as never
      const stop = startPresenceReporter()
      await supported

      document.dispatchEvent(new Event('pointerdown'))
      await vi.advanceTimersByTimeAsync(0)
      stop()

      expect(channel.calls).toEqual([{ basis: 'page', can_alert: expected, idle_seconds: 0, sessions: [] }])
    }
  )
})
