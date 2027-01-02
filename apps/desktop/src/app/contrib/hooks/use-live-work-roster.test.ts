// @vitest-environment jsdom
import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { HermesGateway } from '@/hermes'
import { $backgroundStatusBySession, reconcileBackgroundProcesses } from '@/store/composer-status'
import { $durableStatusItemsByStoredSession } from '@/store/composer-status-durable'
import { clearDurableStatusState } from '@/store/durable-status-holds'
import type * as GatewayStore from '@/store/gateway'
import { $changeEventsAvailable, notifySessionsChanged, resetLiveSync } from '@/store/live-sync'
import { $liveWorkRoster, $liveWorkRosterRoutes } from '@/store/live-work-roster'
import { $onBattery, BATTERY_POLL_MULTIPLIER } from '@/store/power'
import type * as SessionStore from '@/store/session'
import { $delegatingSessionIds, $sessionDotStateById } from '@/store/session-dot-state'
import type * as RequestRouter from '@/store/session-request-router'
import type * as SessionStates from '@/store/session-states'
import { $sessionSubagentSummaryById } from '@/store/session-subagent-summary'

import {
  ROSTER_IDLE_BACKSTOP_MS,
  ROSTER_SESSIONS_CHANGE_COALESCE_MS,
  useLiveWorkRoster
} from './use-live-work-roster'

const h = vi.hoisted(() => ({
  owners: new Map<string, unknown>(),
  open: new Set<string>(),
  request: vi.fn(),
  rows: [] as { id: string }[]
}))

// Route identity as gateway.ts derives it: the launch profile in any spelling
// rides the window primary; anything else is its own scope, open or cold.
vi.mock('@/store/gateway', async importOriginal => ({
  ...(await importOriginal<typeof GatewayStore>()),
  activeGatewayProfileKey: () => 'default',
  gatewayRouteState: (connectionId: null | string, profile: string) => {
    const key = (profile || 'default') === 'default' ? 'primary:default' : `${connectionId ?? ''}::${profile}`

    return { key, open: key === 'primary:default' || h.open.has(key) }
  },
  isActivePrimary: () => true
}))

vi.mock('@/store/session', async importOriginal => ({
  ...(await importOriginal<typeof SessionStore>()),
  ownerLookupSessionRows: () => h.rows
}))

vi.mock('@/store/session-states', async importOriginal => ({
  ...(await importOriginal<typeof SessionStates>()),
  knownOwnerForSession: (id: string) => h.owners.get(id)
}))

vi.mock('@/store/session-request-router', async importOriginal => ({
  ...(await importOriginal<typeof RequestRouter>()),
  requestForSessionProfile: (
    owner: unknown,
    _ambient: unknown,
    _method: string,
    _params: unknown,
    timeoutMs?: number
  ) => h.request(owner, timeoutMs)
}))

const { $gateway } = await import('@/store/gateway')
const { $gatewayState, $sessions } = await import('@/store/session')
const { $primaryGatewayRoute } = await import('@/store/gateway-primary-route')

const ownerOf = (call: unknown[]) => JSON.stringify(call[0] ?? 'ambient')
const callsFor = (owner: unknown) => h.request.mock.calls.filter(c => ownerOf(c) === JSON.stringify(owner)).length

async function tick(ms = 10_000) {
  await act(async () => {
    await vi.advanceTimersByTimeAsync(ms)
  })
}

beforeEach(() => {
  vi.useFakeTimers()
  h.owners.clear()
  h.open.clear()
  h.rows = []
  h.request.mockReset()
  h.request.mockResolvedValue({ sessions: [] })
  $gateway.set({ request: vi.fn() } as unknown as HermesGateway)
  $gatewayState.set('open')
  $changeEventsAvailable.set(false)
  $onBattery.set(false)
  resetLiveSync()
  $liveWorkRoster.set({})
  $liveWorkRosterRoutes.set({})
  $sessions.set([])
  vi.spyOn(document, 'visibilityState', 'get').mockReturnValue('visible')
  vi.spyOn(document, 'hasFocus').mockReturnValue(true)
})

afterEach(() => {
  cleanup()
  $backgroundStatusBySession.set({})
  clearDurableStatusState()
  vi.useRealTimers()
  vi.restoreAllMocks()
  $changeEventsAvailable.set(false)
  $onBattery.set(false)
  resetLiveSync()
  $gateway.set(null)
  $liveWorkRoster.set({})
  $liveWorkRosterRoutes.set({})
  $sessions.set([])
})

function withRows(owners: Record<string, unknown>) {
  h.rows = Object.keys(owners).map(id => ({ id }))
  Object.entries(owners).forEach(([id, owner]) => h.owners.set(id, owner))
}

describe('useLiveWorkRoster', () => {
  it('asks the launch profile once a tick however many spellings its rows carry', async () => {
    withRows({ a: 'default', b: { connectionId: 'local', profile: 'default' } })
    renderHook(() => useLiveWorkRoster())
    await tick(0)

    expect(h.request).toHaveBeenCalledTimes(1)
    await tick()
    expect(h.request).toHaveBeenCalledTimes(2)
  })

  it('gives an owner whose rows load after the connect its first read on the next tick', async () => {
    renderHook(() => useLiveWorkRoster())
    await tick(0)
    withRows({ late: 'late' })
    await tick()
    await tick()

    expect(callsFor('late')).toBe(1)
  })

  it('interval ticks skip a cold idle owner and re-dial a cold busy one once a minute', async () => {
    withRows({ idle: 'idle', busy: 'busy' })
    h.request.mockImplementation(async (owner: unknown) =>
      owner === 'busy' ? { sessions: [{ session_id: 'busy', subagents: 1 }] } : { sessions: [] }
    )
    renderHook(() => useLiveWorkRoster())
    await tick(0)
    await tick(50_000)
    expect(callsFor('busy')).toBe(1)
    await tick(10_000)
    expect(callsFor('busy')).toBe(2)
    await tick(60_000)

    expect(callsFor('idle')).toBe(1)
    expect(callsFor('busy')).toBe(3)
  })

  it('a hung source never freezes the others: they keep publishing and clear when work ends', async () => {
    withRows({ hung: 'hung', live: 'live' })
    h.open.add('::hung').add('::live')
    let running = true
    h.request.mockImplementation((owner: unknown) => {
      if (owner === 'hung') {
        return new Promise(() => undefined)
      }

      return Promise.resolve({ sessions: owner === 'live' && running ? [{ session_id: 'job', background: 1 }] : [] })
    })
    renderHook(() => useLiveWorkRoster())
    await tick(0)
    expect($liveWorkRoster.get()['::live']?.sessions.job?.background).toBe(1)

    running = false
    await tick()
    expect($liveWorkRoster.get()['::live']?.sessions).toEqual({})
    // The hung read is never stacked, and it rides a one-tick timeout.
    expect(callsFor('hung')).toBe(1)
    expect(h.request.mock.calls.find(c => c[0] === 'hung')?.[1]).toBe(10_000)
  })

  it('window focus respects an active backoff and coalesces bursts', async () => {
    withRows({ flaky: 'flaky' })
    h.request.mockImplementation(async (owner: unknown) => {
      if (owner === 'flaky') {
        throw new Error('socket closed')
      }

      return { sessions: [] }
    })
    renderHook(() => useLiveWorkRoster())
    await tick(0)
    await tick(5_000)

    act(() => {
      window.dispatchEvent(new Event('focus'))
    })
    await tick(0)
    expect(callsFor('flaky')).toBe(1)
    expect(callsFor('ambient')).toBe(2)

    await tick(1_000)
    act(() => {
      window.dispatchEvent(new Event('focus'))
      window.dispatchEvent(new Event('focus'))
    })
    await tick(0)
    expect(callsFor('ambient')).toBe(2)
  })

  it('keeps retrying a source through transient failures until it recovers', async () => {
    withRows({ flaky: 'flaky' })
    h.open.add('::flaky')
    let failures = 4
    h.request.mockImplementation(async (owner: unknown) => {
      if (owner === 'flaky' && failures-- > 0) {
        throw new Error('socket closed')
      }

      return { sessions: owner === 'flaky' ? [{ session_id: 's', subagents: 1 }] : [] }
    })
    renderHook(() => useLiveWorkRoster())
    await tick(0)
    // Backoff 20 s, 40 s, 80 s, 160 s: five reads in five minutes, not thirty.
    await tick(5 * 60_000)

    expect(callsFor('flaky')).toBe(5)
    expect($liveWorkRoster.get()['::flaky']?.sessions.s?.subagents).toBe(1)
    await tick()
    expect(callsFor('flaky')).toBe(6)
  })

  it.each([
    ['transient failure', new Error('socket closed'), 20_000],
    ['missing method', Object.assign(new Error('method not found'), { code: -32601 }), 300_000]
  ] as const)('keeps background work visible through a %s until a successful idle read', async (_, error, delay) => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {})
    withRows({ job: 'default' })
    h.request.mockResolvedValueOnce({ sessions: [{ session_id: 'job', background: 1 }] }).mockRejectedValueOnce(error)
    renderHook(() => useLiveWorkRoster())
    await tick(0)
    expect($sessionDotStateById.get().job).toBe('background')
    await tick()
    await tick(delay - 10_000)
    expect(h.request).toHaveBeenCalledTimes(2)
    expect($sessionDotStateById.get().job).toBe('background')
    expect(warn).toHaveBeenCalledTimes(1)
    await tick()
    expect(h.request).toHaveBeenCalledTimes(3)
    expect($sessionDotStateById.get().job).not.toBe('background')
  })

  it('tells the other windows that work ended after this window lost the focus', async () => {
    withRows({ job: 'default' })
    renderHook(() => useLiveWorkRoster())
    await tick(0)
    reconcileBackgroundProcesses('job', [{ command: 'sleep', session_id: 'p1', status: 'running' }])
    vi.spyOn(document, 'hasFocus').mockReturnValue(false)
    window.dispatchEvent(new Event('blur'))
    const heard = vi.fn()
    const peer = new BroadcastChannel('hermes:peer-windows')
    peer.addEventListener('message', ({ data }) => heard(data))
    reconcileBackgroundProcesses('job', [{ command: 'sleep', exit_code: 0, session_id: 'p1', status: 'exited' }])

    await vi.waitFor(() => expect(heard).toHaveBeenLastCalledWith({ ids: ['job'], kind: 'live-work' }))
    expect($sessionDotStateById.get().job).not.toBe('background')
    peer.close()
  })

  it('a retained read never relights a process the event feed has since seen finish', async () => {
    vi.spyOn(console, 'warn').mockImplementation(() => {})
    withRows({ job: 'default' })
    h.request
      .mockResolvedValueOnce({ sessions: [{ session_id: 'job', background: 1 }] })
      .mockRejectedValue(new Error('socket closed'))
    renderHook(() => useLiveWorkRoster())
    await tick(0)
    await tick()
    reconcileBackgroundProcesses('job', [{ command: 'sleep', session_id: 'p1', status: 'running' }])
    expect($sessionDotStateById.get().job).toBe('background')

    await tick(1_000)
    reconcileBackgroundProcesses('job', [{ command: 'sleep', exit_code: 0, session_id: 'p1', status: 'exited' }])
    expect($sessionDotStateById.get().job).not.toBe('background')
    // The finished row clears itself, leaving only the old roster read.
    await tick(5_000)
    expect($sessionDotStateById.get().job).not.toBe('background')
    expect($durableStatusItemsByStoredSession.get().job).toBeUndefined()

    // A newer read still wins over the finish.
    h.request.mockReset()
    h.request.mockResolvedValue({ sessions: [{ session_id: 'job', background: 1 }] })
    await tick(20_000)
    expect($sessionDotStateById.get().job).toBe('background')
  })

  it('a read from a superseded connection never prunes buckets the new one published', async () => {
    withRows({ x: 'x' })
    let finishOld: (value: unknown) => void = () => undefined
    h.request.mockImplementation((owner: unknown) =>
      owner === 'x' ? new Promise(resolve => (finishOld = resolve)) : Promise.resolve({ sessions: [] })
    )
    renderHook(() => useLiveWorkRoster())
    await tick(0)

    act(() => $gatewayState.set('closed'))
    withRows({ y: 'y' })
    h.rows = [{ id: 'y' }]
    h.request.mockImplementation(async (owner: unknown) =>
      owner === 'y' ? { sessions: [{ session_id: 'live', subagents: 1 }] } : { sessions: [] }
    )
    act(() => $gatewayState.set('open'))
    await tick(0)
    expect($liveWorkRoster.get()['::y']).toBeDefined()

    await act(async () => finishOld({ sessions: [] }))
    expect($liveWorkRoster.get()['::y']).toBeDefined()
  })

  it('starts over when the primary re-homes to another connection while the socket state stays open', async () => {
    act(() => $primaryGatewayRoute.set({ connectionId: 'old-host', mode: 'remote' }))
    h.request.mockRejectedValueOnce(Object.assign(new Error('method not found'), { code: -32601 }))
    renderHook(() => useLiveWorkRoster())
    await tick(0)
    expect(callsFor('ambient')).toBe(1)

    h.request.mockResolvedValue({ sessions: [{ session_id: 'new-host-row', subagents: 1 }] })
    act(() => $primaryGatewayRoute.set({ connectionId: 'new-host', mode: 'remote' }))
    await tick(0)

    expect(callsFor('ambient')).toBe(2)
    expect($liveWorkRoster.get()['primary:default']?.sessions['new-host-row']?.subagents).toBe(1)
  })

  it('never displays source B tasks on source A row when B replies first and A stays pending', async () => {
    withRows({ shared: 'botA', otherB: 'botB' })
    h.open.add('::botA')
    h.open.add('::botB')
    h.request.mockImplementation((owner: unknown) => {
      if (owner === 'botA') {
        return new Promise(() => undefined)
      }

      if (owner === 'botB') {
        return Promise.resolve({
          sessions: [
            {
              background: 0,
              session_id: 'shared',
              subagents: 1,
              tasks: [{ goal: 'Bot B colliding task', started_at: 10, status: 'running', subagent_id: 'b1' }]
            }
          ]
        })
      }

      return Promise.resolve({ sessions: [] })
    })

    renderHook(() => useLiveWorkRoster())
    await tick(0)

    expect($sessionSubagentSummaryById.get().shared).toBeUndefined()
    expect($delegatingSessionIds.get()).not.toContain('shared')
  })

  it('backs off idle open sources to ROSTER_IDLE_BACKSTOP_MS when change_events is active (6 agents: 12 calls in 5 min)', async () => {
    $changeEventsAvailable.set(true)
    const agents = ['default', 'a1', 'a2', 'a3', 'a4', 'a5']
    withRows(Object.fromEntries(agents.map((name, i) => [`s-${i}`, name])))
    agents.slice(1).forEach(name => h.open.add(`::${name}`))

    renderHook(() => useLiveWorkRoster())
    await tick(0)
    expect(h.request).toHaveBeenCalledTimes(6)
    h.request.mockClear()

    // 5 idle minutes -> 2 backstop rounds (at 120s and 240s) * 6 agents = 12 (not 180).
    await tick(5 * 60_000)
    expect(h.request).toHaveBeenCalledTimes(6 * Math.floor((5 * 60_000) / ROSTER_IDLE_BACKSTOP_MS))
  })

  it('probes only the affected idle profile on scoped sessions.changed and keeps busy sources at 10s', async () => {
    $changeEventsAvailable.set(true)
    $primaryGatewayRoute.set({ connectionId: 'local', mode: 'local' })
    withRows({ s0: 'default', s1: 'bot1', s2: 'bot2' })
    h.open.add('::bot1')
    h.open.add('::bot2')
    let bot1Busy = false
    h.request.mockImplementation(async (owner: unknown) =>
      owner === 'bot1' && bot1Busy ? { sessions: [{ session_id: 's1', subagents: 2 }] } : { sessions: [] }
    )

    renderHook(() => useLiveWorkRoster())
    await tick(0)
    await tick(10_000)
    h.request.mockClear()

    // A subagent starts on bot1 -> scoped sessions.changed probes ONLY bot1 within coalesce window.
    bot1Busy = true
    act(() => {
      notifySessionsChanged({ profiles: ['bot1'] }, { connectionId: 'other-host' })
    })
    await tick(ROSTER_SESSIONS_CHANGE_COALESCE_MS)
    expect(h.request).toHaveBeenCalledTimes(0)

    act(() => {
      notifySessionsChanged({ profiles: ['bot1'] }, { connectionId: 'local' })
    })
    await tick(ROSTER_SESSIONS_CHANGE_COALESCE_MS)
    expect(callsFor('bot1')).toBe(1)
    expect(callsFor('default')).toBe(0)
    expect(callsFor('bot2')).toBe(0)

    // Over the next 60s, busy bot1 stays on the 10s cadence (skipping the first tick < 10s after probe) while idle siblings stay quiet.
    h.request.mockClear()
    await tick(60_000)
    expect(callsFor('bot1')).toBeGreaterThanOrEqual(5)
    expect(callsFor('bot1')).toBeLessThanOrEqual(6)
    expect(callsFor('default')).toBe(0)
    expect(callsFor('bot2')).toBe(0)
  })

  it('pauses polling while unfocused, catches up on focus, and stretches idle backstop on battery', async () => {
    $changeEventsAvailable.set(true)
    $onBattery.set(true)
    withRows({ s0: 'default' })
    renderHook(() => useLiveWorkRoster())
    await tick(0)
    h.request.mockClear()

    // On battery, 1x ROSTER_IDLE_BACKSTOP_MS is not yet due (requires BATTERY_POLL_MULTIPLIER).
    await tick(ROSTER_IDLE_BACKSTOP_MS)
    expect(h.request).toHaveBeenCalledTimes(0)
    await tick(ROSTER_IDLE_BACKSTOP_MS * (BATTERY_POLL_MULTIPLIER - 1))
    expect(h.request).toHaveBeenCalledTimes(1)

    // Blur stops polling even across multiple backstop intervals.
    h.request.mockClear()
    vi.spyOn(document, 'hasFocus').mockReturnValue(false)
    act(() => {
      window.dispatchEvent(new Event('blur'))
    })
    await tick(ROSTER_IDLE_BACKSTOP_MS * BATTERY_POLL_MULTIPLIER * 2)
    expect(h.request).toHaveBeenCalledTimes(0)

    // Focus catches up immediately.
    vi.spyOn(document, 'hasFocus').mockReturnValue(true)
    act(() => {
      window.dispatchEvent(new Event('focus'))
    })
    await tick(0)
    expect(h.request).toHaveBeenCalledTimes(1)

    // Power resume refreshes immediately even inside the 5 s focus cooldown.
    let wake: (() => void) | undefined
    const prevDesktop = window.hermesDesktop
    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      value: { onPowerResume: (cb: () => void) => ((wake = cb), () => (wake = undefined)) }
    })
    try {
      cleanup()
      h.request.mockClear()
      renderHook(() => useLiveWorkRoster())
      await tick(0)
      h.request.mockClear()
      await tick(500)
      act(() => wake?.())
      await tick(0)
      expect(h.request).toHaveBeenCalledTimes(1)
    } finally {
      Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: prevDesktop })
    }
  })
})
