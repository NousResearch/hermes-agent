// @vitest-environment jsdom
import type * as HermesSdk from '@hermes/plugin-sdk'
import { queryClient } from '@hermes/plugin-sdk'
import { QueryClient, QueryObserver } from '@tanstack/react-query'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const { eventHandlers, hostMock } = vi.hoisted(() => {
  const eventHandlers = new Map<string, Set<(payload?: unknown) => void>>()

  return {
    eventHandlers,
    hostMock: {
      agents: vi.fn(),
      onEvent: vi.fn((name: string, fn: (payload?: unknown) => void) => {
        const set = eventHandlers.get(name) ?? new Set()
        set.add(fn)
        eventHandlers.set(name, set)

        return () => {
          set.delete(fn)
        }
      }),
      profileRoutes: undefined as unknown,
      request: vi.fn(),
      requestProfile: vi.fn(),
      setWorkspaceOwnerLabel: vi.fn(),
      state: {} as Record<string, unknown>
    }
  }
})

vi.mock('@hermes/plugin-sdk', async importOriginal => {
  const sdk = await importOriginal<typeof HermesSdk>()
  hostMock.state = {
    ...sdk.host.state,
    connectionId: sdk.atom<string | null>('local'),
    gateway: sdk.atom('open'),
    gatewayProfile: sdk.atom('default')
  }

  return {
    ...sdk,
    host: { ...sdk.host, ...hostMock }
  }
})

vi.mock('./profile-ops', () => ({ mergeServerMeta: vi.fn(), pullServerAvatars: vi.fn() }))
vi.mock('./soul', () => ({ backfillMessagingProtocol: vi.fn() }))
vi.mock('./roster-actions', () => ({ trackInboundActivity: vi.fn() }))

import {
  $lastRoster,
  ROSTER_ERROR_BACKOFF_MAX_MS,
  ROSTER_POLL_BACKSTOP_MS,
  ROSTER_POLL_VISIBLE_MS,
  ROSTER_SESSION_CHANGE_DEBOUNCE_MS,
  ROSTER_SESSION_CHANGE_GAP_MS,
  ROSTER_STALE_MS,
  rosterQueryOptions
} from './data'
import { startRosterPublisher } from './roster-publisher'

function emit(name: string, payload?: unknown) {
  for (const fn of eventHandlers.get(name) ?? []) {
    fn(payload)
  }
}

let stop = () => {}

beforeEach(() => {
  vi.useFakeTimers()
  vi.setSystemTime(100_000)
  vi.spyOn(document, 'visibilityState', 'get').mockReturnValue('visible')
  vi.spyOn(document, 'hasFocus').mockReturnValue(true)
  eventHandlers.clear()
  hostMock.request.mockReset().mockResolvedValue({ profiles: [{ name: 'default' }] })
  hostMock.agents.mockReset().mockResolvedValue({ agents: [], sources: [] })
  queryClient.clear()
  $lastRoster.set([])
})

afterEach(() => {
  stop()
  stop = () => {}
  queryClient.clear()
  $lastRoster.set([])
  vi.useRealTimers()
  vi.restoreAllMocks()
})

describe('roster polling cadence and event/focus freshness', () => {
  it('polls on the slow backstop while idle (2 calls in 5 min, not 60) and pauses when unfocused', async () => {
    stop = startRosterPublisher()
    await vi.advanceTimersByTimeAsync(0)
    expect(hostMock.request).toHaveBeenCalledTimes(1)

    // 5 quiet minutes while viewed: 2 backstop polls at 120s and 240s.
    await vi.advanceTimersByTimeAsync(5 * 60_000)
    expect(hostMock.request).toHaveBeenCalledTimes(1 + Math.floor((5 * 60_000) / ROSTER_POLL_BACKSTOP_MS))

    // Blur window -> zero polls during another 5 minutes.
    vi.spyOn(document, 'hasFocus').mockReturnValue(false)
    window.dispatchEvent(new Event('blur'))
    const callsBeforeBlur = hostMock.request.mock.calls.length
    await vi.advanceTimersByTimeAsync(5 * 60_000)
    expect(hostMock.request).toHaveBeenCalledTimes(callsBeforeBlur)

    // Return after staleTime -> immediate single catch-up read.
    vi.spyOn(document, 'hasFocus').mockReturnValue(true)
    window.dispatchEvent(new Event('focus'))
    await vi.advanceTimersByTimeAsync(0)
    expect(hostMock.request).toHaveBeenCalledTimes(callsBeforeBlur + 1)
  })

  it('refreshes promptly on the first sessions.changed and coalesces bursts to ROSTER_SESSION_CHANGE_GAP_MS', async () => {
    stop = startRosterPublisher()
    await vi.advanceTimersByTimeAsync(0)
    expect(hostMock.request).toHaveBeenCalledTimes(1)

    // First sessions.changed fires after debounce.
    emit('sessions.changed')
    await vi.advanceTimersByTimeAsync(ROSTER_SESSION_CHANGE_DEBOUNCE_MS)
    expect(hostMock.request).toHaveBeenCalledTimes(2)

    // A burst of events over the next 8s collapses into a single trailing read at the 10s gap.
    for (let i = 0; i < 4; i++) {
      await vi.advanceTimersByTimeAsync(2_000)
      emit('sessions.changed')
    }
    expect(hostMock.request).toHaveBeenCalledTimes(2)

    await vi.advanceTimersByTimeAsync(ROSTER_SESSION_CHANGE_GAP_MS - 8_000)
    expect(hostMock.request).toHaveBeenCalledTimes(3)
  })

  it('defers sessions.changed while unfocused and catches up on return even inside staleTime', async () => {
    stop = startRosterPublisher()
    await vi.advanceTimersByTimeAsync(0)
    expect(hostMock.request).toHaveBeenCalledTimes(1)

    vi.spyOn(document, 'hasFocus').mockReturnValue(false)
    window.dispatchEvent(new Event('blur'))
    emit('sessions.changed')
    await vi.advanceTimersByTimeAsync(ROSTER_STALE_MS / 2)
    expect(hostMock.request).toHaveBeenCalledTimes(1)

    vi.spyOn(document, 'hasFocus').mockReturnValue(true)
    window.dispatchEvent(new Event('focus'))
    await vi.advanceTimersByTimeAsync(0)
    expect(hostMock.request).toHaveBeenCalledTimes(2)
  })

  it('backs off to separate visible and publisher caps, resets after success, and honors pollMs: false', () => {
    const passive = rosterQueryOptions('local', { pollMs: false })
    expect(passive.refetchInterval).toBe(false)

    const active = rosterQueryOptions('local')
    const interval = active.refetchInterval as (query: {
      state: { errorUpdateCount: number; status: string }
    }) => number
    const query = { state: { errorUpdateCount: 0, status: 'success' } }
    expect(interval(query)).toBe(ROSTER_POLL_VISIBLE_MS)
    query.state = { errorUpdateCount: 1, status: 'error' }
    expect(interval(query)).toBe(ROSTER_POLL_VISIBLE_MS)
    query.state = { errorUpdateCount: 2, status: 'error' }
    expect(interval(query)).toBe(ROSTER_POLL_VISIBLE_MS * 2)
    query.state = { errorUpdateCount: 5, status: 'error' }
    expect(interval(query)).toBe(60_000)

    // A successful refresh resets consecutive-failure backoff even though errorUpdateCount stays 5.
    query.state = { errorUpdateCount: 5, status: 'success' }
    expect(interval(query)).toBe(ROSTER_POLL_VISIBLE_MS)
    query.state = { errorUpdateCount: 6, status: 'error' }
    expect(interval(query)).toBe(ROSTER_POLL_VISIBLE_MS)

    const backstop = rosterQueryOptions('local', { pollMs: ROSTER_POLL_BACKSTOP_MS }).refetchInterval as typeof interval
    const bgQuery = { state: { errorUpdateCount: 5, status: 'error' } }
    expect(backstop(bgQuery)).toBe(ROSTER_ERROR_BACKOFF_MAX_MS)
    bgQuery.state = { errorUpdateCount: 5, status: 'success' }
    expect(backstop(bgQuery)).toBe(ROSTER_POLL_BACKSTOP_MS)
    bgQuery.state = { errorUpdateCount: 6, status: 'error' }
    expect(backstop(bgQuery)).toBe(ROSTER_POLL_BACKSTOP_MS)
  })

  it.each([
    { pollMs: ROSTER_POLL_VISIBLE_MS, gaps: [33_000, 63_000, 63_000] },
    { pollMs: 5_000, gaps: [8_000, 13_000, 23_000, 43_000, 63_000, 63_000] }
  ])('backs off failed $pollMs ms polls across retries and resets on recovery', async ({ pollMs, gaps }) => {
    const client = new QueryClient({ defaultOptions: { queries: { refetchIntervalInBackground: true } } })
    const options = rosterQueryOptions('local', { pollMs })
    const observer = new QueryObserver(client, options)
    const starts: number[] = []
    let offline = true
    hostMock.request.mockImplementation(async () => {
      if (client.getQueryState(options.queryKey)?.fetchFailureCount === 0) {
        starts.push(Date.now())
      }

      if (offline) {
        throw new Error('gateway timed out')
      }

      return { profiles: [{ name: 'default' }] }
    })
    const unsubscribe = observer.subscribe(() => undefined)
    const expectNextPoll = async (delay: number) => {
      const before = starts.length
      await vi.advanceTimersByTimeAsync(delay)
      expect(starts).toHaveLength(before + 1)
      expect(starts.at(-1)).toBe(Date.now())
    }

    try {
      // Each failed poll includes two retries (1 s + 2 s) before its interval starts.
      for (const gap of gaps) {
        await expectNextPoll(gap)
      }

      await vi.advanceTimersByTimeAsync(3_000)
      offline = false
      await expectNextPoll(60_000)
      await expectNextPoll(pollMs)

      offline = true
      await expectNextPoll(pollMs)
      await expectNextPoll(gaps[0])
      await expectNextPoll(gaps[1])

      await vi.advanceTimersByTimeAsync(3_000)
      const beforeHide = starts.length
      vi.spyOn(document, 'visibilityState', 'get').mockReturnValue('hidden')
      await vi.advanceTimersByTimeAsync(120_000)
      expect(starts).toHaveLength(beforeHide)
    } finally {
      unsubscribe()
      client.clear()
    }
  })

  it('refreshes on focus past 5 s (inside staleTime) and immediately on power resume', async () => {
    let wake: (() => void) | undefined
    const prevDesktop = window.hermesDesktop
    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      value: { onPowerResume: (cb: () => void) => ((wake = cb), () => (wake = undefined)) }
    })
    try {
      stop = startRosterPublisher()
      await vi.advanceTimersByTimeAsync(0)
      expect(hostMock.request).toHaveBeenCalledTimes(1)

      // 6 s elapsed (< 15 s staleTime, >= 5 s focus cooldown): refocusing refreshes even without dirtyWhileAway.
      vi.spyOn(document, 'hasFocus').mockReturnValue(false)
      window.dispatchEvent(new Event('blur'))
      await vi.advanceTimersByTimeAsync(6_000)
      vi.spyOn(document, 'hasFocus').mockReturnValue(true)
      window.dispatchEvent(new Event('focus'))
      await vi.advanceTimersByTimeAsync(0)
      expect(hostMock.request).toHaveBeenCalledTimes(2)

      // Wake from sleep refreshes immediately even inside the 5 s cooldown.
      await vi.advanceTimersByTimeAsync(1_000)
      expect(wake).toBeTypeOf('function')
      wake?.()
      await vi.advanceTimersByTimeAsync(0)
      expect(hostMock.request).toHaveBeenCalledTimes(3)
    } finally {
      Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: prevDesktop })
    }
  })
})
