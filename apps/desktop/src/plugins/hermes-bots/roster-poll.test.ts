// @vitest-environment jsdom

import { focusManager, onlineManager, QueryClient, QueryObserver } from '@tanstack/react-query'
import { afterEach, describe, expect, it, vi } from 'vitest'

import {
  BOT_ROSTER_POLL_CAP_MS,
  BOT_ROSTER_POLL_MS,
  botRosterPollBackoffMs,
  botRosterPollInterval,
  ROSTER_QUERY_RETRY
} from './roster-poll'

const { hostMock } = vi.hoisted(() => ({
  hostMock: {
    request: vi.fn(),
    requestProfile: vi.fn(),
    state: { connectionId: { get: () => 'local' } }
  }
}))

vi.mock('@hermes/plugin-sdk', async () => {
  const { atom } = await import('nanostores')

  return {
    atom,
    host: hostMock,
    queryClient: undefined,
    useQuery: vi.fn(),
    useValue: vi.fn()
  }
})

vi.mock('./shared', () => ({ getPluginCtx: () => null, ID: 'hermes-bots' }))

afterEach(() => {
  vi.useRealTimers()
  vi.clearAllMocks()
})

describe('bot roster poll cadence', () => {
  it('keeps the 5s interval while healthy and grows up to 60s across failed polls', () => {
    const query = { state: { errorUpdateCount: 0, status: 'pending' } }

    expect(botRosterPollInterval(query)).toBe(BOT_ROSTER_POLL_MS)

    query.state = { errorUpdateCount: 0, status: 'success' }
    expect(botRosterPollInterval(query)).toBe(BOT_ROSTER_POLL_MS)

    expect(botRosterPollBackoffMs(1)).toBe(5_000)
    expect(botRosterPollBackoffMs(2)).toBe(10_000)
    expect(botRosterPollBackoffMs(3)).toBe(20_000)
    expect(botRosterPollBackoffMs(4)).toBe(40_000)
    expect(botRosterPollBackoffMs(5)).toBe(BOT_ROSTER_POLL_CAP_MS)
    expect(botRosterPollBackoffMs(20)).toBe(BOT_ROSTER_POLL_CAP_MS)

    query.state = { errorUpdateCount: 1, status: 'error' }
    expect(botRosterPollInterval(query)).toBe(5_000)

    query.state = { errorUpdateCount: 3, status: 'error' }
    expect(botRosterPollInterval(query)).toBe(20_000)

    // Recovery resets the baseline so a later outage starts at 5s again.
    query.state = { errorUpdateCount: 3, status: 'success' }
    expect(botRosterPollInterval(query)).toBe(5_000)

    query.state = { errorUpdateCount: 4, status: 'error' }
    expect(botRosterPollInterval(query)).toBe(5_000)
  })

  it('grows poll intervals across consecutive failures with a real QueryClient and retry: 2', async () => {
    vi.useFakeTimers()

    const { rosterQueryOptions } = await import('./data')
    const options = rosterQueryOptions('local')

    expect(options.retry).toBe(ROSTER_QUERY_RETRY)
    expect(options.refetchIntervalInBackground).toBe(false)

    const pollStartTimes: number[] = []
    let fail = true

    const client = new QueryClient({
      defaultOptions: { queries: { gcTime: 0 } }
    })

    const observer = new QueryObserver(client, {
      ...options,
      queryFn: async () => {
        // Record the start of each poll (not its internal retries).
        const query = client.getQueryCache().find({ queryKey: options.queryKey })

        if ((query?.state.fetchFailureCount ?? 0) === 0) {
          pollStartTimes.push(Date.now())
        }

        if (fail) {
          throw new Error('gateway timed out')
        }

        return { profiles: [] }
      }
    })

    focusManager.setFocused(true)
    onlineManager.setOnline(true)
    const unsubscribe = observer.subscribe(() => undefined)

    try {
      // Simulate 4 minutes of outage: with retry: 2 (1s + 2s = 3s) + backoff
      // (5, 10, 20, 40, 60, 60s), poll gaps grow 8, 13, 23, 43, 63, 63s.
      await vi.advanceTimersByTimeAsync(220_000)

      const gaps = pollStartTimes.slice(1).map((t, i) => t - pollStartTimes[i])

      expect(gaps.slice(0, 6)).toEqual([8_000, 13_000, 23_000, 43_000, 63_000, 63_000])

      // Recovery returns to 5s polling, and a subsequent outage restarts at 8s.
      fail = false
      const beforeRecovery = pollStartTimes.length

      await vi.advanceTimersByTimeAsync(75_000)
      const postRecoveryGaps = pollStartTimes
        .slice(beforeRecovery + 1)
        .map((t, i) => t - pollStartTimes[beforeRecovery + i])

      expect(postRecoveryGaps.length).toBeGreaterThanOrEqual(2)
      expect(postRecoveryGaps.at(-1)).toBe(5_000)

      fail = true
      const secondOutageStart = pollStartTimes.length

      await vi.advanceTimersByTimeAsync(30_000)
      const secondOutageGaps = pollStartTimes
        .slice(secondOutageStart + 1)
        .map((t, i) => t - pollStartTimes[secondOutageStart + i])

      expect(secondOutageGaps.slice(0, 2)).toEqual([8_000, 13_000])

      // Backgrounding pauses interval polling completely.
      focusManager.setFocused(false)
      const whileBackgrounded = pollStartTimes.length

      await vi.advanceTimersByTimeAsync(120_000)
      expect(pollStartTimes.length).toBe(whileBackgrounded)
    } finally {
      focusManager.setFocused(undefined)
      unsubscribe()
      client.clear()
    }
  })
})
