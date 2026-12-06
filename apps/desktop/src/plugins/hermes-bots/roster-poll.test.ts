import { afterEach, describe, expect, it, vi } from 'vitest'

import {
  BOT_ROSTER_POLL_CAP_MS,
  BOT_ROSTER_POLL_MS,
  botRosterPollBackoffMs,
  botRosterPollDisabled,
  botRosterPollInterval
} from './roster-poll'

afterEach(() => {
  vi.unstubAllGlobals()
})

const query = (status: string, fetchFailureCount = 0) => ({
  state: { status, fetchFailureCount }
})

describe('bot roster poll cadence', () => {
  it('keeps the 5s interval while the query is healthy', () => {
    expect(botRosterPollInterval(query('success'))).toBe(BOT_ROSTER_POLL_MS)
    expect(botRosterPollInterval(query('pending'))).toBe(BOT_ROSTER_POLL_MS)
  })

  it('backs off on error: 5s, then 10s, 20s, capped', () => {
    expect(botRosterPollBackoffMs(1)).toBe(BOT_ROSTER_POLL_MS)
    expect(botRosterPollBackoffMs(2)).toBe(BOT_ROSTER_POLL_MS * 2)
    expect(botRosterPollBackoffMs(3)).toBe(BOT_ROSTER_POLL_MS * 4)
    expect(botRosterPollBackoffMs(20)).toBe(BOT_ROSTER_POLL_CAP_MS)
    expect(botRosterPollInterval(query('error', 1))).toBe(BOT_ROSTER_POLL_MS)
    expect(botRosterPollInterval(query('error', 3))).toBe(BOT_ROSTER_POLL_MS * 4)
  })

  it('stops the interval when bot-roster-poll or fleet-roster is off', () => {
    const store = new Map<string, string>([['hermes.desktop.bot-roster-poll', 'off']])
    vi.stubGlobal('window', {
      localStorage: { getItem: (key: string) => store.get(key) ?? null }
    })
    expect(botRosterPollDisabled()).toBe(true)
    expect(botRosterPollInterval(query('success'))).toBe(false)

    store.clear()
    store.set('hermes.desktop.fleet-roster', '0')
    expect(botRosterPollDisabled()).toBe(true)
    expect(botRosterPollInterval(query('error', 4))).toBe(false)
  })
})
