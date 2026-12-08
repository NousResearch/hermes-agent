import { afterEach, describe, expect, it } from 'vitest'

import type { CronJob } from '@/hermes'
import { $shellChoice } from '@/store/shell-variant'

import { jobTitle, nextRunOverdueMs, truncateText } from './job-state'

describe('truncateText', () => {
  // Grapheme clusters, not code points: the same shapes profile-glyph.test.tsx pins for the
  // profile rail. A job name is raw user input, so these are plausible values, not exotica.
  it('never cuts a grapheme cluster mid-sequence', () => {
    const cases: Array<[string, number, string]> = [
      ['🇨🇳xy', 1, '🇨🇳…'],
      ['🇨🇳xy', 3, '🇨🇳xy'],
      ['👍🏽x', 1, '👍🏽…'],
      ['e\u0301x', 1, 'e\u0301…'],
      ['👨‍👩‍👧‍👦xyz', 1, '👨‍👩‍👧‍👦…'],
      ['👨‍👩‍👧‍👦xyz', 3, '👨‍👩‍👧‍👦xy…'],
      ['1️⃣ 每日简报', 1, '1️⃣…']
    ]

    for (const [value, max, expected] of cases) {
      expect(truncateText(value, max)).toBe(expected)
    }
  })
})

describe('jobTitle', () => {
  afterEach(() => $shellChoice.set(null))

  it.each([
    [false, 'Cron job'],
    [true, 'Routine']
  ])('names a job with nothing to name it by with the noun, never a count (V2=%s)', (enabled, noun) => {
    $shellChoice.set(enabled)

    expect(jobTitle({ id: '' } as CronJob)).toBe(noun)
  })
})

describe('nextRunOverdueMs', () => {
  const now = Date.parse('2026-09-17T20:35:00+04:00')
  const overdueSlot = '2026-09-17T13:34:18+04:00'
  const expectedOverdue = now - Date.parse(overdueSlot)

  it('suppresses overdue when a live execution matches next_run_at in UTC', () => {
    expect(
      nextRunOverdueMs(
        {
          enabled: true,
          live_execution: { scheduled_instant: '2026-09-17T09:34:18+00:00', status: 'running' },
          next_run_at: overdueSlot,
          state: 'scheduled'
        },
        now
      )
    ).toBeNull()
  })

  it('keeps overdue for an earlier recurring slot, manual fire, naive timestamp, or non-live status', () => {
    expect(
      nextRunOverdueMs(
        {
          enabled: true,
          live_execution: { scheduled_instant: '2026-09-17T08:34:18+00:00', status: 'running' },
          next_run_at: overdueSlot,
          state: 'scheduled'
        },
        now
      )
    ).toBe(expectedOverdue)
    expect(
      nextRunOverdueMs(
        {
          enabled: true,
          live_execution: { scheduled_instant: null, status: 'running' },
          next_run_at: overdueSlot,
          state: 'scheduled'
        },
        now
      )
    ).toBe(expectedOverdue)
    expect(
      nextRunOverdueMs(
        {
          enabled: true,
          live_execution: { scheduled_instant: '2026-09-17T09:34:18', status: 'running' },
          next_run_at: overdueSlot,
          state: 'scheduled'
        },
        now
      )
    ).toBe(expectedOverdue)
    expect(
      nextRunOverdueMs(
        {
          enabled: true,
          live_execution: { scheduled_instant: '2026-09-17T09:34:18+00:00', status: 'completed' },
          next_run_at: overdueSlot,
          state: 'scheduled'
        },
        now
      )
    ).toBe(expectedOverdue)
  })
})
