import { describe, expect, it } from 'vitest'

import { promptCacheNextChangeMs, promptCacheTimeLeft } from './usage-tick'

describe('prompt cache time left', () => {
  it('holds each label until the change it announces, for every second of a 24h window', () => {
    // A bar that does not tick repaints only at `promptCacheNextChangeMs`: the label must not change before
    // it (a stale countdown) and must change right after it (a countdown stuck on the old minute).
    const warmUntil = 1_000_000

    for (let left = 24 * 3600; left > 0; left -= 1) {
      const now = (warmUntil - left) * 1000
      const next = promptCacheNextChangeMs(warmUntil, now)
      const label = promptCacheTimeLeft(warmUntil, now)

      expect(next).toBeGreaterThanOrEqual(now)
      expect(promptCacheTimeLeft(warmUntil, Math.max(now, next - 1))).toBe(label)

      if (next < warmUntil * 1000) {
        expect(promptCacheTimeLeft(warmUntil, next + 1)).not.toBe(label)
      }
    }

    expect(
      [4 * 60 + 7, 59, 3600 + 5 * 60, 7200].map(left => promptCacheTimeLeft(warmUntil, (warmUntil - left) * 1000))
    ).toEqual(['4m', '<1m', '1h 5m', '2h'])
  })
})
