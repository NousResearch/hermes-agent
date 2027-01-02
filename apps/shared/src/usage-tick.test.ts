import { describe, expect, it } from 'vitest'

import { mergeUsage, promptCacheNextChangeMs, promptCacheTimeLeft, promptCacheWidestTimeLeft, usageFromTick } from './usage-tick'

describe('prompt cache time left', () => {
  it('holds each label until the change it announces, for every second of a 3h window', () => {
    // A bar that does not tick repaints only at `promptCacheNextChangeMs`: the label must not change before
    // it (a stale countdown) and must change right after it (a countdown stuck on the old minute). A bar that
    // reserves space up front reserves `promptCacheWidestTimeLeft`: it must cover the label now and never
    // widen later, so it covers every label until the deadline.
    const warmUntil = 1_000_000
    let previousWidest = Infinity

    for (let left = 3 * 3600; left > 0; left -= 1) {
      const now = (warmUntil - left) * 1000
      const next = promptCacheNextChangeMs(warmUntil, now)
      const label = promptCacheTimeLeft(warmUntil, now)
      const widest = promptCacheWidestTimeLeft(warmUntil, now).length

      expect(next).toBeGreaterThanOrEqual(now)
      expect(promptCacheTimeLeft(warmUntil, Math.max(now, next - 1))).toBe(label)
      expect(widest).toBeGreaterThanOrEqual(label.length)
      expect(widest).toBeLessThanOrEqual(previousWidest)
      previousWidest = widest

      if (next < warmUntil * 1000) {
        expect(promptCacheTimeLeft(warmUntil, next + 1)).not.toBe(label)
      }
    }

    expect(
      [4 * 60 + 7, 59, 3600 + 5 * 60, 7200].map(left => promptCacheTimeLeft(warmUntil, (warmUntil - left) * 1000))
    ).toEqual(['4m', '<1m', '1h 5m', '2h'])
  })
})

describe('prompt cache miss explanation', () => {
  it('follows the latest complete payload: a partial tick keeps it, a new session without one drops it', () => {
    const miss = { expected: 1, observed: 'miss', recached_tokens: 0, requests: 3, scope: 'main', surprises: 0 }
    const ticked = usageFromTick({ api_calls: 3, prompt_cache_miss: miss })

    expect(ticked?.cache_miss).toEqual(miss)

    const kept = mergeUsage(ticked ?? { calls: 0 }, { cache_warm_until: 5 })

    expect(kept.cache_miss).toEqual(miss)
    expect(mergeUsage(kept, { calls: 0 }).cache_miss).toBeUndefined()
  })
})

describe('response-reported prompt cache retention', () => {
  it('survives partial ticks and clears when the latest complete payload has no retention', () => {
    const ticked = usageFromTick({
      api_calls: 3,
      prompt_cache_last_read_tokens: 4480,
      prompt_cache_retention_reported: '24h'
    })

    expect(ticked?.cache_retention_reported).toBe('24h')
    expect(ticked?.cache_last_read_tokens).toBe(4480)

    const kept = mergeUsage(ticked ?? { calls: 0 }, { cache_warm_until: 5 })

    expect(kept.cache_retention_reported).toBe('24h')
    expect(kept.cache_last_read_tokens).toBe(4480)
    expect(mergeUsage(kept, { calls: 0 }).cache_retention_reported).toBeUndefined()
    expect(mergeUsage(kept, { calls: 0 }).cache_last_read_tokens).toBeUndefined()
  })
})
