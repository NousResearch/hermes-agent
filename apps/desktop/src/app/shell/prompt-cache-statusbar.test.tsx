import { renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { usePromptCacheStatusbarItem } from './prompt-cache-statusbar'

describe('prompt cache pill', () => {
  beforeEach(() => {
    vi.useFakeTimers()
    vi.setSystemTime(new Date(1_000_000 * 1000))
  })

  afterEach(() => vi.useRealTimers())

  it('claims live only on a confirmed cache read, says likely live on the clock alone, hides when unknown', () => {
    const warmUntil = 1_000_000 + 4 * 60 + 5
    const label = (until: number | undefined, evidence?: string) =>
      renderHook(() => usePromptCacheStatusbarItem(until, evidence)).result.current

    const confirmed = label(warmUntil, 'confirmed')
    expect(confirmed.label).toBe('Cache live · 4m')
    expect(confirmed.className).toBe('text-ds-success')

    for (const evidence of ['estimated', undefined]) {
      const estimated = label(warmUntil, evidence)
      expect(estimated.label).toBe('Cache likely live · 4m')
      expect(estimated.className).not.toBe('text-ds-success')
      expect(String(estimated.title)).toMatch(/probably live/)
    }

    expect(label(0).label).toBe('Cache cold')
    expect(label(undefined).hidden).toBe(true)
  })
})
