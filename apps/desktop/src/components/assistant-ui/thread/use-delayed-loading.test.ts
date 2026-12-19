// @vitest-environment jsdom
import { act, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { SESSION_LOADING_DELAY_MS, useDelayedLoading } from './use-delayed-loading'

describe('useDelayedLoading', () => {
  beforeEach(() => {
    vi.useFakeTimers()
  })

  afterEach(() => {
    vi.useRealTimers()
  })

  it('never shows a loader for a switch that settles inside the quiet window', () => {
    const { result, rerender } = renderHook(({ active }) => useDelayedLoading(active), {
      initialProps: { active: true }
    })

    expect(result.current).toBe(false)

    act(() => {
      vi.advanceTimersByTime(SESSION_LOADING_DELAY_MS - 1)
    })
    expect(result.current).toBe(false)

    // The cached transcript landed: the switch is over before the timer.
    rerender({ active: false })
    expect(result.current).toBe(false)

    act(() => {
      vi.advanceTimersByTime(SESSION_LOADING_DELAY_MS * 4)
    })
    expect(result.current).toBe(false)
  })

  it('reveals a loader for a genuinely slow switch and resets it on the next one', () => {
    const { result, rerender } = renderHook(({ active }) => useDelayedLoading(active), {
      initialProps: { active: true }
    })

    act(() => {
      vi.advanceTimersByTime(SESSION_LOADING_DELAY_MS)
    })
    expect(result.current).toBe(true)

    rerender({ active: false })
    expect(result.current).toBe(false)

    // Switching again starts a fresh quiet window instead of inheriting the
    // previous reveal.
    rerender({ active: true })
    expect(result.current).toBe(false)
  })
})
