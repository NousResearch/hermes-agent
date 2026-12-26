import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { createBargeMonitorRetry } from './voice-barge-monitor-retry'

beforeEach(() => void vi.useFakeTimers())
afterEach(() => void vi.useRealTimers())

it('arms again once, then gives up and holds the monitor until reset', () => {
  const retry = createBargeMonitorRetry()
  const rearm = vi.fn()
  const giveUp = vi.fn()

  retry.failed(rearm, giveUp)
  expect(retry.holdsMonitor()).toBe(true)
  vi.runAllTimers()
  expect(rearm).toHaveBeenCalledOnce()
  expect(retry.holdsMonitor()).toBe(false)

  retry.failed(rearm, giveUp)
  vi.runAllTimers()
  expect(rearm).toHaveBeenCalledOnce()
  expect(giveUp).toHaveBeenCalledOnce()
  expect(retry.holdsMonitor()).toBe(true)

  retry.reset()
  expect(retry.holdsMonitor()).toBe(false)
})

it('never arms again after a reset', () => {
  const retry = createBargeMonitorRetry()
  const rearm = vi.fn()

  retry.failed(rearm, vi.fn())
  retry.reset()
  vi.runAllTimers()
  expect(rearm).not.toHaveBeenCalled()
})
