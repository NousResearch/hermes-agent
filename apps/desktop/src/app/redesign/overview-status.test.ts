// @vitest-environment jsdom
import { act, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import {
  OVERVIEW_STATUS_LABELS,
  OVERVIEW_STATUS_PRIORITY,
  overviewStatus,
  type OverviewStatusInputs,
  useDebouncedOverviewStatus
} from './overview-status'

const quiet: OverviewStatusInputs = {
  background: false,
  needsInput: false,
  reachable: true,
  stalled: false,
  thinking: false,
  working: false
}

describe('overviewStatus', () => {
  it('shows Ready when nothing is running', () => {
    expect(overviewStatus(quiet)).toBe('ready')
    expect(OVERVIEW_STATUS_LABELS.ready).toBe('Ready')
  })

  it('applies the M6 priority order exactly', () => {
    expect(OVERVIEW_STATUS_PRIORITY).toEqual([
      'offline',
      'needs-you',
      'working',
      'thinking',
      'still-working',
      'background',
      'ready'
    ])
    expect(overviewStatus({ ...quiet, background: true, needsInput: true, reachable: false, stalled: true, working: true })).toBe(
      'offline'
    )
    expect(overviewStatus({ ...quiet, background: true, needsInput: true, stalled: true, thinking: true, working: true })).toBe(
      'needs-you'
    )
    expect(overviewStatus({ ...quiet, background: true, stalled: true, thinking: true, working: true })).toBe('working')
    expect(overviewStatus({ ...quiet, background: true, stalled: true, thinking: true })).toBe('thinking')
    expect(overviewStatus({ ...quiet, background: true, stalled: true })).toBe('still-working')
    expect(overviewStatus({ ...quiet, background: true })).toBe('background')
  })

  it('uses the sentence-case labels from the spec', () => {
    expect(OVERVIEW_STATUS_LABELS).toEqual({
      background: 'Running in background',
      'needs-you': 'Needs you',
      offline: 'Offline',
      ready: 'Ready',
      'still-working': 'Still working',
      thinking: 'Thinking',
      working: 'Working'
    })
  })
})

describe('useDebouncedOverviewStatus', () => {
  beforeEach(() => vi.useFakeTimers())
  afterEach(() => vi.useRealTimers())

  it('holds Thinking for at least 400ms so a fast reply never flickers', () => {
    const thinking = { ...quiet, thinking: true }
    const { rerender, result } = renderHook(({ raw }) => useDebouncedOverviewStatus(raw), {
      initialProps: { raw: thinking }
    })

    expect(result.current).toBe('thinking')

    rerender({ raw: quiet })
    expect(result.current).toBe('thinking')

    act(() => vi.advanceTimersByTime(350))
    expect(result.current).toBe('thinking')

    act(() => vi.advanceTimersByTime(50))
    expect(result.current).toBe('ready')
  })

  it('does not restart the hold when the incoming status changes again', () => {
    const thinking = { ...quiet, thinking: true }
    const working = { ...quiet, working: true }
    const { rerender, result } = renderHook(({ raw }) => useDebouncedOverviewStatus(raw), {
      initialProps: { raw: thinking }
    })

    rerender({ raw: working })
    act(() => vi.advanceTimersByTime(250))
    rerender({ raw: quiet })

    act(() => vi.advanceTimersByTime(150))
    expect(result.current).toBe('ready')
  })

  it('shows every other change immediately', () => {
    const { rerender, result } = renderHook(({ raw }) => useDebouncedOverviewStatus(raw), {
      initialProps: { raw: quiet }
    })

    rerender({ raw: { ...quiet, working: true } })
    expect(result.current).toBe('working')

    rerender({ raw: { ...quiet, needsInput: true } })
    expect(result.current).toBe('needs-you')

    rerender({ raw: { ...quiet, thinking: true } })
    expect(result.current).toBe('thinking')
  })
})
