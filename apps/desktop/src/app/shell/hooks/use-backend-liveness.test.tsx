import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { useBackendLiveness } from './use-backend-liveness'

describe('useBackendLiveness', () => {
  beforeEach(() => {
    vi.useFakeTimers()
    vi.spyOn(document, 'hasFocus').mockReturnValue(true)
    vi.stubGlobal('hermesDesktop', undefined)
    Object.defineProperty(document, 'visibilityState', { configurable: true, value: 'visible' })
  })

  afterEach(() => {
    cleanup()
    vi.useRealTimers()
    vi.restoreAllMocks()
    vi.unstubAllGlobals()
  })

  it('coalesces focus and visibility events while a probe is pending', async () => {
    let settle!: (result: { state: 'running' }) => void
    const probe = vi.fn()
      .mockImplementationOnce(() => new Promise(resolve => { settle = resolve }))
      .mockResolvedValue({ state: 'running' })
    vi.stubGlobal('hermesDesktop', { getBackendLiveness: probe })

    renderHook(() => useBackendLiveness('closed', 'default', false))
    expect(probe).toHaveBeenCalledTimes(1)

    act(() => {
      document.dispatchEvent(new Event('visibilitychange'))
      window.dispatchEvent(new Event('focus'))
    })
    expect(probe).toHaveBeenCalledTimes(1)

    await act(async () => { settle({ state: 'running' }) })
    await act(async () => { await vi.advanceTimersByTimeAsync(10_000) })
    expect(probe).toHaveBeenCalledTimes(2)
    await act(async () => { await vi.advanceTimersByTimeAsync(10_000) })
    expect(probe).toHaveBeenCalledTimes(3)
  })

  it('does not show the previous profile after switching to a failing probe', async () => {
    const probe = vi.fn()
      .mockResolvedValueOnce({ state: 'running' })
      .mockRejectedValueOnce(new Error('IPC unavailable'))
    vi.stubGlobal('hermesDesktop', { getBackendLiveness: probe })

    const { result, rerender } = renderHook(
      ({ profile }) => useBackendLiveness('closed', profile, false),
      { initialProps: { profile: 'first' } }
    )
    await act(async () => { await Promise.resolve() })
    expect(result.current?.state).toBe('running')

    rerender({ profile: 'second' })
    expect(result.current).toBeNull()
    await act(async () => { await Promise.resolve() })
    expect(result.current).toBeNull()
  })
})
