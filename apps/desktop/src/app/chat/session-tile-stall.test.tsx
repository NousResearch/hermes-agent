import { act, cleanup, render } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { resumeStallDelayMs } from '@/app/session/hooks/use-resume-reattach'
import { $gatewayState } from '@/store/session'
import {
  $sessionTiles,
  type SessionTileDelegate,
  sessionTileDelegate,
  setSessionTileDelegate
} from '@/store/session-states'

import { requestTileResumeRetry, SessionTilePane } from './session-tile'

afterEach(() => {
  cleanup()
  vi.useRealTimers()
  $sessionTiles.set([])
})

// A tile whose resume never answers on an open machine: Retry (and, without a
// click, the stall timer) replaces the pending request, and an answer from the
// replaced attempt that lands late can neither bind nor report.
it('replaces a stalled tile resume on Retry and on its own, binding only the newest answer', async () => {
  vi.useFakeTimers()
  const previous = sessionTileDelegate()
  const gateway = $gatewayState.get()
  const answers: Array<{ reject: (error: Error) => void; resolve: (id: string) => void }> = []

  const resumeTile = vi.fn(
    () =>
      new Promise<string>((resolve, reject) => {
        answers.push({ reject, resolve })
      })
  )

  const tileRuntime = () => $sessionTiles.get().find(tile => tile.storedSessionId === 'stalled')

  try {
    $gatewayState.set('open')
    setSessionTileDelegate({ resumeTile } as unknown as SessionTileDelegate)
    $sessionTiles.set([{ storedSessionId: 'stalled' }])
    const { unmount } = render(<SessionTilePane storedSessionId="stalled" />)
    expect(resumeTile).toHaveBeenCalledTimes(1)

    act(() => requestTileResumeRetry('stalled'))
    expect(resumeTile).toHaveBeenCalledTimes(2)
    expect(resumeTile).toHaveBeenLastCalledWith('stalled', { fresh: true })

    // Nobody clicks again: the stall timer replaces the second one too.
    act(() => {
      vi.advanceTimersByTime(resumeStallDelayMs(0) + 1)
    })
    expect(resumeTile).toHaveBeenCalledTimes(3)
    expect(resumeTile).toHaveBeenLastCalledWith('stalled', { fresh: true })

    // The replaced attempts answer late (one fails, one succeeds): ignored.
    // (Unmounted first so a bound tile does not mount the whole chat here;
    // the answers are handled outside React either way.)
    unmount()
    await act(async () => {
      answers[0].reject(new Error('request timed out'))
      answers[1].resolve('runtime-stale')
      await Promise.resolve()
    })
    expect(tileRuntime()?.runtimeId).toBeUndefined()
    expect(tileRuntime()?.error).toBeUndefined()

    await act(async () => {
      answers[2].resolve('runtime-fresh')
      await Promise.resolve()
    })
    expect(tileRuntime()?.runtimeId).toBe('runtime-fresh')
  } finally {
    setSessionTileDelegate(previous as SessionTileDelegate)
    $gatewayState.set(gateway)
  }
})
