import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, render } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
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
    render(
      <MemoryRouter>
        <QueryClientProvider client={new QueryClient()}>
          <SessionTilePane storedSessionId="stalled" />
        </QueryClientProvider>
      </MemoryRouter>
    )
    expect(resumeTile).toHaveBeenCalledTimes(1)

    act(() => {
      vi.advanceTimersByTime(resumeStallDelayMs(0) - 1)
    })
    act(() => requestTileResumeRetry('stalled', { manual: true }))
    expect(resumeTile).toHaveBeenCalledTimes(2)
    expect(resumeTile).toHaveBeenLastCalledWith('stalled', { fresh: true })

    // Nobody clicks again: the stall timer replaces the second one too, on a
    // schedule restarted from the click (an old timer does not fire early).
    act(() => {
      vi.advanceTimersByTime(resumeStallDelayMs(0) - 1)
    })
    expect(resumeTile).toHaveBeenCalledTimes(2)
    act(() => {
      vi.advanceTimersByTime(2)
    })
    expect(resumeTile).toHaveBeenCalledTimes(3)
    expect(resumeTile).toHaveBeenLastCalledWith('stalled', { fresh: true })

    // The replaced attempts answer late (one fails, one succeeds): ignored.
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

// Closing a tile while its resume hangs, then reopening the same chat: the old
// pane's late answer must not bind the reopened tab.
it('drops a closed pane resume answer instead of binding the reopened tab', async () => {
  const previous = sessionTileDelegate()
  const gateway = $gatewayState.get()
  const answers: Array<(id: string) => void> = []
  const resumeTile = vi.fn(() => new Promise<string>(resolve => answers.push(resolve)))

  try {
    $gatewayState.set('open')
    setSessionTileDelegate({ resumeTile } as unknown as SessionTileDelegate)
    $sessionTiles.set([{ storedSessionId: 'reopened' }])

    const pane = () => (
      <MemoryRouter>
        <QueryClientProvider client={new QueryClient()}>
          <SessionTilePane storedSessionId="reopened" />
        </QueryClientProvider>
      </MemoryRouter>
    )

    render(pane()).unmount()
    $sessionTiles.set([{ storedSessionId: 'reopened' }])
    render(pane())
    expect(resumeTile).toHaveBeenCalledTimes(2)

    // The closed pane's request answers first, while the reopened tab still
    // waits on its own: it must not bind the reopened tab.
    await act(async () => {
      answers[0]('runtime-old')
      await Promise.resolve()
    })
    expect($sessionTiles.get().find(tile => tile.storedSessionId === 'reopened')?.runtimeId).toBeUndefined()
  } finally {
    setSessionTileDelegate(previous as SessionTileDelegate)
    $gatewayState.set(gateway)
  }
})
