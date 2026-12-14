import { act, cleanup, render } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { PaneVisibleContext } from '@/components/pane-shell/pane-visibility'
import * as gateway from '@/store/gateway'
import { $gatewayState, _resetSessionOwnerHintsForTests, setSessionOwnerHint } from '@/store/session'
import { $sessionStates } from '@/store/session-states'
import { $sessionWorktreesBySession } from '@/store/session-worktrees'
import { $subagentsBySession, upsertSubagent } from '@/store/subagents'

import { useSessionWorktrees } from './use-session-worktrees'

const SID = 'sess-f5-idle-worktrees'

function Harness({ sessionId }: { sessionId: string }) {
  useSessionWorktrees(sessionId)

  return null
}

describe('F5: idle session.worktrees 10s polling', () => {
  const request = vi.fn(async (_c: string, _p: string, method: string) => {
    if (method === 'session.worktrees') {
      return { worktrees: [] }
    }

    return {}
  })

  const worktreeCalls = () => request.mock.calls.filter(([, , method]) => method === 'session.worktrees').length

  beforeEach(() => {
    vi.useFakeTimers()
    vi.spyOn(window.document, 'visibilityState', 'get').mockReturnValue('visible')
    request.mockClear()
    vi.spyOn(gateway, 'requestGatewayForAgent').mockImplementation(request as never)
    $gatewayState.set('open')
    setSessionOwnerHint(SID, { connectionId: 'local', profile: 'default' })
    $sessionStates.set({ [SID]: { busy: false } as never })
    $subagentsBySession.set({})
    $sessionWorktreesBySession.set({})
  })

  afterEach(() => {
    cleanup()
    vi.useRealTimers()
    vi.restoreAllMocks()
    $gatewayState.set('idle')
    $sessionStates.set({})
    $subagentsBySession.set({})
    $sessionWorktreesBySession.set({})
    _resetSessionOwnerHintsForTests()
  })

  it('does not poll session.worktrees every 10s while idle, and polls while busy or subagents run', async () => {
    render(
      <PaneVisibleContext.Provider value>
        <Harness sessionId={SID} />
      </PaneVisibleContext.Provider>
    )
    await act(async () => {
      await vi.advanceTimersByTimeAsync(0)
    })
    expect(worktreeCalls()).toBe(1)

    // 60s completely idle: 0 periodic polls (was 6).
    await act(async () => {
      await vi.advanceTimersByTimeAsync(60_000)
    })
    expect(worktreeCalls()).toBe(1)

    // Session becomes busy -> arms 10s poll.
    act(() => {
      const current = $sessionStates.get()
      $sessionStates.set({ ...current, [SID]: { ...current[SID]!, busy: true } })
    })
    await act(async () => {
      await vi.advanceTimersByTimeAsync(30_100)
    })
    const afterBusy = worktreeCalls()
    expect(afterBusy).toBeGreaterThanOrEqual(4)

    // Session settles -> stops periodic polling.
    act(() => {
      const current = $sessionStates.get()
      $sessionStates.set({ ...current, [SID]: { ...current[SID]!, busy: false } })
    })
    await act(async () => {
      await vi.advanceTimersByTimeAsync(0)
    })
    const afterSettle = worktreeCalls()
    await act(async () => {
      await vi.advanceTimersByTimeAsync(60_000)
    })
    expect(worktreeCalls()).toBe(afterSettle)

    // Live subagent also arms the 10s poll while active.
    act(() => {
      upsertSubagent(SID, { goal: 'Worktree task', status: 'running', subagent_id: 'sub-wt-1' })
    })
    await act(async () => {
      await vi.advanceTimersByTimeAsync(20_100)
    })
    expect(worktreeCalls()).toBe(afterSettle + 2)
  })

  it('applies worktrees when an idle pane hides and reveals while the first read is in flight', async () => {
    let resolveFirst!: (value: { worktrees: Array<{ branch: string; path: string }> }) => void
    request.mockImplementationOnce(
      () =>
        new Promise(resolve => {
          resolveFirst = resolve as typeof resolveFirst
        })
    )

    const view = render(
      <PaneVisibleContext.Provider value>
        <Harness sessionId={SID} />
      </PaneVisibleContext.Provider>
    )
    expect(worktreeCalls()).toBe(1)

    // Hide and reveal while the first read is still in flight, with no window focus.
    view.rerender(
      <PaneVisibleContext.Provider value={false}>
        <Harness sessionId={SID} />
      </PaneVisibleContext.Provider>
    )
    view.rerender(
      <PaneVisibleContext.Provider value>
        <Harness sessionId={SID} />
      </PaneVisibleContext.Provider>
    )

    await act(async () => {
      resolveFirst({ worktrees: [{ branch: 'feat/live-chip', path: '/repo' }] })
      await Promise.resolve()
    })

    expect($sessionWorktreesBySession.get()[SID]).toEqual([{ branch: 'feat/live-chip', path: '/repo' }])
    expect(worktreeCalls()).toBe(1)
  })
})
