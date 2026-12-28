import { act, cleanup, render } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { PaneVisibleContext } from '@/components/pane-shell/pane-visibility'
import { I18nProvider } from '@/i18n'
import { $backgroundStatusBySession, resetBackgroundPollingGuard } from '@/store/composer-status'
import * as gateway from '@/store/gateway'
import { $gateway } from '@/store/gateway'
import { setInterfaceMode } from '@/store/interface-mode'
import { $liveWorkRoster, setLiveWorkRosterSource } from '@/store/live-work-roster'
import { $gatewayState, _resetSessionOwnerHintsForTests, setSessionOwnerHint } from '@/store/session'
import { $subagentsBySession, upsertSubagent } from '@/store/subagents'

import { useBackgroundProcessSync } from './use-background-process-sync'
import { useSubagentSnapshot } from './use-subagent-snapshot'

import { ComposerStatusStack } from './index'

vi.stubGlobal(
  'ResizeObserver',
  class {
    disconnect() {}
    observe() {}
    unobserve() {}
  }
)

const SID = 'sess-idle-subagent-poll'

function renderStack() {
  return render(
    <MemoryRouter initialEntries={['/settings']}>
      <I18nProvider configClient={null} initialLocale="en">
        <PaneVisibleContext.Provider value>
          <ComposerStatusStack queue={null} sessionId={SID} />
        </PaneVisibleContext.Provider>
      </I18nProvider>
    </MemoryRouter>
  )
}

describe('F1: idle subagent.list polling in Advanced mode', () => {
  let activeSnapshot: Record<string, unknown>[] = []
  const ownedRequest = vi.fn(async (_c: string, _p: string, method: string): Promise<Record<string, unknown>> => {
    if (method === 'subagent.list') {
      return { subagents: activeSnapshot }
    }

    return {}
  })

  const subagentListCalls = () => ownedRequest.mock.calls.filter(([, , method]) => method === 'subagent.list').length

  beforeEach(() => {
    vi.useFakeTimers()
    vi.spyOn(window.document, 'visibilityState', 'get').mockReturnValue('visible')
    activeSnapshot = []
    ownedRequest.mockClear()
    vi.spyOn(gateway, 'requestGatewayForAgent').mockImplementation(ownedRequest as never)
    $gateway.set({
      request: vi.fn(async (method: string) => {
        if (method === 'process.list') {
          return { processes: [] }
        }

        if (method === 'session.control.read') {
          return { control: null }
        }

        return {}
      })
    } as never)
    $gatewayState.set('open')
    vi.spyOn(window.document, 'hasFocus').mockReturnValue(true)
    vi.spyOn(window.document, 'visibilityState', 'get').mockReturnValue('visible')
    setSessionOwnerHint(SID, { connectionId: 'local', profile: 'default' })
    $backgroundStatusBySession.set({})
    $liveWorkRoster.set({})
    $subagentsBySession.set({})
    resetBackgroundPollingGuard()
    setInterfaceMode('advanced')
  })

  afterEach(() => {
    cleanup()
    vi.useRealTimers()
    vi.restoreAllMocks()
    setInterfaceMode('advanced')
    $gateway.set(null as never)
    $backgroundStatusBySession.set({})
    $liveWorkRoster.set({})
    $subagentsBySession.set({})
    $gatewayState.set('idle')
    _resetSessionOwnerHintsForTests()
    resetBackgroundPollingGuard()
  })

  it('does not poll subagent.list every 5s while idle, and polls only while a subagent is live', async () => {
    renderStack()
    await act(async () => {
      await vi.advanceTimersByTimeAsync(0)
    })
    expect(subagentListCalls()).toBe(1)

    // 60s completely idle in Advanced mode: 0 extra polls (was 12).
    await act(async () => {
      await vi.advanceTimersByTimeAsync(60_000)
    })
    expect(subagentListCalls()).toBe(1)

    // A live subagent arrives -> arms the 5s safety-net poll.
    activeSnapshot = [{ goal: 'Run audit', status: 'running', subagent_id: 'sub-1' }]
    act(() => {
      upsertSubagent(SID, { goal: 'Run audit', status: 'running', subagent_id: 'sub-1' })
    })
    await act(async () => {
      await vi.advanceTimersByTimeAsync(0)
    })
    const afterStart = subagentListCalls()
    await act(async () => {
      await vi.advanceTimersByTimeAsync(15_100)
    })
    expect(subagentListCalls()).toBe(afterStart + 3)

    // Subagent completes -> stops polling.
    activeSnapshot = []
    act(() => {
      upsertSubagent(SID, { goal: 'Run audit', status: 'completed', subagent_id: 'sub-1' })
    })
    await act(async () => {
      await vi.advanceTimersByTimeAsync(0)
    })
    const afterComplete = subagentListCalls()
    await act(async () => {
      await vi.advanceTimersByTimeAsync(60_000)
    })
    expect(subagentListCalls()).toBe(afterComplete)
  })

  it('re-hydrates once when $liveWorkRoster reports subagents for an idle pane', async () => {
    renderStack()
    await act(async () => {
      await vi.advanceTimersByTimeAsync(0)
    })
    expect(subagentListCalls()).toBe(1)

    act(() => {
      setLiveWorkRosterSource('local:default', [{ background: 0, session_id: SID, subagents: 1 }], 1000, [SID])
    })
    await act(async () => {
      await vi.advanceTimersByTimeAsync(0)
    })
    expect(subagentListCalls()).toBe(2)
  })

  it('retries process.list on identical active roster snapshots after a transient failure', async () => {
    const key = 'sess-bg-transient-retry'
    setSessionOwnerHint(key, { connectionId: 'local', profile: 'default' })
    let calls = 0
    ownedRequest.mockImplementation(async (_c: string, _p: string, method: string) => {
      if (method === 'process.list') {
        calls += 1

        if (calls === 2) {
          throw new Error('timeout')
        }

        return { processes: calls === 1 ? [] : [{ command: 'sleep 60', session_id: 'proc-2', status: 'running' }] }
      }

      return {}
    })

    function BackgroundHarness() {
      useBackgroundProcessSync(key, false, key)

      return null
    }

    await act(async () => {
      render(
        <PaneVisibleContext.Provider value>
          <BackgroundHarness />
        </PaneVisibleContext.Provider>
      )
      await vi.advanceTimersByTimeAsync(0)
    })
    expect(calls).toBe(1)

    // First active roster triggers call #2 (times out); next identical active roster must retry and hydrate proc-2.
    for (let i = 1; i <= 3; i += 1) {
      await act(async () => {
        await vi.advanceTimersByTimeAsync(10_000)
        setLiveWorkRosterSource('primary', [{ background: 1, session_id: key, subagents: 0 }], Date.now(), [key])
        await vi.advanceTimersByTimeAsync(0)
      })
    }

    expect(calls).toBeGreaterThan(2)
    expect($backgroundStatusBySession.get()[key]?.some(item => item.id === 'proc-2')).toBe(true)
  })

  it('retries subagent.list on identical active roster snapshots after a transient failure', async () => {
    const key = 'sess-subagent-transient-retry'
    setSessionOwnerHint(key, { connectionId: 'local', profile: 'default' })
    let calls = 0
    ownedRequest.mockImplementation(async (_c: string, _p: string, method: string) => {
      if (method === 'subagent.list') {
        calls += 1

        if (calls === 2) {
          throw new Error('timeout')
        }

        return {
          subagents: calls === 1 ? [] : [{ goal: 'Recovered task', status: 'running', subagent_id: 'sub-2' }]
        }
      }

      return {}
    })

    function SubagentHarness() {
      useSubagentSnapshot(key, false, key)

      return null
    }

    await act(async () => {
      render(
        <PaneVisibleContext.Provider value>
          <SubagentHarness />
        </PaneVisibleContext.Provider>
      )
      await vi.advanceTimersByTimeAsync(0)
    })
    expect(calls).toBe(1)

    for (let i = 1; i <= 3; i += 1) {
      await act(async () => {
        await vi.advanceTimersByTimeAsync(10_000)
        setLiveWorkRosterSource('primary', [{ background: 0, session_id: key, subagents: 1 }], Date.now(), [key])
        await vi.advanceTimersByTimeAsync(0)
      })
    }

    expect(calls).toBeGreaterThan(2)
    expect($subagentsBySession.get()[key]?.some(item => item.id === 'sub-2')).toBe(true)
  })

  it('relaxes subagent.list to 30s while live subagent events flow and resumes 5s polling when events stop', async () => {
    vi.spyOn(window.document, 'hasFocus').mockReturnValue(true)
    vi.spyOn(window.document, 'visibilityState', 'get').mockReturnValue('visible')
    renderStack()
    await act(async () => {
      await vi.advanceTimersByTimeAsync(0)
    })

    // Start a subagent so poll flips true.
    activeSnapshot = [{ goal: 'Work', status: 'running', subagent_id: 'sub-stream' }]
    act(() => {
      upsertSubagent(SID, { goal: 'Work', status: 'running', subagent_id: 'sub-stream' })
    })
    await act(async () => {
      await vi.advanceTimersByTimeAsync(0)
    })
    const baseline = subagentListCalls()

    // Stream live progress events every 2s for 60s -> backstop runs at most ~2 times (was 12).
    for (let i = 1; i <= 30; i++) {
      act(() => {
        upsertSubagent(SID, { current_tool: `tool-${i}`, goal: 'Work', status: 'running', subagent_id: 'sub-stream' })
      })
      await act(async () => {
        await vi.advanceTimersByTimeAsync(2_000)
      })
    }
    expect(subagentListCalls() - baseline).toBeLessThanOrEqual(3)

    // Events go silent -> after the 10s freshness window, 5s polling resumes.
    const beforeSilence = subagentListCalls()
    await act(async () => {
      await vi.advanceTimersByTimeAsync(20_100)
    })
    expect(subagentListCalls() - beforeSilence).toBeGreaterThanOrEqual(2)
  })

  it('refreshes subagent.list immediately on power resume and when visibility returns', async () => {
    let wake: (() => void) | undefined
    const prevDesktop = window.hermesDesktop
    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      value: { onPowerResume: (cb: () => void) => ((wake = cb), () => (wake = undefined)) }
    })
    try {
      renderStack()
      await act(async () => {
        await vi.advanceTimersByTimeAsync(0)
      })
      const baseCalls = subagentListCalls()

      act(() => wake?.())
      await act(async () => {
        await vi.advanceTimersByTimeAsync(0)
      })
      expect(subagentListCalls()).toBe(baseCalls + 1)

      vi.spyOn(window.document, 'visibilityState', 'get').mockReturnValue('visible')
      act(() => {
        window.document.dispatchEvent(new Event('visibilitychange'))
      })
      await act(async () => {
        await vi.advanceTimersByTimeAsync(0)
      })
      expect(subagentListCalls()).toBe(baseCalls + 2)
    } finally {
      Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: prevDesktop })
    }
  })
})
