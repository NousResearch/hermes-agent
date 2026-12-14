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
  const ownedRequest = vi.fn(async (_c: string, _p: string, method: string) => {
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
})
