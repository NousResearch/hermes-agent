import { act, cleanup, render } from '@testing-library/react'
import { Profiler } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { PaneVisibleContext } from '@/components/pane-shell/pane-visibility'
import { I18nProvider } from '@/i18n'
import { $gateway } from '@/store/gateway'
import { $gatewayState } from '@/store/session'
import { $sessionWorktreesBySession } from '@/store/session-worktrees'
import { $subagentsBySession, upsertSubagent } from '@/store/subagents'

import { SubagentSection } from './subagent-section'

const SID = 'sess-f7-subagent-timer'

function renderSection({
  defaultCollapsed,
  onRender,
  paneVisible
}: {
  defaultCollapsed: boolean
  onRender: () => void
  paneVisible: boolean
}) {
  return render(
    <I18nProvider configClient={null} initialLocale="en">
      <PaneVisibleContext.Provider value={paneVisible}>
        <Profiler id="subagent-section" onRender={onRender}>
          <SubagentSection defaultCollapsed={defaultCollapsed} sessionId={SID} />
        </Profiler>
      </PaneVisibleContext.Provider>
    </I18nProvider>
  )
}

describe('F7: SubagentSection 1s timer visibility and collapse gating', () => {
  beforeEach(() => {
    vi.useFakeTimers()
    vi.setSystemTime(new Date('2026-12-13T12:00:00Z'))
    vi.spyOn(window.document, 'visibilityState', 'get').mockReturnValue('visible')
    vi.spyOn(window.document, 'hasFocus').mockReturnValue(true)
    $gateway.set({ request: vi.fn(async () => ({ worktrees: [] })) } as never)
    $gatewayState.set('open')
    $subagentsBySession.set({})
    $sessionWorktreesBySession.set({})
    upsertSubagent(SID, {
      goal: 'Investigate perf',
      started_at: Math.floor(Date.now() / 1000),
      status: 'running',
      subagent_id: 'sub-timer-1'
    })
  })

  afterEach(() => {
    cleanup()
    vi.useRealTimers()
    vi.restoreAllMocks()
    $gateway.set(null as never)
    $gatewayState.set('idle')
    $subagentsBySession.set({})
    $sessionWorktreesBySession.set({})
  })

  it('does not tick or re-render while collapsed', async () => {
    const onRender = vi.fn()
    renderSection({ defaultCollapsed: true, onRender, paneVisible: true })
    await act(async () => {
      await vi.advanceTimersByTimeAsync(0)
    })
    const initialRenders = onRender.mock.calls.length

    await act(async () => {
      await vi.advanceTimersByTimeAsync(10_000)
    })

    expect(onRender.mock.calls.length - initialRenders).toBe(0)
  })

  it('does not tick while expanded in a hidden keep-alive pane, and ticks only once visible', async () => {
    const onRender = vi.fn()
    const view = renderSection({ defaultCollapsed: false, onRender, paneVisible: false })
    await act(async () => {
      await vi.advanceTimersByTimeAsync(0)
    })
    const initialRenders = onRender.mock.calls.length

    await act(async () => {
      await vi.advanceTimersByTimeAsync(10_000)
    })

    expect(onRender.mock.calls.length - initialRenders).toBe(0)

    view.rerender(
      <I18nProvider configClient={null} initialLocale="en">
        <PaneVisibleContext.Provider value>
          <Profiler id="subagent-section" onRender={onRender}>
            <SubagentSection defaultCollapsed={false} sessionId={SID} />
          </Profiler>
        </PaneVisibleContext.Provider>
      </I18nProvider>
    )
    await act(async () => {
      await vi.advanceTimersByTimeAsync(5_000)
    })

    expect(window.document.querySelector('[data-slot="activity-timer"]')?.textContent).toBe('15s')
  })
})
