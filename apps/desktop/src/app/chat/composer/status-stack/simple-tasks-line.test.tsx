import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { PaneVisibleContext } from '@/components/pane-shell/pane-visibility'
import { I18nProvider } from '@/i18n'
import { $backgroundStatusBySession, resetBackgroundPollingGuard } from '@/store/composer-status'
import { $gateway } from '@/store/gateway'
import { setInterfaceMode } from '@/store/interface-mode'
import { $liveWorkRoster } from '@/store/live-work-roster'
import { $gatewayState } from '@/store/session'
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

const SID = 'sess-simple-tasks'

function stubGateway(processes: object[]) {
  const request = vi.fn(async (method: string) => {
    if (method === 'process.list') {
      return { processes }
    }

    if (method === 'session.control.read') {
      return { control: null }
    }

    return {}
  })

  $gateway.set({ request } as never)
  $gatewayState.set('open')
}

function stack(sessionId: string) {
  return (
    <MemoryRouter initialEntries={['/settings']}>
      <I18nProvider configClient={null} initialLocale="en">
        <PaneVisibleContext.Provider value>
          <ComposerStatusStack queue={null} sessionId={sessionId} />
        </PaneVisibleContext.Provider>
      </I18nProvider>
    </MemoryRouter>
  )
}

function renderStack() {
  return render(stack(SID))
}

describe('Simple layout tasks-running line', () => {
  beforeEach(() => {
    vi.spyOn(window.document, 'visibilityState', 'get').mockReturnValue('visible')
    $backgroundStatusBySession.set({})
    $liveWorkRoster.set({})
    $subagentsBySession.set({})
    resetBackgroundPollingGuard()
    setInterfaceMode('simple')
  })

  afterEach(() => {
    cleanup()
    vi.restoreAllMocks()
    setInterfaceMode('advanced')
    $gateway.set(null as never)
    $backgroundStatusBySession.set({})
    $liveWorkRoster.set({})
    $subagentsBySession.set({})
    $gatewayState.set('idle')
    resetBackgroundPollingGuard()
  })

  it('counts hidden background work in one line that expands the full list inline', async () => {
    stubGateway([{ command: 'sleep 120', session_id: 'bg-1', status: 'running' }])
    upsertSubagent(SID, { goal: 'Research the docs', subagent_id: 'sub-1' })
    renderStack()

    const line = await screen.findByRole('button', { name: /^2 tasks running$/ })
    expect(line.getAttribute('aria-expanded')).toBe('false')
    expect(screen.queryByText('1 Background')).toBeNull()
    expect(screen.queryByText('Research the docs')).toBeNull()

    fireEvent.click(line)

    expect(line.getAttribute('aria-expanded')).toBe('true')
    expect(screen.getByText('1 Background')).toBeTruthy()
    expect(screen.getByText('sleep 120')).toBeTruthy()
    expect(screen.getByText('Research the docs')).toBeTruthy()

    fireEvent.click(line)
    expect(screen.queryByText('1 Background')).toBeNull()
  })

  it('shows nothing when no work runs, and leaves once the last task finishes', async () => {
    stubGateway([])
    renderStack()
    await act(async () => {
      await Promise.resolve()
    })
    expect(screen.queryByRole('button', { name: /tasks? running/ })).toBeNull()

    act(() => upsertSubagent(SID, { goal: 'Summarise', subagent_id: 'sub-2' }))
    fireEvent.click(await screen.findByRole('button', { name: /1 task running/ }))
    expect(screen.getByText('Summarise')).toBeTruthy()

    act(() => upsertSubagent(SID, { status: 'completed', subagent_id: 'sub-2' }, false, 'subagent.complete'))
    await waitFor(() => expect(screen.queryByRole('button', { name: /tasks? running/ })).toBeNull())
    expect(screen.queryByText('Summarise')).toBeNull()
  })

  it('keeps counting a stopped child whose step has not exited, even once it is the only work left', async () => {
    stubGateway([])
    upsertSubagent(SID, { goal: 'Sibling keeps going', subagent_id: 'sub-b' })
    upsertSubagent(SID, { goal: 'Stuck step', status: 'running', stop_requested_at: 1, subagent_id: 'sub-a' })
    upsertSubagent(
      SID,
      { cleanup: 'pending', status: 'interrupted', subagent_id: 'sub-a' },
      false,
      'subagent.complete'
    )
    renderStack()

    fireEvent.click(await screen.findByRole('button', { name: /^2 tasks running$/ }))
    expect(screen.getByText('Stuck step')).toBeTruthy()
    expect(screen.getByText('Sibling keeps going')).toBeTruthy()

    // The sibling finishes; the stuck step is still alive, so the line (and its subagent polling) stays.
    act(() => upsertSubagent(SID, { status: 'completed', subagent_id: 'sub-b' }, false, 'subagent.complete'))
    expect(await screen.findByRole('button', { name: /^1 task running$/ })).toBeTruthy()
  })

  it('starts collapsed again when the user comes back from another chat', async () => {
    stubGateway([])
    upsertSubagent(SID, { goal: 'Alpha', subagent_id: 'a1' })
    upsertSubagent('sess-other', { goal: 'Beta', subagent_id: 'b1' })
    const view = render(stack(SID))
    fireEvent.click(await screen.findByRole('button', { name: /1 task running/ }))
    expect(screen.getByText('Alpha')).toBeTruthy()

    view.rerender(stack('sess-other'))
    expect(screen.queryByText('Beta')).toBeNull()

    view.rerender(stack(SID))
    expect(screen.getByRole('button', { name: /1 task running/ }).getAttribute('aria-expanded')).toBe('false')
    expect(screen.queryByText('Alpha')).toBeNull()
  })
})
