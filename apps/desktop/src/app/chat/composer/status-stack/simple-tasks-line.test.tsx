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
import { $subagentsBySession, reconcileSubagentSnapshot, upsertSubagent } from '@/store/subagents'
import type * as WindowsStore from '@/store/windows'

import { ComposerStatusStack } from './index'

type WindowsModule = typeof WindowsStore

const opened = vi.hoisted(() => [] as string[])

vi.mock('@/store/windows', async importOriginal => ({
  ...(await importOriginal<WindowsModule>()),
  openSessionInNewWindow: async (sessionId: string) => void opened.push(sessionId)
}))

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
    upsertSubagent(SID, { cleanup: 'pending', status: 'interrupted', subagent_id: 'sub-a' }, false, 'subagent.complete')
    renderStack()

    fireEvent.click(await screen.findByRole('button', { name: /^2 tasks running$/ }))
    expect(screen.getByText('Stuck step')).toBeTruthy()
    expect(screen.getByText('Sibling keeps going')).toBeTruthy()

    // The sibling finishes; the stuck step is still alive, so the line (and its subagent polling) stays.
    act(() => upsertSubagent(SID, { status: 'completed', subagent_id: 'sub-b' }, false, 'subagent.complete'))
    expect(await screen.findByRole('button', { name: /^1 task running$/ })).toBeTruthy()
  })

  it('keeps a stopped child receipt and its recorded calls reachable after a reload while a sibling runs', async () => {
    stubGateway([])
    // A fresh renderer after reload: the roster lists only the sibling still running; the stopped child comes back
    // from its unit's durable row, which the gateway now lists before the sibling finishes.
    reconcileSubagentSnapshot(
      SID,
      [{ goal: 'Index the archive', status: 'running', subagent_id: 'sub-b' }],
      [
        {
          child_session_id: 'child-sess-a',
          delegation_id: 'd-live',
          goal: 'Write the two report files',
          status: 'interrupted',
          stop_receipt: {
            calls: [{ call_id: 'c1', outcome: 'succeeded', target: 'report-1.txt', tool: 'write_file' }],
            failed: 0,
            skipped: 1,
            succeeded: 1,
            unknown: 1
          },
          task_index: 0
        }
      ]
    )
    renderStack()

    // Only the sibling counts: the settled child adds no phantom running task.
    fireEvent.click(await screen.findByRole('button', { name: /^1 task running$/ }))
    expect(screen.getByText('Index the archive')).toBeTruthy()
    expect(screen.getByText('Write the two report files')).toBeTruthy()
    expect(screen.getByText(/succeeded: 1/i)).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Open its recorded calls' }))
    expect(opened).toEqual(['child-sess-a'])
    opened.length = 0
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
