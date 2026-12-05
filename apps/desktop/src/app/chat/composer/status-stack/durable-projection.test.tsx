// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { ClientSessionState } from '@/app/types'
import { $backgroundStatusBySession, $statusItemsBySession } from '@/store/composer-status'
import { $durableStatusItemsByStoredSession } from '@/store/composer-status-durable'
import { resetDurableStatusCache } from '@/store/composer-status-durable'
import { $liveWorkRoster, setLiveWorkRosterRoutes, setLiveWorkRosterSource } from '@/store/live-work-roster'
import { setSelectedStoredSessionId, setSessions } from '@/store/session'
import { $sessionStates } from '@/store/session-states'
import { $subagentsBySession, upsertSubagent } from '@/store/subagents'
import { $todosBySession } from '@/store/todos'

import { ComposerStatusStack } from './index'

const openAgentTerminal = vi.hoisted(() => vi.fn())

vi.mock('@/app/right-sidebar/terminal/terminals', () => ({ openAgentTerminal }))

vi.stubGlobal(
  'ResizeObserver',
  class {
    disconnect() {}
    observe() {}
    unobserve() {}
  }
)

const STORED = 'stored-durable'

const boundState = (storedSessionId: string): ClientSessionState =>
  ({ messages: [], storedSessionId }) as unknown as ClientSessionState

const running = (id: string, title: string) => ({
  id,
  state: 'running' as const,
  title,
  type: 'background' as const
})

function renderStack(sessionId: null | string) {
  return render(
    <MemoryRouter initialEntries={[`/${STORED}`]}>
      <ComposerStatusStack queue={null} sessionId={sessionId} />
    </MemoryRouter>
  )
}

beforeEach(() => {
  resetDurableStatusCache()
  $backgroundStatusBySession.set({})
  $sessionStates.set({})
  $subagentsBySession.set({})
  $todosBySession.set({})
  setSessions([])
  $liveWorkRoster.set({})
  setLiveWorkRosterRoutes({})
  setSelectedStoredSessionId(null)
  openAgentTerminal.mockReset()
})

afterEach(() => {
  cleanup()
  resetDurableStatusCache()
  $backgroundStatusBySession.set({})
  $sessionStates.set({})
  $subagentsBySession.set({})
  $todosBySession.set({})
  setSessions([])
  $liveWorkRoster.set({})
  setLiveWorkRosterRoutes({})
  setSelectedStoredSessionId(null)
})

describe('ComposerStatusStack durable projection', () => {
  it('paints roster background work at 0ms while sessionId is null and never exposes actions', () => {
    setLiveWorkRosterSource('ambient', [{ background: 2, session_id: STORED, subagents: 0 }], 1_000, [STORED])

    const view = renderStack(null)

    const header = screen.getByRole('button', { name: /2 Background/ })
    fireEvent.click(header)

    expect(screen.getAllByText('Background task')).toHaveLength(2)
    expect(view.container.querySelector('[data-slot="status-dismiss"]')).toBeNull()

    fireEvent.click(screen.getAllByText('Background task')[0]!)
    expect(openAgentTerminal).not.toHaveBeenCalled()
  })

  it('replaces placeholders cleanly once the runtime binds, without doubling rows', () => {
    setLiveWorkRosterSource('ambient', [{ background: 2, session_id: STORED, subagents: 0 }], 1_000, [STORED])

    const view = renderStack(null)
    expect(screen.getByRole('button', { name: /2 Background/ })).toBeTruthy()

    setSelectedStoredSessionId(STORED)
    $sessionStates.set({ rt: boundState(STORED) })
    $backgroundStatusBySession.set({ rt: [running('bg-1', 'pnpm dev'), running('bg-2', 'pnpm test')] })
    expect($statusItemsBySession.get().rt?.map(item => item.id)).toEqual(['bg-1', 'bg-2'])
    expect($durableStatusItemsByStoredSession.get()[STORED]?.map(item => item.id)).toEqual(['bg-1', 'bg-2'])
    view.rerender(
      <MemoryRouter initialEntries={[`/${STORED}`]}>
        <ComposerStatusStack queue={null} sessionId="rt" />
      </MemoryRouter>
    )

    const header = screen.getByRole('button', { name: /2 Background/ })
    fireEvent.click(header)

    expect(screen.getByText('pnpm dev')).toBeTruthy()
    expect(screen.getByText('pnpm test')).toBeTruthy()
    expect(screen.queryByText('Background task')).toBeNull()
    // Live rows DO expose their terminal action.
    fireEvent.click(screen.getByText('pnpm dev'))
    expect(openAgentTerminal).toHaveBeenCalledWith('bg-1', 'pnpm dev')
  })

  it('keeps held rows visible but disables actions while the runtime belongs to the previous chat', () => {
    setSelectedStoredSessionId(STORED)
    $sessionStates.set({ 'rt-b': boundState(STORED) })
    $backgroundStatusBySession.set({ 'rt-b': [running('held-1', 'killed task')] })
    expect($durableStatusItemsByStoredSession.get()[STORED]?.map(item => item.id)).toEqual(['held-1'])

    // The route is already B, but the live runtime still belongs to chat A.
    $sessionStates.set({ 'rt-a': boundState('stored-other') })
    const view = renderStack('rt-a')

    const header = screen.getByRole('button', { name: /1 Background/ })
    fireEvent.click(header)
    expect(screen.getByText('killed task')).toBeTruthy()
    expect(view.container.querySelector('[data-slot="status-dismiss"]')).toBeNull()

    fireEvent.click(screen.getByText('killed task'))
    expect(openAgentTerminal).not.toHaveBeenCalled()
  })

  it('seeds subagent rows from the stored summary and swaps to live rows by id', () => {
    setLiveWorkRosterSource(
      'ambient',
      [
        {
          background: 0,
          session_id: STORED,
          subagents: 2,
          tasks: [
            { goal: 'Roster task one', started_at: 1_000, status: 'running', subagent_id: 's1' },
            { goal: 'Roster task two', started_at: 1_001, status: 'running', subagent_id: 's2' }
          ]
        }
      ],
      1_000,
      [STORED]
    )

    const view = renderStack(null)

    const header = screen.getByRole('button', { name: /2 Subagents/ })
    fireEvent.click(header)
    expect(screen.getByText('Roster task one')).toBeTruthy()
    expect(screen.getByText('Roster task two')).toBeTruthy()
    // Seeds have no selectable detail (no steering box / transcript RPC).
    fireEvent.click(screen.getByText('Roster task one'))
    expect(screen.queryByRole('textbox')).toBeNull()

    setSelectedStoredSessionId(STORED)
    $sessionStates.set({ rt: boundState(STORED) })
    upsertSubagent('rt', { goal: 'Live task', subagent_id: 'live-1' })
    view.rerender(
      <MemoryRouter initialEntries={[`/${STORED}`]}>
        <ComposerStatusStack queue={null} sessionId="rt" />
      </MemoryRouter>
    )

    const liveHeader = screen.getByRole('button', { name: /1 Subagent/ })
    fireEvent.click(liveHeader)
    expect(screen.getByText('Live task')).toBeTruthy()
    expect(screen.queryByText('Roster task one')).toBeNull()
  })

  it('keeps the runtime authoritative when compression rotates the stored id', () => {
    const routeId = 'stored-A'
    const nextId = 'stored-A-next'
    const lineageRow = (id: string) =>
      ({ _lineage_ids: [routeId, nextId], _lineage_root_id: routeId, id }) as never

    setSelectedStoredSessionId(routeId)
    setSessions([lineageRow(routeId), lineageRow(nextId)])
    $sessionStates.set({ 'rt-next': boundState(nextId) })
    $todosBySession.set({
      'rt-next': [{ content: 'Rotated todo', id: 'todo-1', status: 'in_progress' }]
    })
    $backgroundStatusBySession.set({ 'rt-next': [running('p-rot', 'rotated process')] })

    const view = render(
      <MemoryRouter initialEntries={[`/${routeId}`]}>
        <ComposerStatusStack queue={null} sessionId="rt-next" />
      </MemoryRouter>
    )

    expect(screen.getByText('Rotated todo')).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: /1 Background/ }))
    expect(screen.getByText('rotated process')).toBeTruthy()
    // Same lineage owns the runtime: Stop and terminal-open stay live.
    expect(view.container.querySelector('[data-slot="status-dismiss"]')).not.toBeNull()
    fireEvent.click(screen.getByText('rotated process'))
    expect(openAgentTerminal).toHaveBeenCalledWith('p-rot', 'rotated process')

    // An unrelated runtime on the same route stays rejected.
    $sessionStates.set({ 'rt-b': boundState('stored-B') })
    view.rerender(
      <MemoryRouter initialEntries={[`/${routeId}`]}>
        <ComposerStatusStack queue={null} sessionId="rt-b" />
      </MemoryRouter>
    )
    expect(view.container.querySelector('[data-slot="status-dismiss"]')).toBeNull()
  })
})
