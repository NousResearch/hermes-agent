// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type * as SessionsApi from '@/api/sessions'
import type * as SyncStore from '@/store/portal-projects-sync'

const io = vi.hoisted(() => ({
  move: vi.fn(),
  restore: vi.fn(),
  snapshot: vi.fn()
}))

vi.mock('@/api/sessions', async importOriginal => ({
  ...(await importOriginal<typeof SessionsApi>()),
  getSessionMutationSnapshot: (...args: unknown[]) => io.snapshot(...args)
}))
vi.mock('@/store/portal-projects-sync', async importOriginal => ({
  ...(await importOriginal<typeof SyncStore>()),
  moveSessionToPortalProjectSynced: (...args: unknown[]) => io.move(...args),
  restorePortalSessionMembershipSynced: (...args: unknown[]) => io.restore(...args)
}))

import { createClientSessionState } from '@/lib/chat-runtime'
import { agentSidebarKey } from '@/store/agent-sidebar-preferences'
import { $portalAgentProjects, $portalProjectBackendSupport, type PortalProject } from '@/store/portal-projects'
import { $sessions } from '@/store/session'
import { dropSessionState, publishSessionState } from '@/store/session-states'
import type { SessionInfo } from '@/types/hermes'

import type { SimplifiedAgent } from '../use-simplified-agents'

import { PortalSearchMove } from './portal-search-move'

const agent: SimplifiedAgent = { connectionId: null, gateway: 'This Mac', id: 'a', label: 'Hermes', profile: 'default' }
const row = (id: string, title: string) => ({ id, started_at: 1, title }) as unknown as SessionInfo
const KEY = agentSidebarKey({ connectionId: null, profile: 'default' })

const project = (id: string, name: string): PortalProject => ({
  archived: false,
  backend: true,
  createdAt: 1,
  id,
  name,
  path: null
})

function agentsFor(rows: SessionInfo[]) {
  return { agents: [agent], sessionsByAgent: new Map([[KEY, rows]]) }
}

function mount(rows: SessionInfo[]) {
  const onSelectingChange = vi.fn()
  const view = render(
    <PortalSearchMove agents={agentsFor(rows)} onSelectingChange={onSelectingChange} searching selecting />
  )

  return {
    ...view,
    rerenderRows: (next: SessionInfo[]) =>
      view.rerender(
        <PortalSearchMove agents={agentsFor(next)} onSelectingChange={onSelectingChange} searching selecting />
      )
  }
}

const check = (title: string) => fireEvent.click(screen.getByRole('checkbox', { name: `Select ${title}` }))

async function moveInto(name: string) {
  fireEvent.click(screen.getByRole('button', { name: 'Move to project…' }))
  const dialog = await screen.findByRole('dialog')
  fireEvent.click(within(dialog).getByRole('radio', { name: new RegExp(name) }))

  return dialog
}

beforeEach(() => {
  // A chat found only through search: no row for it in any sidebar store.
  $sessions.set([])
  $portalProjectBackendSupport.set({ [KEY]: true })
  $portalAgentProjects.set({
    [KEY]: { projects: [project('p_a', 'Alpha'), project('p_b', 'Beta')], sessionProject: {} }
  })
  io.move.mockReset().mockResolvedValue(true)
  io.restore.mockReset().mockResolvedValue(true)
  io.snapshot.mockReset()
})

afterEach(cleanup)

describe('moving checked search results', () => {
  it("saves the chat's confirmed project for Undo when no sidebar store holds its row", async () => {
    io.snapshot.mockResolvedValue({ exists: true, project_id: 'p_a', runtime_generation: 1, runtime_revision: 4 })
    mount([row('old-1', 'Old plan')])
    check('Old plan')
    const dialog = await moveInto('Beta')
    fireEvent.click(within(dialog).getByRole('button', { name: 'Move 1 chat' }))
    await within(dialog).findByRole('button', { name: 'Undo 1 move' })

    fireEvent.click(within(dialog).getByRole('button', { name: 'Undo 1 move' }))
    await waitFor(() => expect(io.restore).toHaveBeenCalledTimes(1))
    // Undo puts it back in Alpha, never in "no project".
    expect(io.restore.mock.calls[0][2]).toMatchObject({ storedProjectId: 'p_a' })
  })

  it('skips a chat that starts a turn during the original project lookup', async () => {
    io.snapshot.mockImplementationOnce(async () => {
      publishSessionState('turn-start', { ...createClientSessionState('old-1'), busy: true })

      return { exists: true, project_id: 'p_a', runtime_generation: 1, runtime_revision: 4 }
    })
    try {
      mount([row('old-1', 'Old plan')])
      check('Old plan')
      const dialog = await moveInto('Beta')
      fireEvent.click(within(dialog).getByRole('button', { name: 'Move 1 chat' }))
      await waitFor(() => expect(io.snapshot).toHaveBeenCalledTimes(1))
      await within(dialog).findByText(/Stays: a turn is running/)
      expect(io.move).not.toHaveBeenCalled()
      expect(within(dialog).getByRole('button', { name: 'Undo 0 moves' }).hasAttribute('disabled')).toBe(true)
    } finally {
      act(() => dropSessionState('turn-start'))
    }
  })

  it('does not move a chat whose current project cannot be read', async () => {
    io.snapshot.mockRejectedValue(new Error('offline'))
    mount([row('old-1', 'Old plan')])
    check('Old plan')
    const dialog = await moveInto('Beta')
    fireEvent.click(within(dialog).getByRole('button', { name: 'Move 1 chat' }))
    await within(dialog).findByText('Could not move it.')
    expect(io.move).not.toHaveBeenCalled()
  })

  it('keeps a checked chat that leaves the results visible and removable, and moves only what is listed', async () => {
    io.snapshot.mockResolvedValue({ exists: true, project_id: null, runtime_generation: 1, runtime_revision: 1 })
    const view = mount([row('c1', 'Budget'), row('c2', 'Roadmap')])
    check('Budget')
    check('Roadmap')

    // The query changes: Budget no longer matches.
    view.rerenderRows([row('c2', 'Roadmap')])
    expect(screen.getByRole('status').textContent).toBe('2 chats selected')
    const kept = screen.getByRole('checkbox', { name: 'Select Budget' })
    expect(kept.getAttribute('aria-checked')).toBe('true')

    fireEvent.click(kept)
    expect(screen.getByRole('status').textContent).toBe('1 chat selected')
    expect(screen.queryByRole('checkbox', { name: 'Select Budget' })).toBeNull()

    const dialog = await moveInto('Beta')
    expect(within(dialog).queryByText('Budget')).toBeNull()
    fireEvent.click(within(dialog).getByRole('button', { name: 'Move 1 chat' }))
    await within(dialog).findByRole('button', { name: 'Undo 1 move' })
    expect(io.move.mock.calls.map(call => call[1])).toEqual(['c2'])
  })

  it('cannot be dismissed while the moves are being written, then shows every result', async () => {
    io.snapshot.mockResolvedValue({ exists: true, project_id: null, runtime_generation: 1, runtime_revision: 1 })
    let release!: (ok: boolean) => void
    io.move.mockImplementationOnce(() => new Promise<boolean>(resolve => (release = resolve)))
    mount([row('c1', 'Budget'), row('c2', 'Roadmap')])
    check('Budget')
    check('Roadmap')
    const dialog = await moveInto('Beta')
    fireEvent.click(within(dialog).getByRole('button', { name: 'Move 2 chats' }))
    await waitFor(() => expect(io.move).toHaveBeenCalledTimes(1))

    const cancel = within(dialog).getByRole('button', { name: 'Cancel' })
    expect((cancel as HTMLButtonElement).disabled).toBe(true)
    fireEvent.click(cancel)
    fireEvent.keyDown(dialog, { code: 'Escape', key: 'Escape' })
    expect(screen.getByRole('dialog')).toBeTruthy()

    await act(async () => release(true))
    await within(dialog).findByRole('button', { name: 'Undo 2 moves' })
    expect(within(dialog).getAllByText('Moved')).toHaveLength(2)
  })
})
