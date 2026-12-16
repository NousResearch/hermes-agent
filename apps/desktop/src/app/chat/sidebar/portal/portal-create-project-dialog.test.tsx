// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type * as PortalProjectsSync from '@/store/portal-projects-sync'
import type * as ProjectsStore from '@/store/projects'

const createPortalProjectSynced = vi.fn()
const deletePortalProjectSynced = vi.fn()

vi.mock('@/store/portal-projects-sync', async importOriginal => ({
  ...(await importOriginal<typeof PortalProjectsSync>()),
  createPortalProjectSynced: (...args: unknown[]) => createPortalProjectSynced(...args),
  deletePortalProjectSynced: (...args: unknown[]) => deletePortalProjectSynced(...args)
}))
vi.mock('@/store/notifications', () => ({ notify: vi.fn(), notifyError: vi.fn() }))

const pickProjectFolder = vi.fn(async (_owner?: unknown): Promise<null | string> => null)

vi.mock('@/store/projects', async importOriginal => ({
  ...(await importOriginal<typeof ProjectsStore>()),
  pickProjectFolder: (owner?: unknown) => pickProjectFolder(owner)
}))

import type { SessionInfo } from '@/hermes'
import { notify } from '@/store/notifications'
import {
  $portalAgentProjects,
  closePortalCreateProjectDialog,
  openPortalCreateProjectDialog,
  type PortalCreateProjectRequest,
  recordPortalBackendProjectSupport
} from '@/store/portal-projects'
import { $sessions } from '@/store/session'

import { PortalCreateProjectDialog } from './portal-create-project-dialog'

const owner = { connectionId: null, profile: 'default' }
const project = { backend: true, id: 'p_new', name: 'New' }

beforeEach(() => {
  window.localStorage.clear()
  $portalAgentProjects.set({})
  $sessions.set([])
  recordPortalBackendProjectSupport(owner, true)
  createPortalProjectSynced.mockReset()
  deletePortalProjectSynced.mockReset()
  vi.mocked(notify).mockClear()
})

afterEach(() => {
  closePortalCreateProjectDialog()
  cleanup()
})

async function createAndUndo(request: Partial<PortalCreateProjectRequest> = {}): Promise<void> {
  render(<PortalCreateProjectDialog />)
  openPortalCreateProjectDialog({ agentLabel: 'default', owner, session: { id: 's-1', title: 'Chat' }, ...request })
  fireEvent.change(await screen.findByRole('textbox'), { target: { value: 'New' } })
  fireEvent.submit(screen.getByRole('textbox').closest('form')!)
  await waitFor(() => expect(notify).toHaveBeenCalled())
  const toast = vi.mocked(notify).mock.calls.at(-1)?.[0] as { action: { onClick: () => void } }
  toast.action.onClick()
}

// The dialog never moved the chat when the assignment was refused (another device may have filed it
// since): Undo must not write the chat's old membership over that.
it('Undo only deletes the new project when the chat was not moved into it', async () => {
  createPortalProjectSynced.mockResolvedValue({ moveRefused: true, previousProjectId: undefined, project })

  await createAndUndo()

  expect(deletePortalProjectSynced).toHaveBeenCalledWith(owner, project, undefined)
})

it('Undo returns the chat when it was moved into the new project', async () => {
  createPortalProjectSynced.mockResolvedValue({ previousProjectId: undefined, project })

  await createAndUndo()

  expect(deletePortalProjectSynced).toHaveBeenCalledWith(owner, project, expect.objectContaining({ sessionId: 's-1' }))
})

// The chat header and tab menus have no owner route; their dialog must still find the chat's own
// (connection-tagged) row, or Undo would reset its membership instead of restoring it.
it('Undo restores the stored filing of a chat opened from a menu without an owner route', async () => {
  $sessions.set([
    { connection_id: 'remote-b', id: 's-1', profile: 'default', project_id: 'p_old', started_at: 1 } as SessionInfo
  ])
  createPortalProjectSynced.mockResolvedValue({ previousProjectId: undefined, project })

  await createAndUndo({ unrouted: true })

  expect(deletePortalProjectSynced).toHaveBeenCalledWith(
    owner,
    project,
    expect.objectContaining({ previousStoredProjectId: 'p_old', sessionId: 's-1' })
  )
})

// The folder belongs on the machine whose menu opened the dialog, not the window's primary (HADESK-814).
it("browses the folder picker as the agent's own machine and profile", async () => {
  const remote = { connectionId: 'box-b', profile: 'work' }
  recordPortalBackendProjectSupport(remote, true)
  render(<PortalCreateProjectDialog />)
  openPortalCreateProjectDialog({ agentLabel: 'work', owner: remote })

  fireEvent.click(await screen.findByRole('button', { name: /attach folder/i }))

  await waitFor(() => expect(pickProjectFolder).toHaveBeenCalledWith(remote))
})
