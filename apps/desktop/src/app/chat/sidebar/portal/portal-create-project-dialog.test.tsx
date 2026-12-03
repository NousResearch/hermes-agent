// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type * as PortalProjectsSync from '@/store/portal-projects-sync'

const createPortalProjectSynced = vi.fn()
const deletePortalProjectSynced = vi.fn()

vi.mock('@/store/portal-projects-sync', async importOriginal => ({
  ...(await importOriginal<typeof PortalProjectsSync>()),
  createPortalProjectSynced: (...args: unknown[]) => createPortalProjectSynced(...args),
  deletePortalProjectSynced: (...args: unknown[]) => deletePortalProjectSynced(...args)
}))
vi.mock('@/store/notifications', () => ({ notify: vi.fn(), notifyError: vi.fn() }))

import { notify } from '@/store/notifications'
import {
  $portalAgentProjects,
  closePortalCreateProjectDialog,
  openPortalCreateProjectDialog,
  recordPortalBackendProjectSupport
} from '@/store/portal-projects'

import { PortalCreateProjectDialog } from './portal-create-project-dialog'

const owner = { connectionId: null, profile: 'default' }
const project = { backend: true, id: 'p_new', name: 'New' }

beforeEach(() => {
  window.localStorage.clear()
  $portalAgentProjects.set({})
  recordPortalBackendProjectSupport(owner, true)
  createPortalProjectSynced.mockReset()
  deletePortalProjectSynced.mockReset()
  vi.mocked(notify).mockClear()
})

afterEach(() => {
  closePortalCreateProjectDialog()
  cleanup()
})

async function createAndUndo(): Promise<void> {
  render(<PortalCreateProjectDialog />)
  openPortalCreateProjectDialog({ agentLabel: 'default', owner, session: { id: 's-1', title: 'Chat' } })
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
