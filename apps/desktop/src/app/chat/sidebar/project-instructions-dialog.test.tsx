import type { ProjectInstructionFolder, ProjectInstructionsResult } from '@hermes/shared'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $apiRequestLocalMode } from '@/api/client'
import { $primaryGatewayRoute } from '@/store/gateway-primary-route'
import { $profileRemoteOverrides, $profileRouteFacts, refreshMovedProfileRoutes } from '@/store/profile-remote-override'
import {
  dropInstructionDraft,
  forgetInstructionDrafts,
  instructionDraftSlot,
  keepInstructionDraft,
  readInstructionDraft
} from '@/store/project-instruction-drafts'
import type * as ProjectInstructionsStore from '@/store/project-instructions'
import {
  closeProjectInstructions,
  openProjectInstructions,
  projectInstructionsOwner
} from '@/store/project-instructions'

import { ProjectInstructionsDialog } from './project-instructions-dialog'

const { loadProjectInstructions, saveProjectInstructions } = vi.hoisted(() => ({
  loadProjectInstructions: vi.fn(),
  saveProjectInstructions: vi.fn()
}))

vi.mock('@/store/project-instructions', async importOriginal => ({
  ...(await importOriginal<typeof ProjectInstructionsStore>()),
  loadProjectInstructions,
  saveProjectInstructions
}))

vi.mock('@/store/notifications', () => ({ notifyError: vi.fn() }))

vi.mock('@/i18n', async () => {
  const { enProjectInstructions } = await import('@/i18n/en_project_instructions')
  const t = { common: { save: 'Save' }, sidebar: { projects: { instructions: enProjectInstructions } } }

  return { useI18n: () => ({ t }) }
})

afterEach(() => {
  act(() => closeProjectInstructions())
  cleanup()
})

beforeEach(() => {
  vi.clearAllMocks()
})

const folder = (path: string, content: string, revision: string): ProjectInstructionFolder => ({
  editable: { content, exists: true, path: `${path}/.hermes.md`, revision, symlink: false },
  exists: true,
  path,
  primary: false,
  sources: []
})

const result = (...folders: ProjectInstructionFolder[]): ProjectInstructionsResult => ({ conflict: false, folders })

function deferred<T>() {
  let resolve!: (value: T) => void
  const promise = new Promise<T>(r => (resolve = r))

  return { promise, resolve }
}

// The dialog portals into the body, outside the render container.
let page: HTMLElement

const renderDialog = () => {
  page = render(<ProjectInstructionsDialog />).baseElement
}

const folderCard = (path: string) => page.querySelector(`[data-instruction-folder="${path}"]`)

const editorFor = (path: string) => page.querySelector<HTMLElement>(`[data-instruction-editor="${path}/.hermes.md"]`)!

const textareaFor = (path: string) => within(editorFor(path)).getByRole('textbox') as HTMLTextAreaElement

describe('ProjectInstructionsDialog', () => {
  it('drops a read that finishes after the dialog moved on to another project', async () => {
    const alpha = deferred<ProjectInstructionsResult>()
    const beta = deferred<ProjectInstructionsResult>()
    loadProjectInstructions.mockImplementation((id: string) => (id === 'p_alpha' ? alpha.promise : beta.promise))
    renderDialog()

    act(() => openProjectInstructions({ id: 'p_alpha', name: 'Alpha' }))
    act(() => closeProjectInstructions())
    act(() => openProjectInstructions({ id: 'p_beta', name: 'Beta' }))

    await act(async () => alpha.resolve(result(folder('/srv/alpha', 'alpha rules', 'ra'))))
    expect(folderCard('/srv/alpha')).toBeNull()
    expect(screen.getByText('Reading instructions…')).toBeTruthy()

    await act(async () => beta.resolve(result(folder('/srv/beta', 'beta rules', 'rb'))))
    expect(folderCard('/srv/beta')).toBeTruthy()
    expect(folderCard('/srv/alpha')).toBeNull()
  })

  it('does not refresh the old project when a save finishes after switching', async () => {
    const saved = deferred<ProjectInstructionFolder['editable']>()
    saveProjectInstructions.mockReturnValueOnce(saved.promise)
    loadProjectInstructions.mockImplementation(async id => result(folder(`/${id}`, id, 'v1')))
    renderDialog()
    act(() => openProjectInstructions({ id: 'alpha', name: 'Alpha' }))
    await screen.findByText('/alpha')
    fireEvent.change(textareaFor('/alpha'), { target: { value: 'mine' } })
    fireEvent.click(within(editorFor('/alpha')).getByRole('button', { name: 'Save' }))
    act(() => openProjectInstructions({ id: 'beta', name: 'Beta' }))
    await screen.findByText('/beta')
    await act(async () => saved.resolve(folder('/alpha', 'mine', 'v2').editable))
    expect(folderCard('/alpha')).toBeNull()
    expect(textareaFor('/beta').value).toBe('beta')
  })

  it("keeps another folder's unsaved draft when a save refreshes the project", async () => {
    loadProjectInstructions
      .mockResolvedValueOnce(result(folder('/a', 'a v1', 'ra1'), folder('/b', 'b v1', 'rb1')))
      // After A's save: A has its new text, and B was changed on disk by someone else.
      .mockResolvedValueOnce(result(folder('/a', 'a v2', 'ra2'), folder('/b', 'b outside', 'rb2')))
    saveProjectInstructions.mockResolvedValueOnce({
      content: 'a v2',
      exists: true,
      path: '/a/.hermes.md',
      revision: 'ra2',
      symlink: false
    })
    renderDialog()
    act(() => openProjectInstructions({ id: 'p', name: 'P' }))
    await screen.findByText('/b')

    fireEvent.change(textareaFor('/b'), { target: { value: 'b draft' } })
    fireEvent.change(textareaFor('/a'), { target: { value: 'a v2' } })
    fireEvent.click(within(editorFor('/a')).getByRole('button', { name: 'Save' }))

    await waitFor(() => expect(loadProjectInstructions).toHaveBeenCalledTimes(2))
    await waitFor(() => expect(textareaFor('/a').value).toBe('a v2'))
    expect(saveProjectInstructions).toHaveBeenCalledWith('p', '/a', 'a v2', 'ra1', undefined)
    // B's work survives, and it is told the file moved under it instead of silently losing the edit.
    expect(textareaFor('/b').value).toBe('b draft')
    expect(editorFor('/b').querySelector('[data-slot="instructions-stale"]')).toBeTruthy()

    // An unsuccessful reload must not discard the draft or dismiss the conflict.
    loadProjectInstructions
      .mockReset()
      .mockRejectedValueOnce(new Error('offline'))
      .mockResolvedValueOnce(result(folder('/a', 'a v2', 'ra2'), folder('/b', 'b outside', 'rb2')))
    await act(async () => {
      fireEvent.click(within(editorFor('/b')).getByRole('button', { name: 'Reload' }))
    })
    expect(textareaFor('/b').value).toBe('b draft')
    // Reload is the explicit choice to take the disk version.
    fireEvent.click(within(editorFor('/b')).getByRole('button', { name: 'Reload' }))
    await waitFor(() => expect(textareaFor('/b').value).toBe('b outside'))
    expect(editorFor('/b').querySelector('[data-slot="instructions-stale"]')).toBeNull()
  })
})

describe('ProjectInstructionsDialog unsaved drafts', () => {
  // Disk state per (profile, project): what the owner's backend would answer.
  let disk: Record<string, ProjectInstructionsResult>

  beforeEach(() => {
    disk = {}
    loadProjectInstructions.mockImplementation(async (id: string, owner?: { profile: string }) => {
      const answer = disk[`${owner?.profile ?? '(active)'}:${id}`]

      if (!answer) {
        throw new Error(`no fixture for ${owner?.profile}:${id}`)
      }

      return answer
    })
  })

  const work = { connectionId: 'box', profile: 'work' }

  const open = async (id: string, path: string, owner?: ProjectInstructionsStore.ProjectInstructionsOwner) => {
    act(() => openProjectInstructions({ id, name: id }, owner))
    await waitFor(() => expect(editorFor(path)).toBeTruthy())
  }

  const type = (path: string, value: string) => fireEvent.change(textareaFor(path), { target: { value } })

  it('does not reopen a dismissed dialog when its route arrives', async () => {
    const prior = $profileRouteFacts.get()
    const route = { local: 'local', missing: 'local', unprofiledLocal: 'primary' } as const
    const read = Promise.withResolvers<{ instructionsRoute: typeof route }>()

    vi.stubGlobal('hermesDesktop', { getConnectionConfig: () => read.promise })
    try {
      renderDialog()
      act(() => openProjectInstructions({ id: 'late', name: 'Late' }, projectInstructionsOwner('local', 'late')))
      act(() => closeProjectInstructions())
      await act(async () => read.resolve({ instructionsRoute: route }))
      expect(loadProjectInstructions).not.toHaveBeenCalled()
      expect(screen.queryByRole('dialog')).toBeNull()
    } finally {
      vi.unstubAllGlobals()
      $profileRouteFacts.set(prior)
    }
  })

  it('does not restore local text on a remote override with the same disk revision and no rail', async () => {
    const prior = $profileRouteFacts.get()
    const overrides = $profileRemoteOverrides.get()
    const local = { local: 'local', missing: 'local', unprofiledLocal: 'local' } as const
    const remote = { ...local, local: 'override', missing: 'override' } as const
    let target: typeof local | typeof remote = local

    vi.stubGlobal('hermesDesktop', { getConnectionConfig: async () => ({ instructionsRoute: target }) })
    disk['move:p_move'] = result(folder('/move', 'same rules', 'r1'))
    try {
      renderDialog()
      const reopen = () => open('p_move', '/move', projectInstructionsOwner(null, 'move'))

      await reopen()
      type('/move', 'local only')
      act(() => closeProjectInstructions())
      target = remote
      await act(async () => refreshMovedProfileRoutes())
      await reopen()
      expect(textareaFor('/move').value).toBe('same rules')
      act(() => closeProjectInstructions())
      target = local
      await act(async () => refreshMovedProfileRoutes())
      await reopen()
      expect(textareaFor('/move').value).toBe('local only')
    } finally {
      vi.unstubAllGlobals()
      $profileRouteFacts.set(prior)
      $profileRemoteOverrides.set(overrides)
    }
  })

  it('waits for the machine before opening and reuses the draft after the rail loads', async () => {
    const prior = $profileRouteFacts.get()
    const route = { local: 'override', missing: 'override', unprofiledLocal: 'primary' } as const
    const read = Promise.withResolvers<{ instructionsRoute: typeof route }>()
    const getConnectionConfig = vi.fn(() => read.promise)

    vi.stubGlobal('hermesDesktop', { getConnectionConfig })
    disk['cold:p_cold'] = result(folder('/cold', 'rules', 'r1'))
    try {
      renderDialog()
      act(() =>
        openProjectInstructions(
          { id: 'p_cold', name: 'Cold' },
          { ...projectInstructionsOwner(null, 'cold'), window: true }
        )
      )
      expect(loadProjectInstructions).not.toHaveBeenCalled()
      expect(getConnectionConfig).toHaveBeenCalledWith('cold')
      await act(async () => read.resolve({ instructionsRoute: route }))
      await waitFor(() => expect(editorFor('/cold')).toBeTruthy())
      type('/cold', 'draft before rail')
      act(() => closeProjectInstructions())
      $profileRouteFacts.set({ routes: { cold: route } })
      await open('p_cold', '/cold', projectInstructionsOwner('local', 'cold'))
      expect(textareaFor('/cold').value).toBe('draft before rail')
    } finally {
      vi.unstubAllGlobals()
      $profileRouteFacts.set(prior)
    }
  })

  it("keeps an explicit owner's draft across Escape, switching and remount, and only for that owner", async () => {
    disk['work:p_esc'] = result(folder('/esc', 'disk rules', 'r1'))
    disk['home:p_esc'] = result(folder('/esc', 'home rules', 'h1'))
    disk['work:p_other'] = result(folder('/other', 'other rules', 'o1'))
    disk['(active):p_esc'] = result(folder('/esc', 'active rules', 'a1'))
    renderDialog()

    await open('p_esc', '/esc', work)
    type('/esc', 'my unsaved rules')
    fireEvent.keyDown(textareaFor('/esc'), { key: 'Escape' })
    await waitFor(() => expect(folderCard('/esc')).toBeNull())

    await open('p_esc', '/esc', work)
    expect(textareaFor('/esc').value).toBe('my unsaved rules')

    // Switching to another project and back, then a remount of the whole dialog.
    await open('p_other', '/other', work)
    expect(textareaFor('/other').value).toBe('other rules')
    await open('p_esc', '/esc', work)
    expect(textareaFor('/esc').value).toBe('my unsaved rules')
    cleanup()
    renderDialog()
    await open('p_esc', '/esc', work)
    expect(textareaFor('/esc').value).toBe('my unsaved rules')
    expect(editorFor('/esc').querySelector('[data-slot="instructions-stale"]')).toBeNull()

    // Same project id and folder under another agent, or with no explicit owner: never this draft.
    await open('p_esc', '/esc', { connectionId: 'box', profile: 'home' })
    expect(textareaFor('/esc').value).toBe('home rules')
    await open('p_esc', '/esc', { connectionId: 'other-box', profile: 'work' })
    expect(textareaFor('/esc').value).toBe('disk rules')
    act(() => closeProjectInstructions())
    await open('p_esc', '/esc')
    expect(textareaFor('/esc').value).toBe('active rules')
  })

  it('a restored draft stays revision-checked; save and Reload clear only their own draft', async () => {
    disk['work:p_rev'] = result(folder('/x', 'x v1', 'rx1'), folder('/y', 'y v1', 'ry1'))
    renderDialog()
    await open('p_rev', '/x', work)
    type('/x', 'x draft')
    type('/y', 'y draft')
    act(() => closeProjectInstructions())

    // Y changed on disk while the dialog was closed.
    disk['work:p_rev'] = result(folder('/x', 'x v1', 'rx1'), folder('/y', 'y outside', 'ry2'))
    await open('p_rev', '/x', work)
    expect(textareaFor('/y').value).toBe('y draft')
    expect(editorFor('/y').querySelector('[data-slot="instructions-stale"]')).toBeTruthy()

    // Saving X is checked against the revision the draft came from and clears only X's draft.
    saveProjectInstructions.mockImplementationOnce(async () => {
      disk['work:p_rev'] = result(folder('/x', 'x draft', 'rx2'), folder('/y', 'y outside', 'ry2'))
      return folder('/x', 'x draft', 'rx2').editable
    })
    fireEvent.click(within(editorFor('/x')).getByRole('button', { name: 'Save' }))
    await waitFor(() => expect(editorFor('/x').querySelector('[data-slot="instructions-saved"]')).toBeTruthy())
    expect(saveProjectInstructions).toHaveBeenCalledWith('p_rev', '/x', 'x draft', 'rx1', work)

    disk['work:p_rev'] = result(folder('/x', 'x outside', 'rx3'), folder('/y', 'y outside', 'ry2'))
    act(() => closeProjectInstructions())
    await open('p_rev', '/x', work)
    expect(textareaFor('/x').value).toBe('x outside')
    expect(textareaFor('/y').value).toBe('y draft')

    // Reload is the explicit choice to take the disk text: Y's draft is gone after that.
    await act(async () => {
      fireEvent.click(within(editorFor('/y')).getByRole('button', { name: 'Reload' }))
    })
    await waitFor(() => expect(textareaFor('/y').value).toBe('y outside'))
    act(() => closeProjectInstructions())
    await open('p_rev', '/x', work)
    expect(textareaFor('/y').value).toBe('y outside')
    expect(editorFor('/y').querySelector('[data-slot="instructions-stale"]')).toBeNull()
  })

  it('does not let a late undo or save erase a replacement draft with the same revision', () => {
    const old = instructionDraftSlot(work, 'p', '/x')
    forgetInstructionDrafts('box', 'work')
    const next = instructionDraftSlot(work, 'p', '/x')
    const draft = { base: { content: '', revision: '' }, content: 'new' }
    keepInstructionDraft(next, draft)
    dropInstructionDraft(old, '', 'new')
    dropInstructionDraft(old, '')
    expect(readInstructionDraft(next)).toEqual(draft)
  })

  it('a deleted or recreated agent and a replaced connection never reopen old drafts, even from editors still open', async () => {
    const home = { connectionId: 'box', profile: 'home' }
    disk['home:p_keep'] = result(folder('/keep', 'home rules', 'k1'))
    disk['work:p_life'] = result(folder('/life', 'old agent rules', 'l1'))
    renderDialog()
    await open('p_keep', '/keep', home)
    type('/keep', 'home draft')
    await open('p_life', '/life', work)
    type('/life', 'old agent draft')

    // The agent is deleted and created again under the same name while its editor is still open;
    // a keystroke (or any late callback) from that editor must not keep text for the new agent.
    disk['work:p_life'] = result(folder('/life', 'new agent rules', 'n1'))
    act(() => forgetInstructionDrafts('box', 'work'))
    expect(screen.queryByRole('dialog')).toBeNull()
    await open('p_life', '/life', work)
    expect(textareaFor('/life').value).toBe('new agent rules')
    expect(editorFor('/life').querySelector('[data-slot="instructions-stale"]')).toBeNull()

    // Another agent's draft is untouched, and the new agent keeps drafts as usual.
    type('/life', 'new agent draft')
    await open('p_keep', '/keep', home)
    expect(textareaFor('/keep').value).toBe('home draft')
    await open('p_life', '/life', work)
    expect(textareaFor('/life').value).toBe('new agent draft')

    // The connection is removed or pointed elsewhere: every agent's drafts on it go, the local
    // machine's stay.
    disk['work:p_local'] = result(folder('/local', 'local rules', 'x1'))
    await open('p_local', '/local', { connectionId: 'local', profile: 'work' })
    type('/local', 'local draft')
    forgetInstructionDrafts('box')
    await open('p_keep', '/keep', home)
    expect(textareaFor('/keep').value).toBe('home rules')
    await open('p_life', '/life', work)
    expect(textareaFor('/life').value).toBe('new agent rules')
    await open('p_local', '/local', { connectionId: 'local', profile: 'work' })
    expect(textareaFor('/local').value).toBe('local draft')
  })

  it("one remote-override agent keeps one draft from the classic window and the agents rail, apart from this machine's", async () => {
    $apiRequestLocalMode.set(true)
    $primaryGatewayRoute.set({ connectionId: null, mode: 'local' })
    $profileRemoteOverrides.set({ ops: { host: 'box.example', url: 'https://box.example' } })
    disk['ops:p_ovr'] = result(folder('/ovr', 'remote rules', 'o1'))
    disk['home:p_ovr'] = result(folder('/ovr', 'local rules', 'l1'))
    renderDialog()

    try {
      // The classic window reaches `ops` untagged; the rail names it 'local', which Electron
      // delegates to the same override. Both are the remote machine.
      await open('p_ovr', '/ovr', projectInstructionsOwner(null, 'ops'))
      type('/ovr', 'remote draft')
      await open('p_ovr', '/ovr', projectInstructionsOwner('local', 'ops'))
      expect(textareaFor('/ovr').value).toBe('remote draft')

      // This machine's own agent never sees it, and forgetting it leaves the remote draft alone.
      await open('p_ovr', '/ovr', projectInstructionsOwner('local', 'home'))
      expect(textareaFor('/ovr').value).toBe('local rules')
      act(() => forgetInstructionDrafts('local'))
      await open('p_ovr', '/ovr', projectInstructionsOwner(null, 'ops'))
      expect(textareaFor('/ovr').value).toBe('remote draft')
    } finally {
      $profileRemoteOverrides.set({})
      $primaryGatewayRoute.set({ connectionId: null, mode: null })
      $apiRequestLocalMode.set(false)
    }
  })
})
