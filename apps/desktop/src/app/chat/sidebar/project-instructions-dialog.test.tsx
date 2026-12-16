import type { ProjectInstructionFolder, ProjectInstructionsResult } from '@hermes/shared'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type * as ProjectInstructionsStore from '@/store/project-instructions'
import { closeProjectInstructions, openProjectInstructions } from '@/store/project-instructions'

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
