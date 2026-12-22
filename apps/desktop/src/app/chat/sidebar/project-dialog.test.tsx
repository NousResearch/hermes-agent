import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import type * as Nanostores from 'nanostores'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { TooltipProvider } from '@/components/ui/tooltip'
import * as projectSources from '@/store/project-sources'

import { ProjectDialog } from './project-dialog'

afterEach(cleanup)

vi.mock('@/i18n', () => ({
  useI18n: () => ({
    t: {
      common: { cancel: 'Cancel', save: 'Save' },
      sidebar: {
        projects: {
          addFiles: 'Add files',
          addFolder: 'Add folder',
          addLink: 'Add link',
          addLinkConfirm: 'Confirm link',
          removeSource: 'Remove source',
          contextDesc: 'Context for new chats',
          contextPlaceholder: 'Project notes',
          contextTitle: 'Project context',
          create: 'Create',
          createDesc: 'Create a new project',
          createFailed: 'Failed to create project',
          createTitle: 'New project',
          foldersLabel: 'Folders',
          ideaGenerate: 'Generate',
          ideaGenerating: 'Generating…',
          ideaLabel: 'Idea',
          ideaPlaceholder: 'What are you building?',
          ideaShuffle: 'Shuffle ideas',
          namePlaceholder: 'Project name',
          noFolders: 'No folders yet',
          primaryBadge: 'Primary',
          removeFolder: 'Remove folder'
        }
      }
    }
  })
}))

// $projectDialog is a real nanostore atom in the app; recreate it here so
// useStore behaves identically without pulling in the rest of the projects
// store (backend calls, project list, etc.) which is irrelevant to the dialog
// interactions under test.
// vi.mock factories are hoisted above the rest of the file, so the atom must
// be created inside vi.hoisted to exist by the time the factory runs.
const { $newProjectDropPlacement, $projectDialog, addProjectFolders, createProject, enterProject, pickProjectFolders } =
  vi.hoisted(() => {
    const { atom } = require('nanostores') as typeof Nanostores

    return {
      // Where a "New project" DRAG armed its drop (null = plain click).
      $newProjectDropPlacement: atom<{ anchor: string; before?: null | string; dir: string } | null>(null),
      $projectDialog: atom<{
        description?: string
        mode: 'create' | 'rename' | 'add-folder' | 'edit-context'
        name?: string
        projectId?: string
        saveContext?: (description: string) => Promise<void>
      } | null>({
        mode: 'create'
      }),
      addProjectFolders: vi.fn(),
      createProject: vi.fn(),
      enterProject: vi.fn(),
      pickProjectFolders: vi.fn()
    }
  })

vi.mock('@/store/projects', () => ({
  $newProjectDropPlacement,
  $projectDialog,
  addProjectFolders,
  clearNewProjectDropPlacement: vi.fn(),
  closeProjectDialog: vi.fn(),
  createProject,
  enterProject,
  generateProjectIdea: vi.fn(),
  pickProjectFolders,
  renameProject: vi.fn()
}))

beforeEach(() => {
  vi.clearAllMocks()
  createProject.mockResolvedValue({ id: 'p_created' })
  addProjectFolders.mockResolvedValue(undefined)
  pickProjectFolders.mockResolvedValue(['/Users/test/my-folder'])
})

vi.mock('@/store/notifications', () => ({
  notifyError: vi.fn()
}))

vi.mock('@/lib/project-idea-templates', () => ({
  randomIdeaTemplates: () => [{ emoji: '🚀', idea: 'A rocket tracker', label: 'Rocket tracker' }]
}))

// Fill the create form and click Create once the form is actually submittable
// (creation requires a name + at least one folder, so the button stays
// disabled until both are in). Awaiting the enable also keeps an async submit
// from one test leaking into the next.
async function fillCreateForm() {
  fireEvent.change(screen.getByPlaceholderText('Project name'), { target: { value: 'Skunkworks' } })
  fireEvent.click(screen.getByRole('button', { name: 'Add folder' }))
  await screen.findByText('/Users/test/my-folder')

  const create = screen.getByRole('button', { name: 'Create' }) as HTMLButtonElement

  await waitFor(() => expect(create.disabled).toBe(false))
  fireEvent.click(create)
}

describe('ProjectDialog', () => {
  it('creates from the folder basename and enters the created project when the name is empty', async () => {
    render(<ProjectDialog />)

    fireEvent.click(screen.getByRole('button', { name: 'Add folder' }))

    await screen.findByDisplayValue('my-folder')
    fireEvent.click(screen.getByRole('button', { name: 'Create' }))

    await waitFor(() => {
      expect(createProject).toHaveBeenCalledWith(
        expect.objectContaining({ folders: ['/Users/test/my-folder'], name: 'my-folder' })
      )
      expect(enterProject).toHaveBeenCalledWith('p_created')
    })
  })

  it('keeps an explicit project name when a folder is selected', async () => {
    render(<ProjectDialog />)

    fireEvent.change(screen.getByPlaceholderText('Project name'), { target: { value: 'My project' } })
    fireEvent.click(screen.getByRole('button', { name: 'Add folder' }))

    await screen.findByRole('button', { name: 'Remove folder' })
    fireEvent.click(screen.getByRole('button', { name: 'Create' }))

    await waitFor(() => {
      expect(createProject).toHaveBeenCalledWith(expect.objectContaining({ name: 'My project' }))
    })
  })

  it('forwards an armed drag placement to createProject on submit', async () => {
    const { clearNewProjectDropPlacement, createProject } = vi.mocked(await import('@/store/projects'))
    const placement = { anchor: 'workspace', dir: 'center' }

    $newProjectDropPlacement.set(placement)
    render(<ProjectDialog />)
    await fillCreateForm()
    await waitFor(() => expect(createProject).toHaveBeenCalledOnce())
    expect(createProject).toHaveBeenCalledTimes(1)

    expect(createProject.mock.calls[0]?.[0]).toMatchObject({ dropPlacement: placement })

    // Closing the dialog clears the store's arm so no later create inherits it.
    // The clear rides the post-close effect, so wait for it to flush.
    await waitFor(() => expect(clearNewProjectDropPlacement).toHaveBeenCalled())
  })

  it('keeps the armed placement when the create FAILS, so a retry still lands where dropped', async () => {
    const { clearNewProjectDropPlacement, createProject } = vi.mocked(await import('@/store/projects'))
    const placement = { anchor: 'workspace', dir: 'right' }

    vi.mocked(createProject).mockClear()
    vi.mocked(clearNewProjectDropPlacement).mockClear()
    vi.mocked(createProject).mockRejectedValueOnce(new Error('gateway hiccup'))

    $newProjectDropPlacement.set(placement)
    render(<ProjectDialog />)
    await fillCreateForm()
    await waitFor(() => expect(createProject).toHaveBeenCalledOnce())

    // The failed attempt consumed nothing and closed nothing — the dialog
    // stays open for a retry with the placement intact.
    expect(clearNewProjectDropPlacement).not.toHaveBeenCalled()
    expect(createProject.mock.calls[0]?.[0]).toMatchObject({ dropPlacement: placement })

    // Retry succeeds → forwards the SAME placement.
    await fillCreateForm()
    await waitFor(() => expect(createProject).toHaveBeenCalledTimes(2))
    expect(createProject.mock.calls[1]?.[0]).toMatchObject({ dropPlacement: placement })
  })

  it('sends no placement when opened by a plain click', async () => {
    const { createProject } = vi.mocked(await import('@/store/projects'))

    vi.mocked(createProject).mockClear()
    $newProjectDropPlacement.set(null)
    render(<ProjectDialog />)
    await fillCreateForm()
    await waitFor(() => expect(createProject).toHaveBeenCalledOnce())

    expect(createProject.mock.calls[0]?.[0]).toMatchObject({ dropPlacement: undefined })
  })
})

describe('ProjectDialog add-folder mode (#68741)', () => {
  it('submits every folder from one multi-select pick in a single submit beat', async () => {
    const { addProjectFolders, closeProjectDialog } = vi.mocked(await import('@/store/projects'))

    pickProjectFolders.mockResolvedValue(['/work/alpha', '/work/beta', '/work/gamma'])
    $projectDialog.set({ mode: 'add-folder', name: 'Skunkworks', projectId: 'p_1' })

    render(<ProjectDialog />)
    fireEvent.click(screen.getByRole('button', { name: 'Add folder' }))

    await waitFor(() => expect(addProjectFolders).toHaveBeenCalledOnce())
    expect(addProjectFolders).toHaveBeenCalledWith('p_1', ['/work/alpha', '/work/beta', '/work/gamma'])
    // One submit beat closes the dialog once on success.
    await waitFor(() => expect(closeProjectDialog).toHaveBeenCalledOnce())
  })

  it('keeps the dialog open when nothing is picked (cancelled picker)', async () => {
    const { addProjectFolders, closeProjectDialog } = vi.mocked(await import('@/store/projects'))

    pickProjectFolders.mockResolvedValue([])
    $projectDialog.set({ mode: 'add-folder', name: 'Skunkworks', projectId: 'p_1' })

    render(<ProjectDialog />)
    fireEvent.click(screen.getByRole('button', { name: 'Add folder' }))

    await waitFor(() => expect(pickProjectFolders).toHaveBeenCalledOnce())
    expect(addProjectFolders).not.toHaveBeenCalled()
    expect(closeProjectDialog).not.toHaveBeenCalled()
  })
})

it('clears the existing project note through the shared editor', async () => {
  const saveContext = vi.fn(async () => {})
  $projectDialog.set({ description: 'Old notes', mode: 'edit-context', projectId: 'project', saveContext })

  try {
    render(<ProjectDialog />)

    const note = screen.getByRole('textbox', { name: 'Project context' })
    expect((note as HTMLTextAreaElement).value).toBe('Old notes')
    fireEvent.change(note, { target: { value: '' } })
    fireEvent.click(screen.getByRole('button', { name: 'Save' }))
    await waitFor(() => expect(saveContext).toHaveBeenCalledWith(''))
  } finally {
    cleanup()
    $projectDialog.set(null)
  }
})


it('adds Word, Excel and a link to project context and restores them when reopened', async () => {
  const pick = vi.spyOn(projectSources, 'pickProjectSourceFiles').mockResolvedValue(['/work/spec.docx', '/work/estimate.xlsx'])
  const saveContext = vi.fn(async () => {})
  const open = () => $projectDialog.set({ description: 'Project rules', mode: 'edit-context', projectId: 'sources-demo', saveContext })
  projectSources.setProjectSources('sources-demo', [])

  try {
    open()
    const view = render(<TooltipProvider><ProjectDialog /></TooltipProvider>)
    fireEvent.click(screen.getByRole('button', { name: 'Add files' }))
    await screen.findByText('spec.docx')
    await screen.findByText('estimate.xlsx')
    fireEvent.click(screen.getByRole('button', { name: 'Add link' }))
    fireEvent.change(screen.getByRole('textbox', { name: 'Add link' }), { target: { value: 'https://github.com/example/project' } })
    fireEvent.click(screen.getByRole('button', { name: 'Confirm link' }))
    fireEvent.click(screen.getByRole('button', { name: 'Save' }))

    await waitFor(() => expect(projectSources.projectSourcesFor('sources-demo')).toHaveLength(3))
    expect(saveContext).toHaveBeenCalledWith('Project rules')
    view.unmount()
    open()
    render(<TooltipProvider><ProjectDialog /></TooltipProvider>)
    await screen.findByText('estimate.xlsx')
    expect(screen.getByText('github.com/example/project')).toBeTruthy()
  } finally {
    cleanup()
    $projectDialog.set(null)
    projectSources.setProjectSources('sources-demo', [])
    pick.mockRestore()
  }
})
