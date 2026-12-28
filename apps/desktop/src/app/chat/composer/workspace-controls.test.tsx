import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $approvalModes } from '@/store/approval-mode'
import { $projectTree, $startWorkSessionRequest } from '@/store/projects'
import { $currentCwd, $gatewayState } from '@/store/session'
const setApprovalModeForOwner = vi.hoisted(() => vi.fn(async () => {}))
const openProjectRename = vi.hoisted(() => vi.fn())
const openProjectAddFolder = vi.hoisted(() => vi.fn())
const setActiveProject = vi.hoisted(() => vi.fn(async () => {}))
const refreshProjectTree = vi.hoisted(() => vi.fn(async () => {}))
const scanAndRecordRepos = vi.hoisted(() => vi.fn(async () => {}))

vi.mock('@/store/approval-mode', async importOriginal => {
  const actual = await importOriginal<Record<string, unknown>>()

  return {
    ...actual,
    setApprovalModeForOwner
  }
})

vi.mock('@/store/projects', async importOriginal => {
  const actual = await importOriginal<Record<string, unknown>>()

  return {
    ...actual,
    openProjectAddFolder,
    openProjectRename,
    refreshProjectTree,
    scanAndRecordRepos,
    setActiveProject
  }
})

import { ComposerWorkspaceControls } from './workspace-controls'

describe('ComposerWorkspaceControls', () => {
  beforeEach(() => {
    setApprovalModeForOwner.mockClear()
    openProjectRename.mockClear()
    openProjectAddFolder.mockClear()
    setActiveProject.mockClear()
    refreshProjectTree.mockClear()
    scanAndRecordRepos.mockClear()
    $currentCwd.set('/home/user/hermes-desktop')
    $gatewayState.set('open')
    $approvalModes.set({ 'local::default': 'smart' })
    $projectTree.set([
      {
        id: 'proj-1',
        label: 'Hermes Desktop',
        path: '/home/user/hermes-desktop',
        repos: [],
        sessionCount: 3
      },
      {
        id: 'proj-2',
        label: 'Docs Site',
        path: '/home/user/docs-site',
        repos: [],
        sessionCount: 1
      }
    ])
  })

  afterEach(() => {
    cleanup()
    $projectTree.set([])
    $startWorkSessionRequest.set(null)
    $currentCwd.set('')
    $approvalModes.set({})
  })

  it('shows active project name and lets the user switch to another project via onChangeCwd', async () => {
    const onChangeCwd = vi.fn(async () => {})

    render(
      <ComposerWorkspaceControls
        busy={false}
        cwd="/home/user/hermes-desktop"
        disabled={false}
        onChangeCwd={onChangeCwd}
        profile="default"
        sessionId="sess-1"
      />
    )

    const trigger = screen.getByTestId('composer-project-pill')
    expect(trigger.textContent).toContain('Hermes Desktop')

    fireEvent.pointerDown(trigger, { button: 0, ctrlKey: false })
    fireEvent.click(await screen.findByRole('menuitem', { name: 'Docs Site' }))

    await waitFor(() => expect(onChangeCwd).toHaveBeenCalledWith('/home/user/docs-site', 'sess-1'))
  })

  it('leaves out the folder of an archived project', async () => {
    $projectTree.set([
      ...$projectTree.get(),
      {
        id: '/home/user/retired',
        inArchivedProject: true,
        isAuto: true,
        label: 'retired',
        path: '/home/user/retired',
        repos: [],
        sessionCount: 1
      }
    ])
    render(
      <ComposerWorkspaceControls busy={false} cwd="/home/user/hermes-desktop" disabled={false} onChangeCwd={vi.fn()} />
    )

    fireEvent.pointerDown(screen.getByTestId('composer-project-pill'), { button: 0, ctrlKey: false })
    expect(await screen.findByRole('menuitem', { name: 'Docs Site' })).toBeTruthy()
    expect(screen.queryByRole('menuitem', { name: 'retired' })).toBeNull()
  })

  it('shows current approval mode and changes it for the active profile', async () => {
    $approvalModes.set({ 'local::ops': 'manual' })
    render(<ComposerWorkspaceControls busy={false} cwd="/home/user/hermes-desktop" disabled={false} profile="ops" />)

    const trigger = screen.getByTestId('composer-approval-pill')
    expect(trigger.textContent).toContain('Manual')

    fireEvent.pointerDown(trigger, { button: 0, ctrlKey: false })
    fireEvent.click(await screen.findByRole('menuitemradio', { name: /Smart/i }))

    await waitFor(() => expect(setApprovalModeForOwner).toHaveBeenCalledWith(expect.any(Function), { connectionId: null, profile: 'ops' }, 'smart'))
  })

  it('labels an agent whose mode has not been read Unknown, never Smart', () => {
    // Nothing read for this agent, or its gateway went away and the read was dropped.
    $approvalModes.set({})
    render(<ComposerWorkspaceControls busy={false} cwd="/home/user/hermes-desktop" disabled={false} profile="ops" />)

    const trigger = screen.getByTestId('composer-approval-pill')
    expect(trigger.textContent).toContain('Unknown')
    expect(trigger.textContent).not.toContain('Smart')
  })

  it('offers Rename and Add folder for the active explicit project', async () => {
    render(<ComposerWorkspaceControls busy={false} cwd="/home/user/hermes-desktop" disabled={false} />)

    fireEvent.pointerDown(screen.getByTestId('composer-project-pill'), { button: 0, ctrlKey: false })
    fireEvent.click(await screen.findByRole('menuitem', { name: 'Rename…' }))
    expect(openProjectRename).toHaveBeenCalledWith({ id: 'proj-1', name: 'Hermes Desktop' })

    fireEvent.pointerDown(screen.getByTestId('composer-project-pill'), { button: 0, ctrlKey: false })
    fireEvent.click(await screen.findByRole('menuitem', { name: 'Add folder' }))
    expect(openProjectAddFolder).toHaveBeenCalledWith({ id: 'proj-1', name: 'Hermes Desktop' })
  })

  it('lazily refreshes the project tree and triggers repo discovery on open when empty', async () => {
    $projectTree.set([])
    render(<ComposerWorkspaceControls busy={false} cwd="/home/user/hermes-desktop" disabled={false} />)

    fireEvent.pointerDown(screen.getByTestId('composer-project-pill'), { button: 0, ctrlKey: false })
    expect(refreshProjectTree).toHaveBeenCalledTimes(1)
    await waitFor(() => expect(scanAndRecordRepos).toHaveBeenCalledTimes(1))
  })

  it('stays visible as Home on folderless chats, disables path actions, and lets the user pick a project', async () => {
    $currentCwd.set('')
    const onChangeCwd = vi.fn(async () => {})

    render(<ComposerWorkspaceControls busy={false} cwd="" disabled={false} onChangeCwd={onChangeCwd} sessionId="s-home" />)

    const trigger = screen.getByTestId('composer-project-pill')
    expect(trigger.textContent).toContain('Home')

    fireEvent.pointerDown(trigger, { button: 0, ctrlKey: false })
    const homeItem = await screen.findByRole('menuitem', { name: 'Home' })
    expect(screen.getByRole('menuitem', { name: 'Copy path' }).getAttribute('aria-disabled')).toBe('true')
    expect(screen.getByRole('menuitem', { name: 'Reveal in filetree' }).getAttribute('aria-disabled')).toBe('true')

    // Selecting Home while already Home is a no-op (does not spawn a duplicate Home tab).
    fireEvent.click(homeItem)
    expect($startWorkSessionRequest.get()).toBeNull()

    fireEvent.pointerDown(trigger, { button: 0, ctrlKey: false })
    fireEvent.click(await screen.findByRole('menuitem', { name: 'Docs Site' }))
    await waitFor(() => expect(onChangeCwd).toHaveBeenCalledWith('/home/user/docs-site', 's-home'))
  })

  it('offers Home from a folder chat and requests a detached Home session', async () => {
    render(<ComposerWorkspaceControls busy={false} cwd="/home/user/hermes-desktop" disabled={false} />)

    fireEvent.pointerDown(screen.getByTestId('composer-project-pill'), { button: 0, ctrlKey: false })
    fireEvent.click(await screen.findByRole('menuitem', { name: 'Home' }))

    expect($startWorkSessionRequest.get()).toMatchObject({ openTab: true, path: null })
  })

  it('moves a worktree chat back to its project root but skips a pick of the folder it is already in', async () => {
    $projectTree.set([
      {
        id: 'proj-1',
        label: 'Hermes Desktop',
        path: '/home/user/hermes-desktop',
        repos: [
          {
            groups: [
              { id: 'main', isMain: true, label: 'main', path: '/home/user/hermes-desktop', sessions: [] },
              { id: 'retry', label: 'retry', path: '/home/user/hermes-desktop-retry', sessions: [] }
            ],
            id: '/home/user/hermes-desktop',
            label: 'hermes-desktop',
            path: '/home/user/hermes-desktop',
            sessionCount: 0
          }
        ],
        sessionCount: 3
      }
    ])
    const onChangeCwd = vi.fn(async () => {})

    const { rerender } = render(
      <ComposerWorkspaceControls
        busy={false}
        cwd="/home/user/hermes-desktop-retry"
        disabled={false}
        onChangeCwd={onChangeCwd}
        sessionId="sess-1"
      />
    )

    fireEvent.pointerDown(screen.getByTestId('composer-project-pill'), { button: 0, ctrlKey: false })
    fireEvent.click(await screen.findByRole('menuitem', { name: 'Hermes Desktop' }))
    await waitFor(() => expect(onChangeCwd).toHaveBeenCalledWith('/home/user/hermes-desktop', 'sess-1'))

    rerender(
      <ComposerWorkspaceControls
        busy={false}
        cwd="/home/user/hermes-desktop/"
        disabled={false}
        onChangeCwd={onChangeCwd}
        sessionId="sess-1"
      />
    )
    fireEvent.pointerDown(screen.getByTestId('composer-project-pill'), { button: 0, ctrlKey: false })
    fireEvent.click(await screen.findByRole('menuitem', { name: 'Hermes Desktop' }))
    expect(onChangeCwd).toHaveBeenCalledTimes(1)
  })
})
