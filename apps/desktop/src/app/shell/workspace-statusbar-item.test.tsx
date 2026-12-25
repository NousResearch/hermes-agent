import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { PortalStatusBarItems } from '@/app/redesign/portal-status-bar'
import { StatusbarControls } from '@/app/shell/statusbar-controls'
import { useWorkspaceStatusbarItem } from '@/app/shell/workspace-statusbar-item'
import { group, split } from '@/components/pane-shell/tree/model'
import { $activeTreeGroup, $layoutTree } from '@/components/pane-shell/tree/store'
import type * as DesktopFs from '@/lib/desktop-fs'
import { $overviewContributions, publishOverviewContribution } from '@/store/overview-contributions'
import { $projectTree, $startWorkSessionRequest } from '@/store/projects'
import { $gatewayState } from '@/store/session'
import { $focusedTreePaneId } from '@/store/session-focus'

const selectDesktopPaths = vi.hoisted(() => vi.fn<(options?: unknown) => Promise<string[]>>())
const setActiveProject = vi.hoisted(() => vi.fn(async () => {}))
const refreshProjectTree = vi.hoisted(() => vi.fn(async () => {}))
const scanAndRecordRepos = vi.hoisted(() => vi.fn(async () => {}))

vi.mock('@/lib/desktop-fs', async importOriginal => ({
  ...(await importOriginal<typeof DesktopFs>()),
  selectDesktopPaths
}))

vi.mock('@/store/projects', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  refreshProjectTree,
  scanAndRecordRepos,
  setActiveProject
}))

interface HarnessProps {
  busy?: boolean
  changeSessionCwd?: (cwd: string, sessionId?: string) => Promise<void>
  currentCwd: string
  focusedOnOtherGateway?: boolean
  focusedRuntimeId?: null | string
  portal?: boolean
  primaryFocused?: boolean
}

function WorkspaceBarHarness({
  busy = false,
  changeSessionCwd = async () => {},
  currentCwd,
  focusedOnOtherGateway = false,
  focusedRuntimeId = null,
  portal = false,
  primaryFocused = true
}: HarnessProps) {
  const item = useWorkspaceStatusbarItem({
    busy,
    changeSessionCwd,
    currentCwd,
    focusedOnOtherGateway,
    focusedRuntimeId,
    focusedWorkspaceRemote: false,
    offerLocalReveal: true,
    primaryFocused
  })

  return (
    <MemoryRouter>
      {portal ? (
        <PortalStatusBarItems contributed={new Set()} items={[item]} />
      ) : (
        <StatusbarControls items={[]} leftItems={[item]} />
      )}
    </MemoryRouter>
  )
}

/** A whole press, down then up, as a real pointer sends it. On the Portal bar a menu chip opens when
 *  the press is let go, since a press there may turn into a drag; the classic bar opens at the press. */
function pressAndRelease(target: Element) {
  const pointer = { button: 0, ctrlKey: false, isPrimary: true, pointerId: 1, pointerType: 'mouse' }

  fireEvent.pointerDown(target, pointer)
  fireEvent.pointerUp(target, pointer)
}

describe('useWorkspaceStatusbarItem', () => {
  beforeEach(() => {
    selectDesktopPaths.mockReset()
    setActiveProject.mockClear()
    refreshProjectTree.mockClear()
    scanAndRecordRepos.mockClear()
    $gatewayState.set('open')
    $startWorkSessionRequest.set(null)
    $projectTree.set([
      {
        id: 'proj-1',
        label: 'Hermes Desktop',
        path: '/work/hermes-desktop',
        repos: [],
        sessionCount: 2
      },
      {
        id: 'proj-2',
        label: 'Docs Site',
        path: '/work/docs-site',
        repos: [],
        sessionCount: 1
      }
    ])
  })

  afterEach(() => {
    cleanup()
    $projectTree.set([])
    $startWorkSessionRequest.set(null)
    $gatewayState.set('closed')
  })

  it.each([
    ['classic statusbar', false],
    ['portal statusbar', true]
  ])('stays visible as Home on folderless chats in %s and attaches a picked project', async (_surface, portal) => {
    const changeSessionCwd = vi.fn(async () => {})

    render(<WorkspaceBarHarness changeSessionCwd={changeSessionCwd} currentCwd="" portal={portal} />)

    const trigger = screen.getByRole('button', { name: 'Home' })
    pressAndRelease(trigger)

    const homeItem = await screen.findByRole('menuitem', { name: 'Home' })
    expect(screen.queryByRole('menuitem', { name: 'Copy path' })).toBeNull()
    expect(screen.queryByRole('menuitem', { name: 'Reveal in filetree' })).toBeNull()
    expect(screen.getByRole('menuitem', { name: 'Change working directory' })).toBeTruthy()

    // Clicking Home when already Home must not start a duplicate Home session.
    fireEvent.click(homeItem)
    expect($startWorkSessionRequest.get()).toBeNull()

    pressAndRelease(trigger)
    fireEvent.click(await screen.findByRole('menuitem', { name: 'Docs Site' }))

    await waitFor(() => expect(changeSessionCwd).toHaveBeenCalledWith('/work/docs-site', undefined))
    expect(setActiveProject).toHaveBeenCalledWith('proj-2')
  })

  it.each([
    { chat: 'workspace', portal: false },
    { chat: 'session-tile:bot', portal: true }
  ])('keeps a group room from moving the remembered private chat ($chat)', async ({ chat, portal }) => {
    const previousTree = $layoutTree.get()
    const previousGroup = $activeTreeGroup.get()
    const room = 'plugin-workspace:hermes-bots:group:game'
    const notes = 'plugin-workspace:notes'
    const primaryFocused = chat === 'workspace'
    const front = (active: string) =>
      $layoutTree.set(
        split('row', [
          group(['workspace', 'session-tile:bot', room, notes], { active, id: 'main' }),
          group(['files'], { id: 'side' })
        ])
      )
    const changeSessionCwd = vi.fn(async () => {})
    const picker = Promise.withResolvers<string[]>()
    selectDesktopPaths.mockReturnValueOnce(picker.promise)

    try {
      front(chat)
      $activeTreeGroup.set('main')
      render(
        <WorkspaceBarHarness
          changeSessionCwd={changeSessionCwd}
          currentCwd="/work/private"
          focusedRuntimeId="bot-runtime"
          portal={portal}
          primaryFocused={primaryFocused}
        />
      )
      const folder = () => screen.queryByRole('button', { name: 'private' })
      pressAndRelease(screen.getByRole('button', { name: 'private' }))
      fireEvent.click(await screen.findByRole('menuitem', { name: 'Change working directory' }))
      expect(selectDesktopPaths).toHaveBeenCalledOnce()

      act(() => front(room))
      expect($focusedTreePaneId.get()).toBe(chat)
      expect(folder()).toBeNull()
      await act(async () => picker.resolve(['/work/game']))
      expect(changeSessionCwd).not.toHaveBeenCalled()
      act(() => $activeTreeGroup.set('side'))
      expect(folder()).toBeNull()

      // Other plugin workspaces keep the usual fallback to the remembered chat.
      act(() => front(notes))
      expect(folder()).toBeTruthy()
      act(() => front(chat))
      pressAndRelease(screen.getByRole('button', { name: 'private' }))
      fireEvent.click(await screen.findByRole('menuitem', { name: 'Docs Site' }))
      expect(changeSessionCwd).toHaveBeenCalledExactlyOnceWith(
        '/work/docs-site',
        primaryFocused ? undefined : 'bot-runtime'
      )
    } finally {
      cleanup()
      $layoutTree.set(previousTree)
      $activeTreeGroup.set(previousGroup)
    }
  })

  it.each([false, true])('routes folder, project and reset only to the foreground group (portal=%s)', async portal => {
    const previousTree = $layoutTree.get()
    const previousGroup = $activeTreeGroup.get()
    const previousEntries = $overviewContributions.get()
    const room = 'plugin-workspace:hermes-bots:group:atlas'
    const other = 'plugin-workspace:hermes-bots:group:other'
    const front = (active: string) => $layoutTree.set(group(['workspace', room, other], { active, id: 'main' }))
    const privateChange = vi.fn(async () => {})
    const otherChange = vi.fn(async () => {})
    const change = vi.fn(async (_cwd: string) => {})
    const publish = (paneId: string, cwd: string, busy = false) =>
      publishOverviewContribution({
        key: paneId === room ? 'local:default:room-1' : 'local:default:room-2',
        paneId,
        render: () => null,
        workspace: {
          busy,
          change: paneId === room ? change : otherChange,
          connectionId: 'local',
          cwd,
          profile: 'default'
        }
      })
    const openMenu = (name: string) => pressAndRelease(screen.getByRole('button', { name }))
    const choose = async (name: string) => fireEvent.click(await screen.findByRole('menuitem', { name }))

    try {
      front(room)
      $activeTreeGroup.set('main')
      publish(other, '/work/unrelated')
      publish(room, '')
      render(<WorkspaceBarHarness busy changeSessionCwd={privateChange} currentCwd="/work/private" portal={portal} />)
      openMenu('No workspace')
      selectDesktopPaths.mockResolvedValueOnce(['/work/game'])
      await choose('Change working directory')
      expect(selectDesktopPaths).toHaveBeenCalledWith(expect.objectContaining({ defaultPath: undefined }), {
        owner: { connectionId: 'local', profile: 'default' }
      })
      await waitFor(() => expect(change).toHaveBeenCalledWith('/work/game'))

      act(() => {
        $projectTree.set([
          ...$projectTree.get(),
          ...Array.from({ length: 6 }, (_, i) => ({
            id: `extra-${i}`,
            label: `Extra ${i}`,
            path: `/work/extra-${i}`,
            repos: [],
            sessionCount: 0
          })),
          { id: 'game', label: 'Game Project', path: '/work/game', repos: [], sessionCount: 0 }
        ])
        publish(room, '/work/game')
      })
      openMenu('game')
      expect(await screen.findByRole('menuitem', { current: true, name: 'Game Project' })).toBeTruthy()
      await choose('Docs Site')
      expect(change).toHaveBeenLastCalledWith('/work/docs-site')
      expect(setActiveProject).not.toHaveBeenCalled()
      openMenu('game')
      await choose('Reset to defaults')
      expect(change).toHaveBeenLastCalledWith('')
      expect($startWorkSessionRequest.get()).toBeNull()

      const pending = Promise.withResolvers<string[]>()
      selectDesktopPaths.mockReturnValueOnce(pending.promise)
      openMenu('game')
      await choose('Change working directory')
      act(() => front(other))
      await act(async () => pending.resolve(['/work/stale']))
      expect(change).toHaveBeenCalledTimes(3)
      expect(otherChange).not.toHaveBeenCalled()
      expect(privateChange).not.toHaveBeenCalled()
      expect(screen.getByRole('button', { name: 'unrelated' })).toBeTruthy()
      act(() => front('workspace'))
      expect(screen.getByRole('button', { name: 'private' })).toBeTruthy()
    } finally {
      cleanup()
      $overviewContributions.set(previousEntries)
      $layoutTree.set(previousTree)
      $activeTreeGroup.set(previousGroup)
    }
  })

  it('offers Home from a folder chat and starts a detached Home session', async () => {
    render(<WorkspaceBarHarness currentCwd="/work/hermes-desktop" portal />)

    const trigger = screen.getByRole('button', { name: 'Hermes Desktop' })
    pressAndRelease(trigger)

    expect(await screen.findByRole('menuitem', { name: 'Copy path' })).toBeTruthy()
    fireEvent.click(screen.getByRole('menuitem', { name: 'Home' }))

    expect($startWorkSessionRequest.get()).toMatchObject({ openTab: true, path: null })
  })

  it('moves a worktree chat back to its project root but skips a pick of the folder it is already in', async () => {
    $projectTree.set([
      {
        id: 'proj-1',
        label: 'Hermes Desktop',
        path: '/work/hermes-desktop',
        repos: [
          {
            groups: [
              { id: 'main', isMain: true, label: 'main', path: '/work/hermes-desktop', sessions: [] },
              { id: 'retry', label: 'retry', path: '/work/hermes-desktop-retry', sessions: [] }
            ],
            id: '/work/hermes-desktop',
            label: 'hermes-desktop',
            path: '/work/hermes-desktop',
            sessionCount: 0
          }
        ],
        sessionCount: 2
      }
    ])
    const changeSessionCwd = vi.fn(async () => {})

    const { rerender } = render(
      <WorkspaceBarHarness changeSessionCwd={changeSessionCwd} currentCwd="/work/hermes-desktop-retry" portal />
    )

    pressAndRelease(screen.getByRole('button', { name: 'Hermes Desktop' }))
    fireEvent.click(await screen.findByRole('menuitem', { name: 'Hermes Desktop' }))
    await waitFor(() => expect(changeSessionCwd).toHaveBeenCalledWith('/work/hermes-desktop', undefined))

    rerender(<WorkspaceBarHarness changeSessionCwd={changeSessionCwd} currentCwd="/work/hermes-desktop/" portal />)
    pressAndRelease(screen.getByRole('button', { name: 'Hermes Desktop' }))
    fireEvent.click(await screen.findByRole('menuitem', { name: 'Hermes Desktop' }))
    expect(changeSessionCwd).toHaveBeenCalledTimes(1)
  })

  it('lists the chat’s own project with its checkmark past the first eight, and the rest under More projects', async () => {
    $projectTree.set(
      Array.from({ length: 11 }, (_, index) => ({
        id: `proj-${index + 1}`,
        label: `Project ${index + 1}`,
        path: `/work/project-${index + 1}`,
        repos: [],
        sessionCount: 1
      }))
    )
    const changeSessionCwd = vi.fn(async () => {})

    render(<WorkspaceBarHarness changeSessionCwd={changeSessionCwd} currentCwd="/work/project-11" portal />)

    pressAndRelease(screen.getByRole('button', { name: 'Project 11' }))

    expect(await screen.findByRole('menuitem', { current: true, name: 'Project 11' })).toBeTruthy()
    expect(screen.getByRole('menuitem', { name: 'Project 8' })).toBeTruthy()
    expect(screen.queryByRole('menuitem', { name: 'Project 9' })).toBeNull()

    fireEvent.click(screen.getByRole('menuitem', { name: 'More projects' }))
    fireEvent.click(await screen.findByRole('menuitem', { name: 'Project 10' }))

    await waitFor(() => expect(changeSessionCwd).toHaveBeenCalledWith('/work/project-10', undefined))
    expect(setActiveProject).toHaveBeenCalledWith('proj-10')
  })

  it('opens the directory picker without a stale defaultPath from a Home chat', async () => {
    const changeSessionCwd = vi.fn(async () => {})
    selectDesktopPaths.mockResolvedValueOnce(['/work/new-folder'])

    render(<WorkspaceBarHarness changeSessionCwd={changeSessionCwd} currentCwd="" portal />)

    pressAndRelease(screen.getByRole('button', { name: 'Home' }))
    fireEvent.click(await screen.findByRole('menuitem', { name: 'Change working directory' }))

    await waitFor(() => expect(changeSessionCwd).toHaveBeenCalledWith('/work/new-folder', undefined))
    expect(selectDesktopPaths).toHaveBeenCalledWith(
      expect.objectContaining({ defaultPath: undefined, directories: true })
    )
  })

  it('lazily hydrates the project tree when opening the workspace menu with an empty tree', async () => {
    $projectTree.set([])
    render(<WorkspaceBarHarness currentCwd="" portal />)

    pressAndRelease(screen.getByRole('button', { name: 'Home' }))
    expect(refreshProjectTree).toHaveBeenCalledTimes(1)
    await waitFor(() => expect(scanAndRecordRepos).toHaveBeenCalledTimes(1))
  })

  it('hides project switching on cold or remote-owned tiles while keeping Home available', async () => {
    render(
      <WorkspaceBarHarness currentCwd="/work/hermes-desktop" focusedRuntimeId={null} portal primaryFocused={false} />
    )

    pressAndRelease(screen.getByRole('button', { name: 'Hermes Desktop' }))
    expect(await screen.findByRole('menuitem', { name: 'Home' })).toBeTruthy()
    expect(screen.queryByRole('menuitem', { name: 'Docs Site' })).toBeNull()
    expect(screen.queryByRole('menuitem', { name: 'Change working directory' })).toBeNull()
  })

  it.each([
    ['classic statusbar', false],
    ['portal statusbar', true]
  ])(
    'labels a folder by its name, not by a project that only has a chat filed from there, in %s (#164194)',
    async (_surface, portal) => {
      // Only the tree is loaded, as in the default sidebar at startup. A chat running in /home/me
      // was filed into Hermes Desktop, so the tree lists /home/me as one of its lanes.
      $projectTree.set([
        {
          folders: ['/work/hermes-desktop'],
          id: 'proj-1',
          label: 'Hermes Desktop',
          path: '/work/hermes-desktop',
          repos: [
            { groups: [], id: '/home/me', label: 'me', path: '/home/me', sessionCount: 1 },
            {
              groups: [],
              id: '/work/hermes-desktop',
              label: 'hermes-desktop',
              path: '/work/hermes-desktop',
              sessionCount: 1
            }
          ],
          sessionCount: 2
        },
        {
          folders: ['/work/docs-site'],
          id: 'proj-2',
          label: 'Docs Site',
          path: '/work/docs-site',
          repos: [],
          sessionCount: 1
        }
      ])
      // The check is a pixel icon in the portal shell and a Tabler icon in the classic one.
      const tickedProjects = () =>
        ['Hermes Desktop', 'Docs Site'].filter(name =>
          screen.getByRole('menuitem', { name }).querySelector('svg[data-pixel-icon="check"], svg.tabler-icon-check')
        )

      const { unmount } = render(<WorkspaceBarHarness currentCwd="/home/me" portal={portal} />)

      pressAndRelease(screen.getByRole('button', { name: 'me' }))
      await screen.findByRole('menuitem', { name: 'Hermes Desktop' })
      expect(tickedProjects()).toEqual([])

      // Control: inside the project's own folder the label and the tick still follow the project.
      unmount()
      render(<WorkspaceBarHarness currentCwd="/work/hermes-desktop/src" portal={portal} />)
      pressAndRelease(screen.getByRole('button', { name: 'Hermes Desktop' }))
      await screen.findByRole('menuitem', { name: 'Docs Site' })
      expect(tickedProjects()).toEqual(['Hermes Desktop'])
    }
  )
})
