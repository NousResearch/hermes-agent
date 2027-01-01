import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { PortalStatusBarItems } from '@/app/redesign/portal-status-bar'
import { StatusbarControls } from '@/app/shell/statusbar-controls'
import { useWorkspaceStatusbarItem } from '@/app/shell/workspace-statusbar-item'
import { group } from '@/components/pane-shell/tree/model'
import { $activeTreeGroup, $layoutTree } from '@/components/pane-shell/tree/store'
import type * as DesktopFs from '@/lib/desktop-fs'
import {
  $overviewContributions,
  publishOverviewContribution,
  unpublishOverviewContribution
} from '@/store/overview-contributions'
import { $projectTree, $startWorkSessionRequest } from '@/store/projects'
import { $gatewayState } from '@/store/session'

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

  it("sets the group chat's own folder with one in front, never the private chat's behind it", async () => {
    const room = 'plugin-workspace:hermes-bots:group:atlas'
    const privateChange = vi.fn(async () => {})
    const change = vi.fn(async (_cwd: string) => {})
    const previousTree = $layoutTree.get()
    const front = (active: string) => $layoutTree.set(group(['workspace', room], { active, id: 'main' }))

    front(room)
    $activeTreeGroup.set('main')
    render(<WorkspaceBarHarness changeSessionCwd={privateChange} currentCwd="/work/private" portal />)

    // Its folder has not loaded (or its gateway is older): the menu shows, and names no private chat.
    pressAndRelease(screen.getByRole('button', { name: 'No workspace' }))
    const locked = await screen.findByRole('menuitem', { name: 'Change working directory' })
    expect(locked.getAttribute('aria-disabled')).toBe('true')
    fireEvent.keyDown(screen.getByRole('menu'), { key: 'Escape' })

    act(() =>
      publishOverviewContribution({
        key: 'local:default:room-1',
        paneId: room,
        render: () => null,
        workspace: { busy: false, change, connectionId: 'local', cwd: '/work/game', profile: 'default' }
      })
    )
    pressAndRelease(screen.getByRole('button', { name: 'game' }))
    fireEvent.click(await screen.findByRole('menuitem', { name: 'Docs Site' }))
    expect(change).toHaveBeenLastCalledWith('/work/docs-site')

    selectDesktopPaths.mockResolvedValueOnce(['/work/picked'])
    pressAndRelease(screen.getByRole('button', { name: 'game' }))
    fireEvent.click(await screen.findByRole('menuitem', { name: 'Change working directory' }))
    await waitFor(() => expect(change).toHaveBeenLastCalledWith('/work/picked'))
    expect(privateChange).not.toHaveBeenCalled()
    expect(setActiveProject).not.toHaveBeenCalled()

    // Its own folder stays listed after that folder's project was archived.
    const retired = {
      id: '/work/game',
      inArchivedProject: true,
      isAuto: true,
      label: 'game',
      path: '/work/game',
      repos: [],
      sessionCount: 1
    }
    act(() => $projectTree.set([...$projectTree.get(), retired]))
    pressAndRelease(screen.getByRole('button', { name: 'game' }))
    expect(await screen.findByRole('menuitem', { current: true, name: 'game' })).toBeTruthy()
    fireEvent.keyDown(screen.getByRole('menu'), { key: 'Escape' })

    // Also from a subfolder or a linked worktree; another agent's archived folder is not its own.
    const worktree = {
      groups: [{ id: '/work/game-fix', label: 'fix', path: '/work/game-fix', sessions: [] }],
      id: '/work/game',
      label: 'game',
      path: '/work/game',
      sessionCount: 1
    }
    act(() =>
      $projectTree.set([
        { ...retired, repos: [worktree] },
        { ...retired, id: '/work/other', label: 'other', path: '/work/other', profile: 'work' }
      ])
    )
    const workIn = (cwd: string) =>
      act(() =>
        publishOverviewContribution({
          key: 'local:default:room-1',
          paneId: room,
          render: () => null,
          workspace: { busy: false, change, connectionId: 'local', cwd, profile: 'default' }
        })
      )

    for (const [cwd, own] of [
      ['/work/game/src', true],
      ['/work/game-fix', true],
      ['/work/other/src', false]
    ] as const) {
      workIn(cwd)
      pressAndRelease(screen.getByRole('button', { name: cwd.split('/').pop() }))
      await screen.findByRole('menu')
      expect(Boolean(screen.queryByRole('menuitem', { name: 'game' }))).toBe(own)
      expect(screen.queryByRole('menuitem', { name: 'other' })).toBeNull()
      fireEvent.keyDown(screen.getByRole('menu'), { key: 'Escape' })
    }

    act(() => front('workspace'))
    expect(screen.getByRole('button', { name: 'private' })).toBeTruthy()

    cleanup()
    $overviewContributions.set({})
    $activeTreeGroup.set(null)
    $layoutTree.set(previousTree)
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

  it('leaves out the folder of an archived project, except for the chat that is in it', async () => {
    $projectTree.set([
      ...$projectTree.get(),
      {
        id: '/work/retired',
        inArchivedProject: true,
        isAuto: true,
        label: 'retired',
        path: '/work/retired',
        repos: [],
        sessionCount: 1
      },
      { id: '/work/loose', isAuto: true, label: 'loose', path: '/work/loose', repos: [], sessionCount: 1 }
    ])
    const { unmount } = render(<WorkspaceBarHarness currentCwd="/work/docs-site" portal />)

    pressAndRelease(screen.getByRole('button', { name: 'Docs Site' }))
    expect(await screen.findByRole('menuitem', { name: 'loose' })).toBeTruthy()
    expect(screen.queryByRole('menuitem', { name: 'retired' })).toBeNull()

    unmount()
    render(<WorkspaceBarHarness currentCwd="/work/retired" portal />)
    pressAndRelease(screen.getByRole('button', { name: 'retired' }))
    expect(await screen.findByRole('menuitem', { current: true, name: 'retired' })).toBeTruthy()
  })

  it.each(['private', 'group'])('keeps only its own archived folder for a %s chat behind a symlink', async kind => {
    const room = 'plugin-workspace:hermes-bots:group:atlas'
    const previousTree = $layoutTree.get()
    const node = (id: string, extra: object = {}) => ({
      id,
      isAuto: true,
      label: id,
      path: `/real/${id}`,
      repos: [],
      sessionCount: 1,
      ...extra
    })
    $projectTree.set([
      node('home', { isNoProject: true, linkedCwds: ['/downloads'], path: null }),
      node('loose'),
      node('mine', { inArchivedProject: true, linkedCwds: ['/above/mine', '/link'] }),
      node('other', { inArchivedProject: true, linkedCwds: ['/other-link'] })
    ])

    for (const [cwd, archived] of [
      ['/link', ['mine']],
      ['/link/src', ['mine']],
      ['/above/mine', ['mine']],
      ['/other-link', ['other']],
      ['/downloads', []],
      // Nothing on the chat's machine places this folder yet: it can be either of them.
      ['/new-link', ['mine', 'other']]
    ] as const) {
      if (kind === 'group') {
        $layoutTree.set(group(['workspace', room], { active: room, id: 'main' }))
        $activeTreeGroup.set('main')
        publishOverviewContribution({
          key: 'local:default:room-1',
          paneId: room,
          render: () => null,
          workspace: { busy: false, change: vi.fn(async () => {}), connectionId: 'local', cwd, profile: 'default' }
        })
      }

      const { unmount } = render(<WorkspaceBarHarness currentCwd={kind === 'group' ? '/real/loose' : cwd} portal />)
      pressAndRelease(screen.getByRole('button', { name: cwd.split('/').pop() }))
      expect(await screen.findByRole('menuitem', { name: 'loose' })).toBeTruthy()
      expect(['mine', 'other'].filter(name => screen.queryByRole('menuitem', { name }))).toEqual(archived)
      unmount()
    }

    unpublishOverviewContribution('local:default:room-1')
    $layoutTree.set(previousTree)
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
