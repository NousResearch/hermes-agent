// @vitest-environment jsdom
import { useStore } from '@nanostores/react'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { NewSessionSplitHandler } from '@/app/chat/new-session-drag'
import { AppContextMenu } from '@/app/context-menu/app-context-menu'
import { $contextMenu } from '@/app/context-menu/store'
import { TooltipProvider } from '@/components/ui/tooltip'
import type { SessionInfo } from '@/hermes'
import { I18nProvider } from '@/i18n'
import { agentSidebarKey } from '@/store/agent-sidebar-preferences'
import type * as GatewayStore from '@/store/gateway'
import { previewInterfaceMode } from '@/store/interface-mode'
import { $portalProjectOrderByAgent } from '@/store/portal-agent-order'
import {
  $portalAgentProjects,
  $portalLocalProjectSessions,
  $portalProjectExpanded,
  $portalProjectSessions,
  agentPortalProjectsFor,
  createPortalProject,
  mergeBackendPortalProjects,
  mergePortalProjectView,
  moveSessionToPortalProject,
  portalProjectCacheKey,
  recordPortalBackendProjectSupport,
  setPortalProjectSessionsFailed,
  setPortalProjectSessionsLoaded
} from '@/store/portal-projects'
import { portalProjectSessionsEntry } from '@/store/portal-projects-local'
import { syncPortalAgentProjects } from '@/store/portal-projects-sync'
import { $startWorkSessionRequest } from '@/store/projects'
import { $activeSessionId, $selectedStoredSessionId } from '@/store/session'
import { stubMenuDomApis } from '@/test/jsdom'

import type { SimplifiedAgent } from '../use-simplified-agents'

import { PortalAgentProjects } from './portal-agent-projects'
import { portalProjectsCopy } from './portal-projects-copy'

const requestGatewayForAgent = vi.fn()

vi.mock('@/store/gateway', async importOriginal => ({
  ...(await importOriginal<typeof GatewayStore>()),
  activeGatewayConnectionId: () => 'ham',
  requestGatewayForAgent: (...args: unknown[]) => requestGatewayForAgent(...args)
}))

const remoteOwner = { connectionId: 'ham', profile: 'default' }
const remoteAgent = {
  connectionId: 'ham',
  gateway: 'ham.sdhost.cc',
  id: '["ham","default"]',
  isPrimary: false,
  label: 'Hermes',
  profile: 'default'
} as unknown as SimplifiedAgent

function renderProjectList(opts: {
  owner?: { connectionId: null | string; profile: string }
  agent?: SimplifiedAgent
  onResume?: (id: string, row: SessionInfo) => void
  gatewayOpen?: boolean
  sessionsByProject?: ReadonlyMap<string, SessionInfo[]>
  onNewSessionSplit?: NewSessionSplitHandler
  wrapper?: (props: { children: React.ReactNode }) => React.ReactElement
}) {
  const owner = opts.owner ?? remoteOwner
  const entry = agentPortalProjectsFor($portalAgentProjects.get(), owner)
  const cache = $portalProjectSessions.get()
  const sessionsByProject = new Map<string, SessionInfo[]>()
  const projectCounts = new Map<string, number>()
  const projectHydrated = new Map<string, boolean>()
  const projectLoading = new Map<string, boolean>()
  const projectFailed = new Map<string, boolean>()

  for (const project of entry.projects) {
    const view = mergePortalProjectView({
      agentProjects: entry,
      allAgentSessionsById: new Map(),
      archivedIds: new Set(),
      backendEntry: portalProjectSessionsEntry(project, owner, cache, $portalLocalProjectSessions.get()),
      isPinned: () => false,
      loadedProjectSessions: [],
      owner,
      project,
      removedIds: new Set(),
      searching: false
    })
    sessionsByProject.set(project.id, view.sessions)
    projectCounts.set(project.id, view.count)
    projectHydrated.set(project.id, view.hydrated)
    projectLoading.set(project.id, view.loading)
    projectFailed.set(project.id, view.failed)
  }

  for (const [projectId, sessions] of opts.sessionsByProject ?? []) {
    sessionsByProject.set(projectId, sessions)
    projectCounts.set(projectId, sessions.length)
  }

  return render(
    <TooltipProvider>
      <PortalAgentProjects
        agent={opts.agent ?? remoteAgent}
        allAgentSessionIds={[]}
        gatewayOpen={opts.gatewayOpen ?? true}
        onNewSessionSplit={opts.onNewSessionSplit}
        owner={owner}
        projectCounts={projectCounts}
        projectFailed={projectFailed}
        projectHydrated={projectHydrated}
        projectLoading={projectLoading}
        projects={entry.projects}
        renderChats={chats => (
          <div>
            {chats.map(chat => (
              <button key={chat.id} onClick={() => opts.onResume?.(chat.id, chat)} type="button">
                {chat.title}
              </button>
            ))}
          </div>
        )}
        searching={false}
        sessionsByProject={sessionsByProject}
      />
    </TooltipProvider>,
    opts.wrapper ? { wrapper: opts.wrapper } : undefined
  )
}

beforeEach(() => {
  window.localStorage.clear()
  stubMenuDomApis()
  previewInterfaceMode('advanced')
  $portalAgentProjects.set({})
  $portalLocalProjectSessions.set({})
  $portalProjectExpanded.set({})
  $portalProjectSessions.set({})
  $portalProjectOrderByAgent.set({})
  requestGatewayForAgent.mockReset()
  $activeSessionId.set(null)
  $selectedStoredSessionId.set(null)
  $startWorkSessionRequest.set(null)
})

afterEach(() => {
  $contextMenu.set(null)
  cleanup()
  previewInterfaceMode(null)
  $activeSessionId.set(null)
  $selectedStoredSessionId.set(null)
  $startWorkSessionRequest.set(null)
})

describe('PortalAgentProjects (HADESK-230)', () => {
  it('shows real backend count before expand, shows loading while fetching, then lists older sessions with owner tags', async () => {
    let resolveSessions!: (value: unknown) => void
    const pendingSessions = new Promise(resolve => {
      resolveSessions = resolve
    })

    requestGatewayForAgent.mockImplementation((_conn, _profile, method) => {
      if (method === 'projects.list') {
        return Promise.resolve({
          projects: [
            {
              created_at: 100,
              folders: [{ is_primary: true, path: '/srv/mercury' }],
              id: 'p_mercury',
              name: 'mercury-relay-plugin',
              primary_path: '/srv/mercury'
            }
          ]
        })
      }

      if (method === 'projects.tree') {
        return Promise.resolve({
          projects: [
            {
              id: 'p_mercury',
              isAuto: false,
              isNoProject: false,
              label: 'mercury-relay-plugin',
              path: '/srv/mercury',
              repos: [],
              sessionCount: 5,
              sessionIds: ['old-1', 'old-2', 'old-3', 'old-4', 'old-5']
            }
          ]
        })
      }

      if (method === 'projects.project_sessions') {
        return pendingSessions
      }

      return Promise.resolve({})
    })

    await syncPortalAgentProjects(remoteOwner)

    const onResume = vi.fn()
    const first = renderProjectList({ onResume })

    // Badge shows 5 right after sync with 0 sessions loaded on page 1.
    const row = screen.getByRole('button', { name: /^mercury-relay-plugin/i })
    expect(row.querySelector('.portal-project-count')?.textContent).toBe('5')

    // Click to expand: triggers projects.project_sessions and shows loading instead of empty "+ New chat".
    fireEvent.click(row)
    first.unmount()

    const whileLoading = renderProjectList({ onResume })
    await waitFor(() => {
      expect(requestGatewayForAgent).toHaveBeenCalledWith(
        'ham',
        'default',
        'projects.project_sessions',
        { profile: 'default', project_id: 'p_mercury' },
        15_000
      )
    })
    whileLoading.unmount()

    const loadingRender = renderProjectList({ onResume })
    expect(screen.getByText('Loading…')).toBeTruthy()
    expect(screen.queryByRole('button', { name: 'New chat' })).toBeNull()

    resolveSessions({
      project: {
        id: 'p_mercury',
        label: 'mercury-relay-plugin',
        path: '/srv/mercury',
        repos: [
          {
            groups: [
              {
                id: 'lane-1',
                label: 'main',
                path: '/srv/mercury',
                sessions: [
                  { id: 'old-1', last_active: 50, started_at: 50, title: 'Mercury chat 1' },
                  { id: 'old-2', last_active: 40, started_at: 40, title: 'Mercury chat 2' },
                  { id: 'old-3', last_active: 30, started_at: 30, title: 'Mercury chat 3' },
                  { id: 'old-4', last_active: 20, started_at: 20, title: 'Mercury chat 4' },
                  { id: 'old-5', last_active: 10, started_at: 10, title: 'Mercury chat 5' }
                ]
              }
            ],
            id: '/srv/mercury',
            label: 'mercury',
            path: '/srv/mercury',
            sessionCount: 5
          }
        ],
        sessionCount: 5,
        sessionIds: ['old-1', 'old-2', 'old-3', 'old-4', 'old-5']
      }
    })

    await waitFor(() => {
      expect($portalProjectSessions.get()[portalProjectCacheKey(remoteOwner, 'p_mercury')]?.sessions).toHaveLength(5)
    })

    loadingRender.unmount()
    renderProjectList({ onResume })

    expect(screen.getByRole('button', { name: 'Mercury chat 1' })).toBeTruthy()
    expect(screen.getByRole('button', { name: 'Mercury chat 5' })).toBeTruthy()

    fireEvent.click(screen.getByRole('button', { name: 'Mercury chat 3' }))
    expect(onResume).toHaveBeenCalledWith(
      'old-3',
      expect.objectContaining({ connection_id: 'ham', id: 'old-3', profile: 'default' })
    )
  })

  it('lists only active projects: an archived projects.list row stays in the store but not the sidebar', () => {
    mergeBackendPortalProjects(remoteOwner, [
      { created_at: 1, folders: [{ path: '/srv/live' }], id: 'p_live', name: 'Alpha Live', primary_path: '/srv/live' },
      {
        archived: true,
        created_at: 2,
        folders: [{ path: '/srv/old' }],
        id: 'p_old',
        name: 'Beta Archived',
        primary_path: '/srv/old'
      }
    ])

    renderProjectList({})

    expect(screen.getByRole('button', { name: /^Alpha Live/ })).toBeTruthy()
    expect(screen.queryByRole('button', { name: /^Beta Archived/ })).toBeNull()
    expect(agentPortalProjectsFor($portalAgentProjects.get(), remoteOwner).projects.map(p => p.id)).toContain('p_old')
  })

  it('does not issue RPCs for local-only projects when expanded', () => {
    const localOwner = { connectionId: null, profile: 'default' }
    const created = createPortalProject(localOwner, 'Local scratch')!
    $portalProjectExpanded.set({ [created.project.id]: true })

    renderProjectList({
      agent: { ...remoteAgent, connectionId: null },
      owner: localOwner
    })

    expect(requestGatewayForAgent).not.toHaveBeenCalled()
    expect(screen.getByRole('button', { name: 'New chat' })).toBeTruthy()
  })

  it('shows persisted older-chat count on a collapsed local-only project after reload with zero fetches', () => {
    const localOwner = { connectionId: null, profile: 'default' }
    const created = createPortalProject(localOwner, 'Local archive', 'older-1')!
    moveSessionToPortalProject(localOwner, 'older-2', created.project.id)
    $portalProjectExpanded.set({ [created.project.id]: false })

    renderProjectList({
      agent: { ...remoteAgent, connectionId: null },
      owner: localOwner
    })

    const row = screen.getByRole('button', { name: /^Local archive/i })
    expect(row.querySelector('.portal-project-count')?.textContent).toBe('2')
    expect(requestGatewayForAgent).not.toHaveBeenCalled()
  })

  it('fetches immediately when a backend project is already expanded at boot', async () => {
    mergeBackendPortalProjects(remoteOwner, [
      {
        created_at: 100,
        folders: [{ is_primary: true, path: '/srv/cutover' }],
        id: 'p_cutover',
        name: 'hermes-gateway-cutover',
        primary_path: '/srv/cutover'
      }
    ])
    $portalProjectExpanded.set({ p_cutover: true })
    requestGatewayForAgent.mockResolvedValueOnce({ project: null })

    renderProjectList({})

    await waitFor(() => {
      expect(requestGatewayForAgent).toHaveBeenCalledWith(
        'ham',
        'default',
        'projects.project_sessions',
        { profile: 'default', project_id: 'p_cutover' },
        15_000
      )
    })
  })

  it('fetches a collapsed project again on open after a sync found new members, also after a failed refresh', async () => {
    const project = { id: 'p_cutover', name: 'hermes-gateway-cutover' }
    mergeBackendPortalProjects(remoteOwner, [project])
    // Fetched while open earlier, then a refresh failed; the project is collapsed now.
    setPortalProjectSessionsLoaded(remoteOwner, 'p_cutover', [], [], 0)
    setPortalProjectSessionsFailed(remoteOwner, 'p_cutover')
    requestGatewayForAgent.mockImplementation((_connection: unknown, _profile: unknown, method: string) =>
      Promise.resolve(
        method === 'projects.list'
          ? { projects: [project] }
          : method === 'projects.tree'
            ? {
                projects: [
                  { id: 'p_cutover', isAuto: false, isNoProject: false, sessionCount: 1, sessionIds: ['s-new'] }
                ]
              }
            : { project: null }
      )
    )
    await syncPortalAgentProjects(remoteOwner)
    requestGatewayForAgent.mockClear()

    $portalProjectExpanded.set({ p_cutover: true })
    renderProjectList({})

    await waitFor(() => {
      expect(requestGatewayForAgent).toHaveBeenCalledWith(
        'ham',
        'default',
        'projects.project_sessions',
        { profile: 'default', project_id: 'p_cutover' },
        15_000
      )
    })
  })
})

describe('PortalAgentProjects New chat (HADESK-437)', () => {
  const projectWithPath = () =>
    mergeBackendPortalProjects(remoteOwner, [
      {
        created_at: 100,
        folders: [{ is_primary: true, path: '/srv/alpha' }],
        id: 'p_alpha',
        name: 'Alpha',
        primary_path: '/srv/alpha'
      }
    ])

  it('takes the main chat when the project New chat is clicked and main is empty', () => {
    projectWithPath()
    renderProjectList({})

    fireEvent.click(screen.getByRole('button', { name: 'New chat in Alpha' }))

    expect($startWorkSessionRequest.get()?.path).toBe('/srv/alpha')
  })

  it('opens the project New chat as a tab once main already holds a chat', () => {
    projectWithPath()
    $selectedStoredSessionId.set('open-chat')
    const onNewSessionSplit = vi.fn()
    renderProjectList({ onNewSessionSplit })

    fireEvent.click(screen.getByRole('button', { name: 'New chat in Alpha' }))

    expect(onNewSessionSplit).toHaveBeenCalledExactlyOnceWith('center', {
      claimPendingProject: true,
      cwd: '/srv/alpha',
      profile: 'default',
      route: { connectionId: 'ham', profile: 'default' }
    })
    expect($startWorkSessionRequest.get()).toBeNull()
  })

  it('opens a pathless project’s New chat as a tab with its agent and armed project', () => {
    const localOwner = { connectionId: null, profile: 'default' }
    createPortalProject(localOwner, 'Local scratch')
    $selectedStoredSessionId.set('open-chat')
    const onNewSessionSplit = vi.fn()
    renderProjectList({ agent: { ...remoteAgent, connectionId: null }, onNewSessionSplit, owner: localOwner })

    fireEvent.click(screen.getByRole('button', { name: 'New chat in Local scratch' }))

    expect(onNewSessionSplit).toHaveBeenCalledExactlyOnceWith('center', {
      claimPendingProject: true,
      profile: 'default'
    })
  })

  it('replaces the main chat in Simple mode even when it already holds a chat', () => {
    previewInterfaceMode('simple')
    projectWithPath()
    $selectedStoredSessionId.set('open-chat')
    const onNewSessionSplit = vi.fn()
    renderProjectList({ onNewSessionSplit })

    fireEvent.click(screen.getByRole('button', { name: 'New chat in Alpha' }))

    expect(onNewSessionSplit).not.toHaveBeenCalled()
    expect($startWorkSessionRequest.get()?.path).toBe('/srv/alpha')
  })

  it('always opens a new tab on a ⌘/⌃-click, even with an empty main', () => {
    previewInterfaceMode('simple')
    projectWithPath()
    const onNewSessionSplit = vi.fn()
    renderProjectList({ onNewSessionSplit })

    fireEvent.click(screen.getByRole('button', { name: 'New chat in Alpha' }), { ctrlKey: true })

    expect(onNewSessionSplit).toHaveBeenCalledExactlyOnceWith('center', {
      claimPendingProject: true,
      cwd: '/srv/alpha',
      profile: 'default',
      route: { connectionId: 'ham', profile: 'default' }
    })
    expect($startWorkSessionRequest.get()).toBeNull()
  })
})

describe('PortalAgentProjects reordering', () => {
  const PROJECT_DRAG_TYPE = 'application/x-hermes-portal-project'
  const localOwner = { connectionId: null, profile: 'default' }
  const localAgent = { ...remoteAgent, connectionId: null }

  function seedProjects(...names: string[]): string[] {
    return names.map(name => createPortalProject(localOwner, name)!.project.id)
  }

  function projectNames(): (string | null)[] {
    return Array.from(document.querySelectorAll('[data-slot="portal-project-item"] .portal-project-name')).map(
      node => node.textContent
    )
  }

  function item(name: string): HTMLElement {
    return screen.getByRole('button', { name: new RegExp(`^${name}`) }).closest('.portal-project-item')!
  }

  function transfer(types: string[] = [PROJECT_DRAG_TYPE]) {
    return { dropEffect: '', effectAllowed: '', setData: vi.fn(), types }
  }

  function openMenu(name: string) {
    const trigger = screen.getByRole('button', { name: `Project actions: ${name}` })

    // Radix's dropdown trigger opens on the full mouse sequence, not a lone click.
    fireEvent.pointerDown(trigger, { button: 0, pointerType: 'mouse' })
    fireEvent.pointerUp(trigger, { button: 0, pointerType: 'mouse' })
    fireEvent.click(trigger)
  }

  it('keeps the backend order until dragged, then persists the drop across rerenders', () => {
    const [alphaId, betaId, gammaId] = seedProjects('Alpha', 'Beta', 'Gamma')
    const view = renderProjectList({ agent: localAgent, owner: localOwner })

    expect(projectNames()).toEqual(['Alpha', 'Beta', 'Gamma'])

    const dataTransfer = transfer()

    fireEvent.dragStart(item('Alpha'), { dataTransfer })
    expect(dataTransfer.setData).toHaveBeenCalledWith(PROJECT_DRAG_TYPE, alphaId)
    expect(item('Alpha').getAttribute('data-dragging')).toBe('true')

    fireEvent.dragOver(item('Gamma'), { dataTransfer })
    expect(item('Gamma').getAttribute('data-drop-hover')).toBe('true')

    fireEvent.drop(item('Gamma'), { dataTransfer })

    expect(projectNames()).toEqual(['Beta', 'Gamma', 'Alpha'])
    expect($portalProjectOrderByAgent.get()[agentSidebarKey(localOwner)]).toEqual([betaId, gammaId, alphaId])

    view.unmount()
    renderProjectList({ agent: localAgent, owner: localOwner })

    expect(projectNames()).toEqual(['Beta', 'Gamma', 'Alpha'])
  })

  it('moves projects from the ⋯ menu and disables the edge moves', async () => {
    const [alphaId, betaId, gammaId] = seedProjects('Alpha', 'Beta', 'Gamma')

    renderProjectList({ agent: localAgent, owner: localOwner })
    expect(projectNames()).toEqual(['Alpha', 'Beta', 'Gamma'])

    openMenu('Alpha')

    expect((await screen.findByRole('menuitem', { name: 'Move up' })).getAttribute('aria-disabled')).toBe('true')
    fireEvent.click(screen.getByRole('menuitem', { name: 'Move down' }))

    await waitFor(() => expect(projectNames()).toEqual(['Beta', 'Alpha', 'Gamma']))
    expect($portalProjectOrderByAgent.get()[agentSidebarKey(localOwner)]).toEqual([betaId, alphaId, gammaId])
    await waitFor(() => expect(screen.queryByRole('menuitem', { name: 'Move up' })).toBeNull())

    openMenu('Alpha')
    fireEvent.click(await screen.findByRole('menuitem', { name: 'Move up' }))

    await waitFor(() => expect(projectNames()).toEqual(['Alpha', 'Beta', 'Gamma']))
    expect($portalProjectOrderByAgent.get()[agentSidebarKey(localOwner)]).toEqual([alphaId, betaId, gammaId])
    await waitFor(() => expect(screen.queryByRole('menuitem', { name: 'Move up' })).toBeNull())

    openMenu('Gamma')
    expect((await screen.findByRole('menuitem', { name: 'Move down' })).getAttribute('aria-disabled')).toBe('true')
  })

  it('leaves a lone project out of the reorder affordances', () => {
    seedProjects('Solo')

    renderProjectList({ agent: localAgent, owner: localOwner })

    expect(item('Solo').getAttribute('draggable')).toBe('false')
    expect(projectNames()).toEqual(['Solo'])
  })

  it('never starts a project drag from row actions, chats, or another drag type', () => {
    const [alphaId] = seedProjects('Alpha', 'Beta')
    $portalProjectExpanded.set({ [alphaId]: true })

    const rendered = renderProjectList({
      agent: localAgent,
      owner: localOwner,
      sessionsByProject: new Map([
        [alphaId, [{ id: 'session-1', title: 'Chat in Alpha' } as unknown as SessionInfo]]
      ])
    })
    const orderKey = agentSidebarKey(localOwner)
    const dataTransfer = transfer()

    fireEvent.dragStart(screen.getByRole('button', { name: 'New chat in Alpha' }), { dataTransfer })
    fireEvent.dragStart(screen.getByRole('button', { name: 'Chat in Alpha' }), { dataTransfer })

    expect(dataTransfer.setData).not.toHaveBeenCalled()
    expect($portalProjectOrderByAgent.get()[orderKey]).toBeUndefined()

    // A chat/agent drag carried over a project row is not a project reorder.
    const foreign = transfer(['application/x-hermes-portal-agent'])

    fireEvent.dragOver(item('Beta'), { dataTransfer: foreign })
    fireEvent.drop(item('Beta'), { dataTransfer: foreign })

    expect($portalProjectOrderByAgent.get()[orderKey]).toBeUndefined()

    // A project drag stops at its row, so an enclosing agent/machine handler never sees it.
    const parentDragStart = vi.fn()

    document.body.addEventListener('dragstart', parentDragStart)

    try {
      fireEvent.dragStart(item('Alpha'), { dataTransfer })

      expect(dataTransfer.setData).toHaveBeenCalledWith(PROJECT_DRAG_TYPE, alphaId)
      expect(parentDragStart).not.toHaveBeenCalled()
    } finally {
      document.body.removeEventListener('dragstart', parentDragStart)
    }

    expect(rendered.container.querySelectorAll('[data-slot="portal-project-item"]')).toHaveLength(2)
  })

  it('right-clicking a project row opens the project context menu without bubbling to the zone fallback (HADESK-331)', async () => {
    const [alphaId] = seedProjects('Alpha', 'Beta')
    const parentContextMenu = vi.fn()

    function LiveProjects() {
      const projects = agentPortalProjectsFor(useStore($portalAgentProjects), localOwner).projects

      return (
        <MemoryRouter>
          <TooltipProvider>
            <AppContextMenu />
            <div data-slot="context-menu-trigger" data-zone-body="sessions" onContextMenu={parentContextMenu}>
              <PortalAgentProjects
                agent={localAgent}
                allAgentSessionIds={[]}
                gatewayOpen
                owner={localOwner}
                projects={projects}
                renderChats={() => null}
                searching={false}
                sessionsByProject={new Map()}
              />
            </div>
          </TooltipProvider>
        </MemoryRouter>
      )
    }

    render(<LiveProjects />)

    const alphaRow = item('Alpha')

    fireEvent.contextMenu(alphaRow, { button: 2 })

    expect(await screen.findByRole('menuitem', { name: 'New chat' })).toBeTruthy()
    expect(screen.getByRole('menuitem', { name: 'Attach folder…' })).toBeTruthy()
    expect(screen.getByRole('menuitem', { name: 'Appearance' })).toBeTruthy()
    expect(screen.getByRole('menuitem', { name: 'Rename…' })).toBeTruthy()
    expect(screen.getByRole('menuitem', { name: 'Move up' })).toBeTruthy()
    expect(screen.getByRole('menuitem', { name: 'Move down' })).toBeTruthy()
    expect(screen.getByRole('menuitem', { name: 'Delete project' })).toBeTruthy()
    expect(screen.queryByRole('menuitem', { name: /reload|toggle tabs|(show|hide) tabs/i })).toBeNull()
    expect(parentContextMenu).not.toHaveBeenCalled()
    expect($contextMenu.get()).toBeNull()

    // Selecting Rename from the right-click menu keeps focus on the inline input and commits on Enter.
    fireEvent.click(screen.getByRole('menuitem', { name: 'Rename…' }))

    const input = await screen.findByRole('textbox', { name: 'Rename Alpha' })
    await waitFor(() => expect(window.document.activeElement).toBe(input))

    // While renaming, right-clicking the input opens edit verbs instead of the project menu without aborting rename,
    // and dismissing the edit menu with Escape returns keyboard focus to the rename input (PR #165345 review).
    fireEvent.contextMenu(input, { button: 2 })
    expect(await screen.findByRole('menuitem', { name: /paste/i })).toBeTruthy()
    expect(screen.queryByRole('menuitem', { name: 'Delete project' })).toBeNull()
    expect(input.isConnected).toBe(true)

    fireEvent.keyDown(screen.getByRole('menu'), { key: 'Escape' })
    await waitFor(() => expect($contextMenu.get()).toBeNull())
    await waitFor(() => expect(window.document.activeElement).toBe(input))

    // Normal keyboard typing & blur commit work again once focus returns to the rename input.
    fireEvent.change(window.document.activeElement!, { target: { value: 'Alpha Renamed' } })
    fireEvent.blur(window.document.activeElement!)

    await waitFor(() => expect(projectNames()).toEqual(['Alpha Renamed', 'Beta']))
    expect(
      agentPortalProjectsFor($portalAgentProjects.get(), localOwner).projects.find(p => p.id === alphaId)?.name
    ).toBe('Alpha Renamed')

    // Move down works from the project right-click menu too.
    fireEvent.contextMenu(item('Alpha Renamed'), { button: 2 })
    fireEvent.click(await screen.findByRole('menuitem', { name: 'Move down' }))

    await waitFor(() => expect(projectNames()).toEqual(['Beta', 'Alpha Renamed']))

    // Delete project opens its confirmation dialog from the right-click menu.
    fireEvent.contextMenu(item('Alpha Renamed'), { button: 2 })
    fireEvent.click(await screen.findByRole('menuitem', { name: 'Delete project' }))

    expect(await screen.findByText('Delete “Alpha Renamed”?')).toBeTruthy()
  })
})

it('offers the legacy project-filing import in the selected language', async () => {
  const french = { display: { language: 'fr' } }
  const configClient = { getConfig: async () => french, saveConfig: async () => ({ ok: true }) }
  requestGatewayForAgent.mockResolvedValue({ project: null, projects: [] })
  recordPortalBackendProjectSupport(remoteOwner, true)
  mergeBackendPortalProjects(remoteOwner, [{ id: 'p_one', name: 'One' }])
  moveSessionToPortalProject(remoteOwner, 's-old', 'p_one')
  const copy = portalProjectsCopy('fr')

  renderProjectList({
    wrapper: ({ children }) => (
      <I18nProvider configClient={configClient as never} initialLocale="fr">
        {children}
      </I18nProvider>
    )
  })

  expect(await screen.findByText(copy.importPrompt(1))).toBeTruthy()
  expect(screen.getByRole('button', { name: copy.importSync })).toBeTruthy()
  expect(screen.getByRole('button', { name: copy.importDismiss })).toBeTruthy()
})
