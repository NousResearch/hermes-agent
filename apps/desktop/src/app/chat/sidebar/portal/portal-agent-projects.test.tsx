// @vitest-environment jsdom
import { useStore } from '@nanostores/react'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { NewSessionSplitHandler } from '@/app/chat/new-session-drag'
import { AppContextMenu } from '@/app/context-menu/app-context-menu'
import { $contextMenu } from '@/app/context-menu/store'
import { StableNavigateProvider } from '@/app/stable-navigate'
import { ConfirmHost } from '@/components/confirm-host'
import { TooltipProvider } from '@/components/ui/tooltip'
import type { HermesApiRequest } from '@/global'
import type { SessionInfo } from '@/hermes'
import { I18nProvider } from '@/i18n'
import { agentSidebarKey } from '@/store/agent-sidebar-preferences'
import { completeDesktopBoot } from '@/store/boot'
import { _resetCodingStatusForTests } from '@/store/coding-status'
import { $confirmRequest } from '@/store/confirm'
import type * as GatewayStore from '@/store/gateway'
import { previewInterfaceMode } from '@/store/interface-mode'
import { $portalProjectOrderByAgent } from '@/store/portal-agent-order'
import { $portalProjectTrees, setPortalProjectTrees } from '@/store/portal-project-trees'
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
import {
  $activeProjectId,
  $projectTree,
  $startWorkSessionRequest,
  $worktreeDialog,
  setActiveProject
} from '@/store/projects'
import type * as ProjectsStore from '@/store/projects'
import { $activeSessionId, $selectedStoredSessionId } from '@/store/session'
import { $userSessionOpenRevision, _resetUserSessionOpenForTests } from '@/store/session-open-intent'
import { stubMenuDomApis } from '@/test/jsdom'
import { makeSessionInfo } from '@/test/session-info'

import type { SidebarSessionGroup } from '../projects/workspace-groups'
import { WorktreeDialog } from '../projects/worktree-dialog'
import { SimplifiedSessionList } from '../simplified-session-list'
import type { SimplifiedAgent } from '../use-simplified-agents'

import { PortalAgentProjects } from './portal-agent-projects'
import { portalProjectsCopy } from './portal-projects-copy'

const requestGatewayForAgent = vi.fn()

vi.mock('@/store/gateway', async importOriginal => ({
  ...(await importOriginal<typeof GatewayStore>()),
  activeGatewayConnectionId: () => 'ham',
  requestGatewayForAgent: (...args: unknown[]) => requestGatewayForAgent(...args)
}))

// The menu's write door: the backend answers with the new active id, as `projects.set_active` does.
vi.mock('@/store/projects', async importOriginal => {
  const actual = await importOriginal<typeof ProjectsStore>()

  return {
    ...actual,
    setActiveProject: vi.fn(async (id: null | string) => {
      actual.$activeProjectId.set(id)
    })
  }
})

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
  agentRoster?: readonly SimplifiedAgent[]
  onResume?: (id: string, row?: SessionInfo) => void
  gatewayOpen?: boolean
  sessionsByProject?: ReadonlyMap<string, SessionInfo[]>
  onNewSessionSplit?: NewSessionSplitHandler
  /** Render the project chats through the real row list, tag pills included. */
  sessionRows?: boolean
  /** A text search or status filter: projects open on their matches (HADESK-792). */
  searching?: boolean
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

  const list = (
    <TooltipProvider>
      <PortalAgentProjects
        agent={opts.agent ?? remoteAgent}
        agentRoster={opts.agentRoster}
        allAgentSessionIds={[]}
        gatewayOpen={opts.gatewayOpen ?? true}
        onNewSessionSplit={opts.onNewSessionSplit}
        owner={owner}
        projectCounts={projectCounts}
        projectFailed={projectFailed}
        projectHydrated={projectHydrated}
        projectLoading={projectLoading}
        projects={entry.projects}
        renderChats={(chats, worktreeTags) =>
          opts.sessionRows ? (
            <SimplifiedSessionList
              activeSessionId={null}
              ambiguousIds={new Set()}
              branchTags={worktreeTags}
              onArchiveSession={() => {}}
              onBranchSession={() => {}}
              onDeleteSession={() => {}}
              onResumeSession={(id, row) => opts.onResume?.(id, row)}
              onUpdate={() => {}}
              pinnedIds={new Set()}
              sessions={chats}
            />
          ) : (
            <div>
              {chats.map(chat => (
                <button key={chat.id} onClick={() => opts.onResume?.(chat.id, chat)} type="button">
                  {chat.title}
                </button>
              ))}
            </div>
          )
        }
        searching={opts.searching ?? false}
        sessionsByProject={sessionsByProject}
      />
    </TooltipProvider>
  )

  return render(
    opts.sessionRows ? (
      <MemoryRouter>
        <StableNavigateProvider>{list}</StableNavigateProvider>
      </MemoryRouter>
    ) : (
      list
    ),
    opts.wrapper ? { wrapper: opts.wrapper } : undefined
  )
}

beforeEach(() => {
  completeDesktopBoot()
  window.localStorage.clear()
  stubMenuDomApis()
  previewInterfaceMode('advanced')
  $portalAgentProjects.set({})
  $portalLocalProjectSessions.set({})
  $portalProjectExpanded.set({})
  $portalProjectSessions.set({})
  $portalProjectTrees.set({})
  $portalProjectOrderByAgent.set({})
  $projectTree.set([])
  requestGatewayForAgent.mockReset()
  $activeSessionId.set(null)
  $selectedStoredSessionId.set(null)
  $startWorkSessionRequest.set(null)
})

afterEach(() => {
  $contextMenu.set(null)
  cleanup()
  previewInterfaceMode(null)
  $portalProjectTrees.set({})
  $projectTree.set([])
  $activeSessionId.set(null)
  $selectedStoredSessionId.set(null)
  $startWorkSessionRequest.set(null)
  $confirmRequest.set(null)
  _resetUserSessionOpenForTests()
  $worktreeDialog.set(null)
  _resetCodingStatusForTests()
  vi.unstubAllGlobals()
})

describe('PortalAgentProjects New worktree', () => {
  function seedProjects(owner: { connectionId: string; profile: string }) {
    mergeBackendPortalProjects(owner, [
      { created_at: 100, folders: [], id: 'p_alpha', name: 'Alpha', primary_path: '/srv/alpha' },
      { created_at: 100, folders: [], id: 'p_plain', name: 'Plain', primary_path: '/srv/plain' }
    ])
    createPortalProject(owner, 'Chat folder')
  }

  it('puts the focusable Git action between New chat and the project menu and pins the row owner', async () => {
    const owner = { connectionId: 'ham', profile: 'research' }
    seedProjects(owner)
    const repoStatus = vi.fn(async (path: string) => (path === '/srv/alpha' ? { branch: 'main', files: [] } : null))
    vi.stubGlobal('hermesDesktop', { git: { repoStatus } })
    const onNewSessionSplit = vi.fn()
    $selectedStoredSessionId.set('chat-in-a-different-project')
    renderProjectList({
      agent: { ...remoteAgent, profile: 'research', targetProfile: 'research-target' },
      onNewSessionSplit,
      owner
    })

    const row = screen.getByRole('button', { name: /^Alpha/ })
    const actions = within(row.closest('.portal-project-item') as HTMLElement)
    // Reaching for a row is what asks Git: a sidebar full of projects probes none of them on its own.
    expect(repoStatus).not.toHaveBeenCalled()
    fireEvent.pointerEnter(row.closest('.portal-project-item') as HTMLElement)
    fireEvent.focus(screen.getByRole('button', { name: /^Plain/ }))
    const worktree = await actions.findByRole('button', { name: 'New worktree' })
    expect(actions.getAllByRole('button')).toEqual([
      row,
      actions.getByRole('button', { name: 'New chat in Alpha' }),
      worktree,
      actions.getByRole('button', { name: 'Project actions: Alpha' })
    ])
    await waitFor(() => expect(repoStatus).toHaveBeenCalledWith('/srv/plain'))
    expect(screen.getAllByRole('button', { name: 'New worktree' })).toEqual([worktree])

    expect(worktree.tabIndex).toBe(0)
    act(() => worktree.focus())
    expect(worktree.ownerDocument.activeElement).toBe(worktree)
    fireEvent.click(worktree)

    expect($worktreeDialog.get()).toMatchObject({
      owner: undefined,
      repoPath: '/srv/alpha',
      sessionOwner: { ...owner, targetProfile: 'research-target' }
    })
    expect($selectedStoredSessionId.get()).toBe('chat-in-a-different-project')
    expect(row.getAttribute('aria-expanded')).toBe('false')
    expect(onNewSessionSplit).not.toHaveBeenCalled()
    expect($startWorkSessionRequest.get()).toBeNull()
  })

  it('lists and creates from the clicked project’s remote repo only after confirmation', async () => {
    const owner = { connectionId: 'studio', profile: 'research' }
    seedProjects(owner)
    const repoStatus = vi.fn()
    const api = vi.fn(async (request: HermesApiRequest) => {
      const url = new URL(request.path, 'http://localhost')
      if (url.pathname === '/api/git/status') {
        return url.searchParams.get('path') === '/srv/alpha' ? { branch: 'main', files: [] } : null
      }
      if (url.pathname === '/api/git/base-branches') {
        return {
          branches: [
            { isDefault: true, isRemote: false, name: 'main' },
            { isRemote: true, name: 'origin/main' }
          ]
        }
      }
      if (url.pathname === '/api/git/worktree/add') {
        return { branch: 'my-work', path: '/srv/alpha/.worktrees/my-work' }
      }
      throw new Error(`Unexpected request ${url.pathname}`)
    })
    vi.stubGlobal('hermesDesktop', { api, git: { repoStatus } })
    $selectedStoredSessionId.set('chat-on-another-agent')
    const list = renderProjectList({ agent: { ...remoteAgent, ...owner }, owner })
    render(<WorktreeDialog />)
    fireEvent.pointerEnter(
      within(list.container)
        .getByRole('button', { name: /^Alpha/ })
        .closest('.portal-project-item') as HTMLElement
    )
    const worktree = await within(list.container).findByRole('button', { name: 'New worktree' })
    const adds = () => api.mock.calls.filter(([request]) => request.path === '/api/git/worktree/add')

    fireEvent.click(worktree)
    let dialog = within(await screen.findByRole('dialog', { name: 'New worktree' }))
    expect(((await dialog.findByRole('button', { name: 'New worktree' })) as HTMLButtonElement).disabled).toBe(true)
    fireEvent.change(await dialog.findByPlaceholderText('e.g. my-feature'), { target: { value: 'cancel-me' } })
    fireEvent.click(dialog.getByRole('button', { name: 'Cancel' }))
    expect($worktreeDialog.get()).toBeNull()
    expect(adds()).toHaveLength(0)
    expect($startWorkSessionRequest.get()).toBeNull()

    fireEvent.click(worktree)
    dialog = within(await screen.findByRole('dialog', { name: 'New worktree' }))
    await dialog.findByText('main')
    fireEvent.click(dialog.getByRole('button', { name: /branch off/i }))
    expect(screen.getByRole('option', { name: /^main/ })).toBeTruthy()
    fireEvent.click(screen.getByRole('option', { name: 'origin/main' }))
    fireEvent.change(dialog.getByPlaceholderText('e.g. my-feature'), { target: { value: 'my-work' } })
    expect(adds()).toHaveLength(0)
    fireEvent.click(dialog.getByRole('button', { name: 'New worktree' }))

    await waitFor(() =>
      expect($startWorkSessionRequest.get()).toMatchObject({ owner, path: '/srv/alpha/.worktrees/my-work' })
    )
    expect(adds()).toHaveLength(1)
    expect(adds()[0][0]).toMatchObject({
      ...owner,
      body: { base: 'origin/main', branch: 'my-work', path: '/srv/alpha' }
    })
    expect(repoStatus).not.toHaveBeenCalled()
  })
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
        { limit: 25, profile: 'default', project_id: 'p_mercury' },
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

  it('draws the default folder for a stored icon it cannot render (HADESK-811)', () => {
    mergeBackendPortalProjects(remoteOwner, [
      {
        created_at: 1,
        folders: [{ path: '/srv/t' }],
        icon: '🎯',
        id: 'p_emoji',
        name: 'Target',
        primary_path: '/srv/t'
      },
      {
        created_at: 2,
        folders: [{ path: '/srv/u' }],
        icon: 'not-a-codicon',
        id: 'p_unknown',
        name: 'Unknown',
        primary_path: '/srv/u'
      },
      {
        created_at: 3,
        folders: [{ path: '/srv/s' }],
        icon: 'squirrel',
        id: 'p_cli',
        name: 'Squirrel',
        primary_path: '/srv/s'
      }
    ])

    renderProjectList({})

    const glyph = (name: RegExp) => screen.getByRole('button', { name }).querySelector('.portal-project-icon')
    expect(glyph(/^Target/)?.classList.contains('codicon-folder')).toBe(true)
    expect(glyph(/^Unknown/)?.classList.contains('codicon-folder')).toBe(true)
    // A real codicon outside the picker's grid (set from the CLI) still draws as itself.
    expect(glyph(/^Squirrel/)?.classList.contains('codicon-squirrel')).toBe(true)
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

  it('lets a click collapse and reopen a project a search or filter opened, leaving its saved state alone (HADESK-792)', () => {
    const localOwner = { connectionId: null, profile: 'default' }
    const created = createPortalProject(localOwner, 'Local results')!
    const match = makeSessionInfo({ id: 'hit-1', profile: 'default', title: 'Matching chat' })

    renderProjectList({
      agent: { ...remoteAgent, connectionId: null },
      owner: localOwner,
      searching: true,
      sessionsByProject: new Map([[created.project.id, [match]]])
    })

    const row = screen.getByRole('button', { name: /^Local results/ })
    expect(row.getAttribute('aria-expanded')).toBe('true')
    expect(screen.getByText('Matching chat')).toBeTruthy()

    fireEvent.click(row)
    expect(row.getAttribute('aria-expanded')).toBe('false')
    expect(screen.queryByText('Matching chat')).toBeNull()
    expect($portalProjectExpanded.get()[created.project.id]).toBeUndefined()

    fireEvent.click(row)
    expect(row.getAttribute('aria-expanded')).toBe('true')
    expect(screen.getByText('Matching chat')).toBeTruthy()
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
        { limit: 25, profile: 'default', project_id: 'p_cutover' },
        15_000
      )
    })
  })

  it('lets an expanded project retry a failed first page without a fetch loop or a false empty state', async () => {
    const project = { id: 'p_retry', name: 'Atlas' }
    const key = portalProjectCacheKey(remoteOwner, project.id)
    mergeBackendPortalProjects(remoteOwner, [project])
    $portalProjectExpanded.set({ [project.id]: true })
    requestGatewayForAgent.mockRejectedValueOnce(new Error('timed out')).mockResolvedValueOnce({ project: null })

    const initial = renderProjectList({})
    await waitFor(() => expect($portalProjectSessions.get()[key]?.failed).toBe(true))
    initial.unmount()

    const failed = renderProjectList({})
    expect(screen.queryByText('0')).toBeNull()
    expect(screen.queryByRole('button', { name: 'New chat' })).toBeNull()
    expect(requestGatewayForAgent).toHaveBeenCalledTimes(1)
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }))

    await waitFor(() => expect($portalProjectSessions.get()[key]?.sessions).toEqual([]))
    expect(requestGatewayForAgent).toHaveBeenCalledTimes(2)
    expect(requestGatewayForAgent).toHaveBeenLastCalledWith(
      'ham',
      'default',
      'projects.project_sessions',
      { limit: 25, profile: 'default', project_id: project.id },
      15_000
    )
    failed.unmount()
    renderProjectList({})
    expect(screen.queryByRole('button', { name: 'Retry' })).toBeNull()
    expect(screen.getByRole('button', { name: 'New chat' })).toBeTruthy()
  })

  it('keeps recent chats visible beside Retry and keeps the failure out of search results', () => {
    const project = { id: 'p_recent', name: 'Atlas' }
    mergeBackendPortalProjects(remoteOwner, [project])
    $portalProjectExpanded.set({ [project.id]: true })
    setPortalProjectSessionsFailed(remoteOwner, project.id)
    const recent = makeSessionInfo({ id: 'recent', title: 'Latest design' })
    const sessionsByProject = new Map([[project.id, [recent]]])

    const failed = renderProjectList({ sessionsByProject })
    expect(screen.getByText('Latest design')).toBeTruthy()
    expect(screen.getByRole('button', { name: 'Retry' })).toBeTruthy()
    failed.unmount()

    renderProjectList({ searching: true, sessionsByProject })
    expect(screen.getByText('Latest design')).toBeTruthy()
    expect(screen.queryByRole('button', { name: 'Retry' })).toBeNull()
    expect(requestGatewayForAgent).not.toHaveBeenCalled()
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
        { limit: 25, profile: 'default', project_id: 'p_cutover' },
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

  it('takes the main chat and marks it user-opened for a folder-backed project when main is empty', () => {
    projectWithPath()
    renderProjectList({})
    const previousRevision = $userSessionOpenRevision.get()

    fireEvent.click(screen.getByRole('button', { name: 'New chat in Alpha' }))

    expect($startWorkSessionRequest.get()?.path).toBe('/srv/alpha')
    expect($userSessionOpenRevision.get()).toBeGreaterThan(previousRevision)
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
      profile: 'default',
      route: null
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

  it('offers Reveal for a project folder only where this computer has a file manager', async () => {
    createPortalProject(localOwner, 'Atlas', undefined, '/srv/atlas')
    const reveal = () => screen.queryByRole('menuitem', { name: /reveal/i })

    const view = renderProjectList({ agent: localAgent, owner: localOwner })
    openMenu('Atlas')
    expect(await screen.findByRole('menuitem', { name: 'Copy path' })).toBeTruthy()
    expect(reveal()).toBeTruthy()
    view.unmount()

    // A Webapp tab: the folder is on the gateway serving it, and the tab cannot reveal it.
    window.document.documentElement.dataset.hermesDesktopHost = 'browser'

    try {
      renderProjectList({ agent: localAgent, owner: localOwner })
      openMenu('Atlas')
      expect(await screen.findByRole('menuitem', { name: 'Copy path' })).toBeTruthy()
      expect(reveal()).toBeNull()
    } finally {
      delete window.document.documentElement.dataset.hermesDesktopHost
    }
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
      sessionsByProject: new Map([[alphaId, [{ id: 'session-1', title: 'Chat in Alpha' } as unknown as SessionInfo]]])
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
              <ConfirmHost />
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

  it('ignores IME composition Enter while renaming but commits on a plain Enter (HADESK-570)', async () => {
    const [alphaId] = seedProjects('Alpha')

    renderProjectList({ agent: localAgent, owner: localOwner })

    fireEvent.contextMenu(item('Alpha'), { button: 2 })
    fireEvent.click(await screen.findByRole('menuitem', { name: 'Rename…' }))

    const input = await screen.findByRole('textbox', { name: 'Rename Alpha' })

    await waitFor(() => expect(window.document.activeElement).toBe(input))

    fireEvent.change(input, { target: { value: 'Alpha Composed' } })

    // Composition commits carry isComposing or the legacy VK_PROCESSKEY keyCode;
    // neither may double as the rename shortcut.
    fireEvent.keyDown(input, { isComposing: true, key: 'Enter' })
    fireEvent.keyDown(input, { key: 'Enter', keyCode: 229 })

    const projectName = () =>
      agentPortalProjectsFor($portalAgentProjects.get(), localOwner).projects.find(p => p.id === alphaId)?.name

    expect(projectName()).toBe('Alpha')
    expect(input.isConnected).toBe(true)

    fireEvent.keyDown(input, { key: 'Enter' })

    await waitFor(() => expect(projectName()).toBe('Alpha Composed'))
  })
})

describe('PortalAgentProjects active project (#168436)', () => {
  function openMenu(name: string) {
    const trigger = screen.getByRole('button', { name: `Project actions: ${name}` })

    fireEvent.pointerDown(trigger, { button: 0, pointerType: 'mouse' })
    fireEvent.pointerUp(trigger, { button: 0, pointerType: 'mouse' })
    fireEvent.click(trigger)
  }

  afterEach(() => {
    $activeProjectId.set(null)
  })

  it('clears the active project from its own menu, then offers Set active again', async () => {
    mergeBackendPortalProjects(remoteOwner, [
      { created_at: 1, folders: [{ path: '/srv/live' }], id: 'p_live', name: 'Alpha Live', primary_path: '/srv/live' }
    ])
    $activeProjectId.set('p_live')

    renderProjectList({})
    openMenu('Alpha Live')

    fireEvent.click(await screen.findByRole('menuitem', { name: 'Clear active' }))

    expect(setActiveProject).toHaveBeenLastCalledWith(null)
    expect($activeProjectId.get()).toBeNull()
    await waitFor(() => expect(screen.queryByRole('menuitem', { name: 'Clear active' })).toBeNull())

    openMenu('Alpha Live')

    const setActive = await screen.findByRole('menuitem', { name: 'Set active' })

    expect(setActive.getAttribute('aria-disabled')).toBeNull()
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

describe('PortalAgentProjects worktree branch tags (HADESK-531)', () => {
  const localOwner = { connectionId: null, profile: 'default' }
  const localAgent = { ...remoteAgent, connectionId: null }
  const projectPath = '/home/me/projects/hermes-agent'

  const chat = (id: string, title: string, cwd: string): SessionInfo =>
    makeSessionInfo({ cwd, id, last_active: 100, message_count: 1, started_at: 100, title })

  function seedProject(groups: readonly SidebarSessionGroup[], owner = localOwner): string {
    const created = createPortalProject(owner, 'Hermes Agent')!
    const count = groups.reduce((n, group) => n + group.sessions.length, 0)

    setPortalProjectTrees(owner, [
      {
        id: created.project.id,
        label: 'Hermes Agent',
        path: projectPath,
        repos: [
          { groups: [...groups], id: projectPath, label: 'hermes-agent', path: projectPath, sessionCount: count }
        ],
        sessionCount: count
      }
    ])
    $portalProjectExpanded.set({ [created.project.id]: true })

    return created.project.id
  }

  function renderTagged(
    sessions: SessionInfo[],
    groups: readonly SidebarSessionGroup[],
    onResume?: (id: string, row?: SessionInfo) => void
  ) {
    const projectId = seedProject(groups)

    return renderProjectList({
      agent: localAgent,
      onResume,
      owner: localOwner,
      sessionRows: true,
      sessionsByProject: new Map([[projectId, sessions]])
    })
  }

  const twoLanes = (main: SessionInfo, feature: SessionInfo, kanbanLabel = 'branch') => [
    { id: 'main-lane', isMain: true, label: 'main', path: projectPath, sessions: [main] },
    {
      id: `${kanbanLabel}-lane`,
      label: kanbanLabel,
      path: `/home/me/.worktrees/${kanbanLabel}`,
      sessions: [feature]
    }
  ]

  it('renders name · branch tag · time for every row when Advanced spans two worktrees', () => {
    const main = chat('main-chat', 'Main work', projectPath)
    const feature = chat('feature-chat', 'Feature work', '/home/me/.worktrees/fix-dark-mode')

    renderTagged([main, feature], twoLanes(main, feature, 'fix-dark-mode'))

    const branchTag = screen.getByText('fix-dark-mode', { selector: '.portal-session-branch' })
    const rowButton = screen.getByRole('button', { name: 'Feature work, branch fix-dark-mode' })
    const row = rowButton.closest('.portal-session-row')!
    const meta = row.querySelector('.portal-session-meta')!

    // Chat name (inside its button), then the tag, then the time meta.
    expect(rowButton.querySelector('.portal-session-title')?.textContent).toBe('Feature work')
    expect(rowButton.compareDocumentPosition(branchTag) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
    expect(branchTag.compareDocumentPosition(meta) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()

    // The tag never becomes a button of its own; the row and its name stay the click target.
    expect(branchTag.closest('button')).toBeNull()
    expect(screen.getByText('main', { selector: '.portal-session-branch' })).toBeTruthy()
  })

  it('shows no tags anywhere in Simple mode', () => {
    const main = chat('main-chat', 'Main work', projectPath)
    const feature = chat('feature-chat', 'Feature work', '/home/me/.worktrees/fix-dark-mode')

    previewInterfaceMode('simple')
    const { container } = renderTagged([main, feature], twoLanes(main, feature, 'fix-dark-mode'))

    expect(container.querySelector('.portal-session-branch')).toBeNull()
    expect(screen.getByRole('button', { name: 'Feature work' })).toBeTruthy()
  })

  it('keeps the branch pill out of the tab order and drives its hoverable tip from row focus', () => {
    const main = chat('main-chat', 'Main work', projectPath)
    const feature = chat('feature-chat', 'Feature work', '/home/me/.worktrees/fix-dark-mode')

    renderTagged([main, feature], twoLanes(main, feature, 'fix-dark-mode'))

    const branchTag = screen.getByText('fix-dark-mode', { selector: '.portal-session-branch' })
    const rowButton = screen.getByRole('button', { name: 'Feature work, branch fix-dark-mode' })

    // The branch is already in the row's accessible name: the pill is visual only and adds no
    // extra tab stop to ArrowUp/ArrowDown row focus.
    expect(branchTag.getAttribute('aria-hidden')).toBe('true')
    expect(branchTag.getAttribute('tabindex')).toBeNull()
    expect(branchTag.tabIndex).toBe(-1)

    // A real Tab puts the document in keyboard modality before focus lands on the row button;
    // jsdom never matches `:focus-visible`, so state the ring Chromium would paint.
    fireEvent.keyDown(rowButton, { key: 'Tab' })
    const nativeMatches = rowButton.matches.bind(rowButton)

    Object.defineProperty(rowButton, 'matches', {
      configurable: true,
      value: (selector: string) => (selector === ':focus-visible' ? true : nativeMatches(selector))
    })

    act(() => rowButton.focus())

    const tooltip = screen.getByRole('tooltip')
    expect(tooltip.textContent).toBe('~/.worktrees/fix-dark-mode')

    fireEvent.keyDown(branchTag.ownerDocument, { key: 'Escape' })

    expect(screen.queryByRole('tooltip')).toBeNull()
  })

  it('reads lanes from its own owner store instead of the global active-profile tree', () => {
    const main = chat('main-chat', 'Main work', projectPath)
    const feature = chat('feature-chat', 'Feature work', '/home/me/.worktrees/fix-dark-mode')
    const projectId = seedProject(twoLanes(main, feature, 'fix-dark-mode'))
    const count = 2

    // Decoy global tree for the active profile: one lane owns both chats, so using it would hide
    // every tag. The local owner's own lanes must win.
    $projectTree.set([
      {
        id: projectId,
        label: 'Hermes Agent',
        path: projectPath,
        repos: [
          {
            groups: [{ id: 'main-only', isMain: true, label: 'main', path: projectPath, sessions: [main, feature] }],
            id: projectPath,
            label: 'hermes-agent',
            path: projectPath,
            sessionCount: count
          }
        ],
        sessionCount: count
      }
    ])

    renderProjectList({
      agent: localAgent,
      owner: localOwner,
      sessionRows: true,
      sessionsByProject: new Map([[projectId, [main, feature]]])
    })

    expect(screen.getByText('main', { selector: '.portal-session-branch' })).toBeTruthy()
    expect(screen.getByText('fix-dark-mode', { selector: '.portal-session-branch' })).toBeTruthy()
  })

  it('carries hydrated lane rows into a fresh projects.tree lane structure', () => {
    const main = chat('main-chat', 'Main work', projectPath)
    const feature = chat('feature-chat', 'Feature work', projectPath)
    const created = createPortalProject(localOwner, 'Hermes Agent')!
    const projectId = created.project.id
    const count = 2

    $portalProjectExpanded.set({ [projectId]: true })
    setPortalProjectTrees(
      localOwner,
      [
        {
          id: projectId,
          label: 'Hermes Agent',
          path: projectPath,
          repos: [
            {
              groups: [
                { id: 'main-lane', isMain: true, label: 'main', path: projectPath, sessions: [main] },
                { id: 'feature-lane', label: 'fix-dark-mode', path: projectPath, sessions: [feature] }
              ],
              id: projectPath,
              label: 'hermes-agent',
              path: projectPath,
              sessionCount: count
            }
          ],
          sessionCount: count
        }
      ],
      true
    )

    // A full tree refresh owns the lane structure (same-root lanes share a path here), so only the
    // carried hydrated rows can tell main and feature apart.
    setPortalProjectTrees(localOwner, [
      {
        id: projectId,
        label: 'Hermes Agent',
        path: projectPath,
        repos: [
          {
            groups: [
              { id: 'main-lane', isMain: true, label: 'main', path: projectPath, sessions: [] },
              { id: 'feature-lane', label: 'fix-dark-mode', path: projectPath, sessions: [] },
              { id: 'new-lane', label: 'new-branch', path: projectPath, sessions: [] }
            ],
            id: projectPath,
            label: 'hermes-agent',
            path: projectPath,
            sessionCount: count
          }
        ],
        sessionCount: count
      }
    ])

    renderProjectList({
      agent: localAgent,
      owner: localOwner,
      sessionRows: true,
      sessionsByProject: new Map([[projectId, [main, feature]]])
    })

    expect(screen.getByText('main', { selector: '.portal-session-branch' })).toBeTruthy()
    expect(screen.getByText('fix-dark-mode', { selector: '.portal-session-branch' })).toBeTruthy()
  })

  it('keeps the row click opening its chat when the tag is clicked', () => {
    const main = chat('main-chat', 'Main work', projectPath)
    const feature = chat('feature-chat', 'Feature work', '/home/me/.worktrees/fix-dark-mode')
    const onResume = vi.fn()

    renderTagged([main, feature], twoLanes(main, feature, 'fix-dark-mode'), onResume)

    fireEvent.click(screen.getByText('fix-dark-mode', { selector: '.portal-session-branch' }))

    expect(onResume).toHaveBeenCalledWith('feature-chat', expect.objectContaining({ id: 'feature-chat' }))
  })
})

describe('PortalAgentProjects sharing (HADESK-1097)', () => {
  const opsAgent = { ...remoteAgent, id: '["ham","ops"]', label: 'Ops', profile: 'ops' }
  const roster = [remoteAgent, opsAgent]

  function seedShared(agents: string[] | undefined) {
    mergeBackendPortalProjects(remoteOwner, [
      {
        agents,
        created_at: 1,
        folders: [{ is_primary: true, path: '/srv/shared' }],
        id: 'p_shared',
        name: 'Shared',
        primary_path: '/srv/shared'
      }
    ])
  }

  function openMenu(name: string) {
    const trigger = screen.getByRole('button', { name: `Project actions: ${name}` })
    fireEvent.pointerDown(trigger, { button: 0, pointerType: 'mouse' })
    fireEvent.pointerUp(trigger, { button: 0, pointerType: 'mouse' })
    fireEvent.click(trigger)
  }

  it('shows a shared badge and shares with the checked agents, never none', async () => {
    seedShared(['default', 'ops'])
    requestGatewayForAgent.mockResolvedValue({
      project: {
        agents: ['default'],
        created_at: 1,
        folders: [{ is_primary: true, path: '/srv/shared' }],
        id: 'p_shared',
        name: 'Shared',
        primary_path: '/srv/shared'
      }
    })

    const { container } = renderProjectList({ agentRoster: roster })

    const badge = container.querySelector('[data-slot="portal-project-shared"]')
    expect(badge?.textContent).toBe('2')

    openMenu('Shared')
    fireEvent.click(await screen.findByRole('menuitem', { name: 'Share with agents…' }))

    const dialog = await screen.findByRole('dialog')
    const current = within(dialog).getByRole('checkbox', { name: 'Hermes' })
    const ops = within(dialog).getByRole('checkbox', { name: 'Ops' })
    expect(current.getAttribute('data-state')).toBe('checked')
    expect(ops.getAttribute('data-state')).toBe('checked')

    fireEvent.click(ops)
    expect(ops.getAttribute('data-state')).toBe('unchecked')
    expect(current.hasAttribute('disabled')).toBe(true)

    fireEvent.click(within(dialog).getByRole('button', { name: 'Save' }))

    await waitFor(() =>
      expect(requestGatewayForAgent).toHaveBeenCalledWith(
        'ham',
        'default',
        'projects.set_agents',
        { agents: ['default'], id: 'p_shared', profile: 'default' },
        expect.anything(),
        undefined,
        { spawnPriority: 'foreground' }
      )
    )
  })

  it('offers Remove from this agent before Delete for all agents', async () => {
    seedShared(['default', 'ops'])
    requestGatewayForAgent.mockResolvedValue({
      project: {
        agents: ['ops'],
        created_at: 1,
        folders: [{ is_primary: true, path: '/srv/shared' }],
        id: 'p_shared',
        name: 'Shared',
        primary_path: '/srv/shared'
      }
    })

    renderProjectList({ agentRoster: roster })

    openMenu('Shared')
    fireEvent.click(await screen.findByRole('menuitem', { name: 'Delete project' }))

    const dialog = await screen.findByRole('dialog')
    expect(within(dialog).getByText('Delete “Shared”?')).toBeTruthy()
    expect(within(dialog).getByRole('button', { name: 'Delete for all agents' })).toBeTruthy()
    fireEvent.click(within(dialog).getByRole('button', { name: 'Remove from Hermes' }))

    await waitFor(() =>
      expect(requestGatewayForAgent).toHaveBeenCalledWith(
        'ham',
        'default',
        'projects.set_agents',
        { agents: ['ops'], id: 'p_shared', profile: 'default' },
        expect.anything(),
        undefined,
        { spawnPriority: 'foreground' }
      )
    )
    expect(requestGatewayForAgent).not.toHaveBeenCalledWith(
      'ham',
      'default',
      'projects.delete',
      expect.anything(),
      expect.anything(),
      undefined,
      expect.anything()
    )
  })

  it('hides sharing on a legacy project and on a single-agent machine', async () => {
    seedShared(undefined)
    const legacy = renderProjectList({ agentRoster: roster })

    expect(legacy.container.querySelector('[data-slot="portal-project-shared"]')).toBeNull()
    openMenu('Shared')
    expect(await screen.findByRole('menuitem', { name: 'Delete project' })).toBeTruthy()
    expect(screen.queryByRole('menuitem', { name: 'Share with agents…' })).toBeNull()
    legacy.unmount()

    seedShared(['default', 'ops'])
    renderProjectList({})

    openMenu('Shared')
    expect(await screen.findByRole('menuitem', { name: 'Delete project' })).toBeTruthy()
    expect(screen.queryByRole('menuitem', { name: 'Share with agents…' })).toBeNull()
  })
})
