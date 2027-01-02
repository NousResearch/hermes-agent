// @vitest-environment jsdom
import { waitFor } from '@testing-library/react'
import { atom } from 'nanostores'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { setApiRequestConnection } from '@/api/client'
import { NO_PROJECT_ID, type SidebarProjectTree } from '@/app/chat/sidebar/projects/workspace-groups'
import { $pinnedSessionIds, $sidebarAgentsGrouped, pinSession, setSidebarAgentsGrouped } from '@/store/layout'
import { $activeGatewayProfile, $profiles, $profileScope, ALL_PROFILES, setShowAllProfiles } from '@/store/profile'
import { $currentCwd, $selectedStoredSessionId, $sessions, applyConfiguredDefaultProjectDir } from '@/store/session'
import { deferred } from '@/test/deferred'
import type { ProjectInfo, SessionInfo } from '@/types/hermes'

import { $confirmRequest, runConfirm, settleConfirm } from './confirm'
import { $projectScope, ALL_PROJECTS } from './project-scope'
import {
  $activeProjectId,
  $projects,
  $projectsRpcAvailable,
  $projectTree,
  $reposScanning,
  addProjectFolder,
  addProjectFolders,
  applyRenamedSessionTitle,
  createProject,
  deleteProject,
  enterProject,
  fetchProjectSessions,
  followActiveSessionCwd,
  openProjectCreate,
  pickProjectFolder,
  pickProjectFolders,
  projectIdForCwd,
  projectNameForCwd,
  refreshProjects,
  refreshProjectTree,
  resolveNewSessionCwd,
  scanAndRecordRepos,
  startWorkInRepo,
  updateProject
} from './projects'
import {
  $removedSessionIds,
  $sessionMutationsInFlight,
  beginSessionMutation,
  endSessionMutation,
  tombstoneSessions
} from './session-removal'

vi.mock('@/i18n', () => ({
  translateNow: (key: string) => key
}))

vi.mock('@/store/notifications', () => ({
  notify: vi.fn()
}))

vi.mock('@/lib/desktop-fs', () => ({
  desktopDefaultCwd: vi.fn(),
  desktopFsProfile: vi.fn(),
  isDesktopFsRemoteMode: vi.fn(),
  selectDesktopPaths: vi.fn(),
  writeDesktopFileText: vi.fn()
}))

vi.mock('@/store/gateway', () => ({
  $gateway: atom(null),
  activeGateway: vi.fn(),
  activeGatewayConnectionId: vi.fn(() => null),
  isActivePrimary: vi.fn(() => true),
  ensureActiveGatewayOpen: vi.fn()
}))

vi.mock('@/lib/desktop-git', async importOriginal => ({
  ...((await importOriginal()) as Record<string, unknown>),
  desktopGit: vi.fn()
}))

vi.mock('@/hermes', () => ({
  getHermesConfig: vi.fn(),
  getProfiles: vi.fn(),
  hermesApi: vi.fn(),
  setApiRequestProfile: vi.fn(),
  STARTUP_REQUEST_TIMEOUT_MS: 1000
}))

const fs = await import('@/lib/desktop-fs')
const desktopDefaultCwd = vi.mocked(fs.desktopDefaultCwd)
const isDesktopFsRemoteMode = vi.mocked(fs.isDesktopFsRemoteMode)
const selectDesktopPaths = vi.mocked(fs.selectDesktopPaths)

const gw = await import('@/store/gateway')
const activeGateway = vi.mocked(gw.activeGateway)
const activeGatewayConnectionId = vi.mocked(gw.activeGatewayConnectionId)
const gatewayAtom = gw.$gateway

const git = await import('@/lib/desktop-git')
const desktopGit = vi.mocked(git.desktopGit)

const hermes = await import('@/hermes')
const getHermesConfig = vi.mocked(hermes.getHermesConfig)
const hermesApi = vi.mocked(hermes.hermesApi)
const notifications = await import('@/store/notifications')
const notify = vi.mocked(notifications.notify)

// Describes that never set these would otherwise inherit a value a shuffled
// earlier test left behind (a relayed connection id, remote mode).
beforeEach(() => {
  activeGatewayConnectionId.mockReturnValue(null)
  isDesktopFsRemoteMode.mockReturnValue(false)
})

describe('project scope', () => {
  beforeEach(() => {
    window.localStorage.clear()
    $projectScope.set(ALL_PROJECTS)
  })

  it('persists the scope to localStorage', () => {
    enterProject('p_abc')
    expect(window.localStorage.getItem('hermes.desktop.projectScope')).toBe('p_abc')
  })
})

describe('projects RPC profile forwarding', () => {
  it('distinguishes a failed drill-in from an empty project', async () => {
    const failure = new Error('gateway read failed')
    const request = vi.fn().mockRejectedValueOnce(failure).mockResolvedValueOnce({ project: null })
    activeGateway.mockReturnValue({ connectionState: 'open', request } as unknown as ReturnType<typeof activeGateway>)
    await expect(fetchProjectSessions('p_123')).rejects.toBe(failure)
    await expect(fetchProjectSessions('p_123')).resolves.toBeNull()
  })

  beforeEach(() => {
    vi.clearAllMocks()
    $activeGatewayProfile.set('default')
    $profiles.set([{ is_default: true, name: 'default' } as never])
    $activeProjectId.set(null)
    $projectTree.set([])
    setShowAllProfiles(false)
  })

  it('forwards the normalized active profile to project read RPCs', async () => {
    const request = vi.fn(async () => ({ active_id: null, projects: [], scoped_session_ids: [] }))
    const gateway = { connectionState: 'open', request }
    activeGateway.mockReturnValue(gateway as never)
    gatewayAtom.set(gateway as never)
    $activeGatewayProfile.set('  coder  ')

    await refreshProjects()
    await refreshProjectTree()
    await fetchProjectSessions('p_123')

    expect(request).toHaveBeenNthCalledWith(1, 'projects.list', { profile: 'coder' })
    expect(request).toHaveBeenNthCalledWith(2, 'projects.tree', { preview_limit: 3, profile: 'coder' })
    expect(request).toHaveBeenNthCalledWith(3, 'projects.project_sessions', {
      profile: 'coder',
      project_id: 'p_123'
    })
  })

  it('keeps unchanged project nodes by reference across tree refreshes (#77591)', async () => {
    const payload = () => ({
      active_id: null,
      projects: [
        { id: 'p_a', label: 'a', path: '/a', repos: [], sessionCount: 1, sessionIds: ['s1'] },
        { id: 'p_b', label: 'b', path: '/b', repos: [], sessionCount: 0, sessionIds: [] }
      ],
      scoped_session_ids: ['s1']
    })

    const next = payload()
    next.projects[1] = { ...next.projects[1], sessionCount: 1, sessionIds: ['s2'] }

    const request = vi
      .fn()
      .mockResolvedValueOnce(payload())
      .mockResolvedValueOnce(payload())
      .mockResolvedValueOnce(next)

    const gateway = { connectionState: 'open', request }
    activeGateway.mockReturnValue(gateway as never)
    gatewayAtom.set(gateway as never)

    await refreshProjectTree()
    const first = $projectTree.get()

    await refreshProjectTree()
    expect($projectTree.get()).toBe(first)

    await refreshProjectTree()
    expect($projectTree.get()).not.toBe(first)
    expect($projectTree.get()[0]).toBe(first[0])
    expect($projectTree.get()[1].sessionIds).toEqual(['s2'])
  })

  it('skips project reads in the all-profiles view rather than forwarding its sentinel', async () => {
    const request = vi.fn()
    const gateway = { connectionState: 'open', request }
    activeGateway.mockReturnValue(gateway as never)
    gatewayAtom.set(gateway as never)
    $profiles.set([{ is_default: true, name: 'default' } as never, { is_default: false, name: 'work' } as never])
    setShowAllProfiles(true)

    await refreshProjects()
    await refreshProjectTree()
    await fetchProjectSessions('p_123')

    expect(request).not.toHaveBeenCalled()
    setShowAllProfiles(false)
  })

  it('uses the active profile when a persisted all-profiles preference is hidden for one profile', async () => {
    const project = { id: 'p_123', label: 'P', path: null, repos: [], sessionCount: 0 } as SidebarProjectTree

    const request = vi.fn(async (method: string) =>
      method === 'projects.project_sessions' ? { project } : { active_id: null, projects: [], scoped_session_ids: [] }
    )

    const gateway = { connectionState: 'open', request }

    activeGateway.mockReturnValue(gateway as never)
    gatewayAtom.set(gateway as never)
    setShowAllProfiles(true)

    await refreshProjects()
    await refreshProjectTree()
    await expect(fetchProjectSessions('p_123')).resolves.toBe(project)

    expect(request).toHaveBeenNthCalledWith(1, 'projects.list', { profile: 'default' })
    expect(request).toHaveBeenNthCalledWith(2, 'projects.tree', { preview_limit: 3, profile: 'default' })
    expect(request).toHaveBeenNthCalledWith(3, 'projects.project_sessions', {
      profile: 'default',
      project_id: 'p_123'
    })
    setShowAllProfiles(false)
  })
})

describe('resolveNewSessionCwd', () => {
  beforeEach(() => {
    $projectScope.set(ALL_PROJECTS)
    applyConfiguredDefaultProjectDir('/home/user/configured')
    $currentCwd.set('')
    $selectedStoredSessionId.set(null)
    $sessions.set([])
    // Reset focused-session projections by clearing the inputs they read.
    // $focusedStoredSessionId falls back to $selectedStoredSessionId.
    // $focusedSessionState needs a runtime — leave it empty via no session states.
  })

  afterEach(() => {
    applyConfiguredDefaultProjectDir(null)
    $projectScope.set(ALL_PROJECTS)
    $currentCwd.set('')
    $selectedStoredSessionId.set(null)
    $sessions.set([])
  })

  it('starts a chat detached inside Home, ignoring the configured default dir', () => {
    // Attaching the default dir here would move the new chat out of Home the
    // moment it was created — "no folder" is what the bucket means.
    enterProject(NO_PROJECT_ID)

    expect(resolveNewSessionCwd()).toBe('')
  })

  it('starts a chat in Home even when scoped into a project', () => {
    $projectTree.set([{ id: 'p_app1', label: 'app1', path: '/work/app1', repos: [] } as never])
    enterProject('p_app1')

    expect(resolveNewSessionCwd()).toBe('/home/user/configured')
    applyConfiguredDefaultProjectDir(null)
    expect(resolveNewSessionCwd()).toBe('')
  })

  it('does not inherit the focused session workspace — new chat uses the configured default', () => {
    // Regression for #71873 / #80213: after a restart the focused session is
    // usually the just-resumed one, whose stored cwd can be a stale fallback
    // (e.g. the user's home dir on Windows). A new chat must NOT land there —
    // it falls through to the configured default project dir.
    $selectedStoredSessionId.set('sess-a')
    $sessions.set([
      {
        archived: false,
        cwd: 'C:\\Users\\sonny',
        ended_at: null,
        id: 'sess-a',
        input_tokens: 0,
        is_active: true,
        last_active: 0,
        message_count: 1,
        model: null,
        output_tokens: 0,
        started_at: 0,
        title: 'work'
      } as never
    ])

    expect(resolveNewSessionCwd()).toBe('/home/user/configured')
  })

  it('does not re-attach a remembered cwd when the focused session is detached', () => {
    $currentCwd.set('/Users/me/stale-remembered')
    $selectedStoredSessionId.set('sess-detached')
    $sessions.set([
      {
        archived: false,
        cwd: null,
        ended_at: null,
        id: 'sess-detached',
        input_tokens: 0,
        is_active: true,
        last_active: 0,
        message_count: 1,
        model: null,
        output_tokens: 0,
        started_at: 0,
        title: 'loose'
      } as never
    ])

    // Focused session has no workspace → fall through to configured default,
    // not the stale $currentCwd from an earlier chat.
    expect(resolveNewSessionCwd()).toBe('/home/user/configured')
  })
})

describe('projectNameForCwd', () => {
  const treeNode = (
    over: Partial<SidebarProjectTree> & Pick<SidebarProjectTree, 'id' | 'label'>
  ): SidebarProjectTree => ({
    path: null,
    repos: [],
    sessionCount: 0,
    ...over
  })

  beforeEach(() => {
    $projectTree.set([])
  })

  it('names the explicit project owning the cwd (longest path match)', () => {
    $projectTree.set([
      treeNode({ id: 'p_web', label: 'Website', path: '/repos/website' }),
      treeNode({ id: 'p_api', label: 'API', path: '/repos/api' })
    ])

    expect(projectNameForCwd('/repos/website/src/app')).toBe('Website')
  })

  it('matches nested repo and worktree paths, not just the project root', () => {
    $projectTree.set([
      treeNode({
        id: 'p_mono',
        label: 'Monorepo',
        path: '/repos/mono',
        repos: [
          {
            id: 'r1',
            label: 'mono',
            path: '/repos/mono',
            sessionCount: 0,
            groups: [{ id: 'g1', label: 'feature', path: '/elsewhere/mono-feature', sessions: [] }]
          }
        ]
      })
    ])

    // A linked worktree lives OUTSIDE the project root but still belongs to it.
    expect(projectNameForCwd('/elsewhere/mono-feature/src')).toBe('Monorepo')
  })

  it('matches nested Windows paths across separator and case differences', () => {
    $projectTree.set([treeNode({ id: 'p_win', label: 'Windows app', path: 'C:\\Repos\\App' })])

    expect(projectIdForCwd('c:/repos/app/src')).toBe('p_win')
    expect(projectNameForCwd('c:/repos/app/src')).toBe('Windows app')
  })

  it('ignores auto-projects and the No-project bucket (no named identity)', () => {
    $projectTree.set([
      treeNode({ id: '/repos/loose', label: 'loose', path: '/repos/loose', isAuto: true }),
      treeNode({ id: '__no_project__', label: 'No project', path: null, isNoProject: true })
    ])

    expect(projectNameForCwd('/repos/loose/src')).toBeNull()
  })

  it('returns null for a cwd in no project and for a blank cwd', () => {
    $projectTree.set([treeNode({ id: 'p_web', label: 'Website', path: '/repos/website' })])

    expect(projectNameForCwd('/somewhere/else')).toBeNull()
    expect(projectNameForCwd('')).toBeNull()
  })
})

// Filing a chat into a project is metadata-only: its cwd stays where it was, and
// the tree still lists that cwd as one of the project's repo lanes. The matchers
// must not turn such a lane into a folder the project owns (#164194). The tree
// node's own `folders` is the only input: `$projects` stays empty here, as it does
// in the default sidebar at startup.
describe('project ownership of a cwd (#164194)', () => {
  const lane = (path: string, groups: SidebarProjectTree['repos'][number]['groups'] = []) => ({
    groups,
    id: path,
    label: path.split('/').pop() ?? path,
    path,
    sessionCount: 1
  })

  const treeNode = (
    over: Partial<SidebarProjectTree> & Pick<SidebarProjectTree, 'id' | 'label'>
  ): SidebarProjectTree => ({
    path: null,
    repos: [],
    sessionCount: 0,
    ...over
  })

  beforeEach(() => {
    $projects.set([])
    $projectTree.set([])
  })

  afterEach(() => {
    $projectTree.set([])
  })

  it('does not claim the cwd of a chat filed into the project from outside its folders', () => {
    $projectTree.set([
      treeNode({
        folders: ['/repos/shop'],
        id: 'p_shop',
        label: 'Shop',
        path: '/repos/shop',
        repos: [lane('/home/me'), lane('/repos/shop')]
      })
    ])

    expect(projectNameForCwd('/home/me')).toBeNull()
    expect(projectIdForCwd('/home/me')).toBeNull()
    expect(projectNameForCwd('/home/me/notes')).toBeNull()
    expect(projectIdForCwd('/home/me/notes')).toBeNull()
    // The project's own folder still resolves.
    expect(projectNameForCwd('/repos/shop/src')).toBe('Shop')
    expect(projectIdForCwd('/repos/shop/src')).toBe('p_shop')
  })

  it('leaves a folder shared by filed chats of several projects unowned instead of naming the first one scanned', () => {
    $projectTree.set(
      ['Alpha', 'Beta', 'Gamma'].map(label =>
        treeNode({
          folders: [`/repos/${label.toLowerCase()}`],
          id: `p_${label.toLowerCase()}`,
          label,
          path: `/repos/${label.toLowerCase()}`,
          repos: [lane('/home/me/workspace')]
        })
      )
    )

    expect(projectNameForCwd('/home/me/workspace')).toBeNull()
    expect(projectIdForCwd('/home/me/workspace')).toBeNull()
  })

  it('still owns secondary declared folders and the linked worktrees of repos inside its folders', () => {
    $projectTree.set([
      treeNode({
        folders: ['/repos/mono', '/repos/mono-docs'],
        id: 'p_mono',
        label: 'Monorepo',
        path: '/repos/mono',
        repos: [
          lane('/repos/mono', [
            { id: 'main', isMain: true, label: 'main', path: '/repos/mono', sessions: [] },
            { id: 'feature', label: 'feature', path: '/elsewhere/mono-feature', sessions: [] }
          ]),
          lane('/repos/mono-docs')
        ]
      })
    ])

    expect(projectNameForCwd('/repos/mono-docs/guide')).toBe('Monorepo')
    expect(projectIdForCwd('/repos/mono-docs/guide')).toBe('p_mono')
    expect(projectNameForCwd('/elsewhere/mono-feature/src')).toBe('Monorepo')
    expect(projectIdForCwd('/elsewhere/mono-feature/src')).toBe('p_mono')
  })

  it('owns only the declared folder when it sits inside a larger repo, like the backend', () => {
    // The tree seeds the repo root above a declared folder as a lane; its sibling
    // folders belong to no project (projects_db.project_for_path agrees).
    $projectTree.set([
      treeNode({
        folders: ['/repos/mono/packages/app'],
        id: 'p_app',
        label: 'App',
        path: '/repos/mono/packages/app',
        repos: [lane('/repos/mono')]
      })
    ])

    expect(projectIdForCwd('/repos/mono/packages/app/src')).toBe('p_app')
    expect(projectNameForCwd('/repos/mono/packages/tools')).toBeNull()
    expect(projectIdForCwd('/repos/mono/packages/tools')).toBeNull()
  })

  it('owns nothing when the project declares no folders but has chats filed from outside', () => {
    // An empty `folders` list is not a missing one: the backend sends `[]` for a
    // project with no folders, so its filed lanes must not count.
    $projectTree.set([treeNode({ folders: [], id: 'p_notes', label: 'Notes', repos: [lane('/home/me')] })])

    expect(projectNameForCwd('/home/me')).toBeNull()
    expect(projectIdForCwd('/home/me')).toBeNull()
  })

  it('keeps every tree path for a node that carries no folders (auto project or older backend)', () => {
    $projectTree.set([
      treeNode({ id: 'p_old', label: 'Older backend', path: '/repos/old', repos: [lane('/srv/shared')] }),
      treeNode({ id: '/srv/auto', isAuto: true, label: 'auto', path: '/srv/auto', repos: [lane('/srv/auto')] })
    ])

    expect(projectNameForCwd('/srv/shared')).toBe('Older backend')
    expect(projectIdForCwd('/srv/shared')).toBe('p_old')
    expect(projectIdForCwd('/srv/auto/src')).toBe('/srv/auto')
  })

  it('matches an NFD spelling of an NFC-declared folder, and its lanes, like the sidebar', () => {
    const nfc = '/work/caf\u00e9'
    const nfd = '/work/cafe\u0301'
    $projectTree.set([
      treeNode({ folders: [nfc], id: 'p_cafe', label: 'Cafe', path: nfc, repos: [lane(`${nfd}/app`)] })
    ])

    for (const cwd of [nfd, `${nfd}/src`, `${nfd}/app/lib`]) {
      expect(projectIdForCwd(cwd)).toBe('p_cafe')
      expect(projectNameForCwd(cwd)).toBe('Cafe')
    }
  })

  it('lets a nested project folder beat a parent project lane filed from inside it', () => {
    $projectTree.set([
      treeNode({
        folders: ['/root'],
        id: 'p_parent',
        label: 'Parent',
        path: '/root',
        repos: [lane('/root/child/deep')]
      }),
      treeNode({ folders: ['/root/child'], id: 'p_child', label: 'Child', path: '/root/child' })
    ])

    expect(projectIdForCwd('/root/child/deep')).toBe('p_child')
    expect(projectNameForCwd('/root/child/deep/x')).toBe('Child')
    expect(projectNameForCwd('/root/other')).toBe('Parent')
  })
})

describe('startWorkInRepo remote capability gate (#81724)', () => {
  it('names the stale-backend remedy when a remote gateway lacks the worktree route', async () => {
    isDesktopFsRemoteMode.mockReturnValue(true)
    desktopGit.mockReturnValue({
      worktreeAdd: vi.fn(async () => {
        throw new Error(
          'Expected JSON from https://vps/api/git/worktree/add but got HTML (status 404). The endpoint is likely missing on the Hermes backend.'
        )
      })
    } as never)

    // The i18n mock echoes keys, so the surfaced error is the catalog key.
    await expect(startWorkInRepo('/srv/repo', { branch: 'x' })).rejects.toThrow('sidebar.projects.worktreeStaleBackend')
  })

  it('re-throws real git failures untouched (a remote 400 is not a capability verdict)', async () => {
    isDesktopFsRemoteMode.mockReturnValue(true)
    desktopGit.mockReturnValue({
      worktreeAdd: vi.fn(async () => {
        throw new Error("400: fatal: 'stale' is not a commit")
      })
    } as never)

    await expect(startWorkInRepo('/srv/repo', { branch: 'x' })).rejects.toThrow('not a commit')
  })
})

describe('startWorkInRepo asking to make a folder a Git repository', () => {
  const refusal = `409: ${JSON.stringify({ detail: { code: 'worktree_needs_git_init', path: '/srv/plain' } })}`

  afterEach(() => {
    setApiRequestConnection(null)
    settleConfirm(false)
  })

  it('retries through the route it asked about, and drops the answer once the route moved', async () => {
    isDesktopFsRemoteMode.mockReturnValue(true)

    const asked = vi.fn(async (_repo: string, options?: { initGit?: boolean }) => {
      if (!options?.initGit) {
        throw new Error(refusal)
      }

      return { branch: 'x', path: '/srv/plain/.worktrees/x', repoRoot: '/srv/plain' }
    })

    const elsewhere = vi.fn(async () => ({ branch: 'x', path: '/other/.worktrees/x', repoRoot: '/other' }))
    desktopGit.mockReturnValueOnce({ worktreeAdd: asked } as never).mockReturnValue({ worktreeAdd: elsewhere } as never)

    const kept = startWorkInRepo('/srv/plain', { branch: 'x' })
    await waitFor(() => expect($confirmRequest.get()?.title).toBe('sidebar.projects.gitInitTitle'))
    settleConfirm(true)
    await expect(kept).resolves.toEqual({ branch: 'x', path: '/srv/plain/.worktrees/x' })
    expect(asked).toHaveBeenLastCalledWith('/srv/plain', { branch: 'x', initGit: true })
    expect(elsewhere).not.toHaveBeenCalled()

    asked.mockClear()
    desktopGit.mockReturnValueOnce({ worktreeAdd: asked } as never)
    const moved = startWorkInRepo('/srv/plain', { branch: 'x' })
    await waitFor(() => expect($confirmRequest.get()?.title).toBe('sidebar.projects.gitInitTitle'))
    setApiRequestConnection('another-gateway')
    settleConfirm(true)
    await expect(moved).resolves.toBeNull()
    expect(asked).toHaveBeenCalledTimes(1)
    expect(elsewhere).not.toHaveBeenCalled()
  })
})

describe('startWorkInRepo on a nearly full disk', () => {
  it('asks the same question for the Electron and REST refusals and "Create anyway" retries with ignoreDiskSpace', async () => {
    const detail = { code: 'worktree_low_disk', path: '/srv/repo', free_bytes: 1024 ** 3, need_bytes: 3 * 1024 ** 3 }

    const refusals = [
      `Error invoking remote method 'hermes:git:worktreeAdd': Error: worktree_low_disk: ${JSON.stringify(detail)}`,
      `Error invoking remote method 'hermes:api': Error: 507: ${JSON.stringify({ detail: { ...detail, message: 'low' } })}`
    ]

    for (const refusal of refusals) {
      const worktreeAdd = vi.fn(async (_repo: string, options?: { ignoreDiskSpace?: boolean }) => {
        if (!options?.ignoreDiskSpace) {
          throw new Error(refusal)
        }

        return { branch: 'x', path: '/srv/repo/.worktrees/x', repoRoot: '/srv/repo' }
      })

      desktopGit.mockReturnValue({ worktreeAdd } as never)
      const pending = startWorkInRepo('/srv/repo', { branch: 'x', name: 'x' })
      await waitFor(() => expect($confirmRequest.get()?.title).toBe('sidebar.projects.lowDiskTitle'))
      const request = $confirmRequest.get()!
      expect(request.details?.map(row => row.value)).toEqual(['1.0 GB', '3.0 GB', '/srv/repo'])
      await runConfirm(request)
      settleConfirm(true, request)

      await expect(pending).resolves.toEqual({ branch: 'x', path: '/srv/repo/.worktrees/x' })
      expect(worktreeAdd).toHaveBeenLastCalledWith('/srv/repo', { branch: 'x', ignoreDiskSpace: true, name: 'x' })
    }
  })
})

describe('pickProjectFolder', () => {
  beforeEach(() => {
    vi.clearAllMocks()
  })

  it('seeds the picker with the backend cwd on a remote gateway', async () => {
    isDesktopFsRemoteMode.mockReturnValue(true)
    desktopDefaultCwd.mockResolvedValue({ branch: 'main', cwd: '/backend/work' })
    selectDesktopPaths.mockResolvedValue(['/backend/work/repo'])

    await expect(pickProjectFolder()).resolves.toBe('/backend/work/repo')
    expect(selectDesktopPaths).toHaveBeenCalledWith({
      defaultPath: '/backend/work',
      directories: true,
      multiple: false
    })
  })

  it('returns null when the picker is cancelled (empty selection)', async () => {
    isDesktopFsRemoteMode.mockReturnValue(false)
    selectDesktopPaths.mockResolvedValue([])

    await expect(pickProjectFolder()).resolves.toBeNull()
  })

  it("a superseded pick's late starting folder settles it empty instead of opening over the newer pick", async () => {
    const slow = deferred<{ branch: string; cwd: string }>()
    const b = { connectionId: 'box-b', profile: 'default' }
    const c = { connectionId: 'box-c', profile: 'default' }
    desktopDefaultCwd.mockImplementation(async scope =>
      scope?.owner?.connectionId === 'box-b' ? slow.promise : { branch: 'main', cwd: '/c/home' }
    )
    const pickC = deferred<string[]>()
    selectDesktopPaths.mockImplementation(() => pickC.promise)

    const first = pickProjectFolder(b)
    const second = pickProjectFolder(c)
    await waitFor(() => expect(selectDesktopPaths).toHaveBeenCalledTimes(1))

    slow.resolve({ branch: 'main', cwd: '/b/home' })
    await expect(first).resolves.toBeNull()
    expect(selectDesktopPaths).toHaveBeenCalledTimes(1)
    expect(selectDesktopPaths).toHaveBeenCalledWith(
      { defaultPath: '/c/home', directories: true, multiple: false },
      { owner: { connectionId: 'box-c', profile: 'default' } }
    )

    pickC.resolve(['/c/home/repo'])
    await expect(second).resolves.toBe('/c/home/repo')
  })
})

describe('pickProjectFolders / addProjectFolders (#68741)', () => {
  const project: ProjectInfo = {
    archived: false,
    board_slug: null,
    color: null,
    created_at: 0,
    description: null,
    folders: [{ added_at: 0, is_primary: true, label: null, path: '/srv/ws' }],
    icon: null,
    id: 'p_1',
    name: 'Warsongs',
    primary_path: '/srv/ws',
    slug: 'warsongs'
  }

  beforeEach(() => {
    vi.clearAllMocks()
    $activeGatewayProfile.set('default')
    setShowAllProfiles(false)
    $projects.set([project])
    $activeProjectId.set(null)
  })

  it('enables multi-select in the picker so one pick can carry several folders', async () => {
    desktopDefaultCwd.mockResolvedValue(null)
    selectDesktopPaths.mockResolvedValue(['/work/alpha', '/work/beta'])

    await expect(pickProjectFolders()).resolves.toEqual(['/work/alpha', '/work/beta'])
    expect(selectDesktopPaths).toHaveBeenCalledWith({
      defaultPath: undefined,
      directories: true,
      multiple: true
    })
  })

  it('adds every picked folder, skipping ones the project already has and repeats in the pick', async () => {
    const request = vi.fn().mockResolvedValue({})
    activeGateway.mockReturnValue({ connectionState: 'open', request } as never)

    await expect(
      addProjectFolders('p_1', ['/work/alpha', '/work/beta', '/work/alpha', '/srv/ws', '  '])
    ).resolves.toBeUndefined()

    const addFolderCalls = request.mock.calls.filter(([method]) => method === 'projects.add_folder')
    expect(addFolderCalls).toEqual([
      ['projects.add_folder', expect.objectContaining({ id: 'p_1', path: '/work/alpha' })],
      ['projects.add_folder', expect.objectContaining({ id: 'p_1', path: '/work/beta' })]
    ])
  })
})

describe('createProject', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    setSidebarAgentsGrouped(false)
    $activeProjectId.set(null)
    $projectsRpcAvailable.set(null)
    $projects.set([])
    $projectTree.set([])
    $activeGatewayProfile.set('default')
    $profiles.set([{ is_default: true, name: 'default' } as never, { is_default: false, name: 'work' } as never])
    setShowAllProfiles(false)
  })

  afterEach(() => {
    setShowAllProfiles(false)
    $activeGatewayProfile.set('default')
  })

  it.each(['coder'])('creates in the active %s profile without leaving All profiles', async profile => {
    const created = { folders: [], id: 'p_new', name: 'Hermes Agent', primary_path: '/srv/hermes' }
    const tree = { id: created.id, label: created.name, path: created.primary_path, repos: [], sessionCount: 0 }
    const request = vi.fn().mockResolvedValue({ project: created })
    activeGateway.mockReturnValue({ connectionState: 'open', request } as never)
    vi.mocked(hermes.hermesApi).mockResolvedValue({ projects: [tree], active_id: created.id })
    $activeGatewayProfile.set(profile)
    setShowAllProfiles(true)

    await expect(createProject({ folders: ['/srv/hermes'], name: created.name, use: true })).resolves.toEqual(created)

    expect(request).toHaveBeenCalledWith('projects.create', expect.objectContaining({ profile, name: created.name }))
    expect($profileScope.get()).toBe(ALL_PROFILES)
    expect($projects.get()).toContainEqual(created)
    expect($projectTree.get()).toEqual(expect.arrayContaining([expect.objectContaining({ id: created.id })]))
    expect($activeProjectId.get()).toBe(created.id)
    expect(hermes.hermesApi).toHaveBeenCalledWith(
      expect.objectContaining({ path: '/api/profiles/projects/tree?preview_limit=3' })
    )
  })

  it('does not retarget a project create when the profile changes during reconnect', async () => {
    const reconnect = deferred<never>()
    const request = vi.fn()
    activeGateway.mockReturnValue({ connectionState: 'closed', request } as never)
    vi.mocked(gw.ensureActiveGatewayOpen).mockReturnValue(reconnect.promise)
    $activeGatewayProfile.set('coder')
    setShowAllProfiles(true)

    const pending = createProject({ folders: ['/srv/hermes'], name: 'Hermes Agent' })
    const rejection = expect(pending).rejects.toThrow('Active Hermes profile changed while connecting')
    const otherGateway = { connectionState: 'open', request }
    $activeGatewayProfile.set('other')
    activeGateway.mockReturnValue(otherGateway as never)
    reconnect.resolve(otherGateway as never)

    await rejection
    expect(request).not.toHaveBeenCalled()
  })

  it.each(['connection', 'profile'] as const)(
    'does not write a project idea or publish its row on a new %s after creation on the old owner',
    async changed => {
      const created = { folders: [], id: 'p_created_on_a', name: 'Original project', primary_path: '/shared/project' }
      const pendingCreate = deferred<{ project: typeof created }>()

      const request = vi.fn((method: string) =>
        method === 'projects.create' ? pendingCreate.promise : Promise.resolve({ active_id: null, projects: [] })
      )

      const ownerGateway = { connectionState: 'open', request }
      const otherGateway = { connectionState: 'open', request: vi.fn() }
      let currentGateway = ownerGateway

      activeGateway.mockImplementation(() => currentGateway as never)

      const result = createProject({
        folders: ['/shared/project'],
        idea: 'idea from A',
        name: created.name,
        use: true
      })

      await waitFor(() =>
        expect(request).toHaveBeenCalledWith('projects.create', expect.objectContaining({ profile: 'default' }))
      )

      if (changed === 'connection') {
        currentGateway = otherGateway
      } else {
        $activeGatewayProfile.set('other')
      }

      pendingCreate.resolve({ project: created })
      await expect(result).resolves.toBeNull()

      expect(vi.mocked(fs.writeDesktopFileText)).not.toHaveBeenCalled()
      expect($projects.get()).not.toContainEqual(created)
      expect($activeProjectId.get()).toBeNull()
      expect(notify).toHaveBeenCalledWith({
        kind: 'info',
        message: 'sidebar.projects.createdInPreviousContext'
      })
    }
  )

  it('creates the project and flips into the grouped view so a blank slate shows it', async () => {
    const created = { folders: [], id: 'p_new', name: 'Demo', primary_path: '/srv/demo' }

    const request = vi.fn(async (method: string) => {
      if (method === 'projects.create') {
        return { project: created }
      }

      // Reconcile (fire-and-forget) re-reads list + tree; echo the project back
      // so the optimistic state survives instead of being wiped to empty.
      return { active_id: 'p_new', projects: [created], scoped_session_ids: [] }
    })

    activeGateway.mockReturnValue({ connectionState: 'open', request } as never)

    const result = await createProject({ folders: ['/srv/demo'], name: 'Demo', use: true })

    expect(result).toEqual(created)
    expect(request).toHaveBeenCalledWith('projects.create', expect.objectContaining({ name: 'Demo' }))
    expect($sidebarAgentsGrouped.get()).toBe(true)
    expect($activeProjectId.get()).toBe('p_new')
  })

  it('marks the backend stale and surfaces a friendly error when projects.create is missing', async () => {
    activeGateway.mockReturnValue({
      connectionState: 'open',
      request: vi.fn().mockRejectedValue(new Error('unknown method: projects.create'))
    } as never)

    await expect(createProject({ folders: ['/srv/demo'], name: 'Demo' })).rejects.toThrow(
      'sidebar.projects.staleBackend'
    )
    expect($projectsRpcAvailable.get()).toBe(false)

    // A missing-method rejection that lands after the owner changed says
    // nothing about the new owner's backend, so it must not mark it stale.
    const pendingCreate = deferred<never>()
    const request = vi.fn(() => pendingCreate.promise)

    activeGateway.mockReturnValue({ connectionState: 'open', request } as never)
    $projectsRpcAvailable.set(true)

    const result = createProject({ folders: ['/srv/demo'], name: 'Demo' })
    await waitFor(() => expect(request).toHaveBeenCalled())
    $activeGatewayProfile.set('other')
    pendingCreate.reject(new Error('unknown method: projects.create'))

    await expect(result).rejects.toThrow('sidebar.projects.staleBackend')
    expect($projectsRpcAvailable.get()).toBe(true)
  })
})

describe('project writes while viewing all profiles', () => {
  const project: ProjectInfo = {
    archived: false,
    board_slug: null,
    color: null,
    created_at: 0,
    description: null,
    folders: [],
    icon: null,
    id: 'p_1',
    name: 'Warsongs',
    primary_path: '/srv/ws',
    slug: 'warsongs'
  }

  beforeEach(() => {
    vi.clearAllMocks()
    $activeProjectId.set(null)
    $projectsRpcAvailable.set(null)
    $projects.set([project])
    $projectTree.set([
      {
        id: project.id,
        label: project.name,
        path: project.primary_path,
        color: null,
        icon: null,
        repos: [],
        sessionCount: 0
      }
    ])
    $activeGatewayProfile.set('default')
    setShowAllProfiles(false)
  })

  afterEach(() => {
    setShowAllProfiles(false)
    $activeGatewayProfile.set('default')
  })

  it.each(['coder'])(
    'updates appearance in the active %s profile without leaving All profiles',
    async profile => {
      const request = vi.fn().mockResolvedValue({})
      activeGateway.mockReturnValue({ connectionState: 'open', request } as never)
      $activeGatewayProfile.set(profile)
      setShowAllProfiles(true)

      await expect(updateProject(project.id, { color: '#ff0000' })).resolves.toBeUndefined()

      expect(request).toHaveBeenCalledWith(
        'projects.update',
        expect.objectContaining({ profile, id: project.id, color: '#ff0000' })
      )
      expect($profileScope.get()).toBe(ALL_PROFILES)
      expect($projects.get()).toEqual([expect.objectContaining({ id: project.id, color: '#ff0000' })])
    }
  )

  it.each(['coder'])(
    'adds a folder in the active %s profile without leaving All profiles',
    async profile => {
      const request = vi.fn().mockResolvedValue({})
      activeGateway.mockReturnValue({ connectionState: 'open', request } as never)
      $activeGatewayProfile.set(profile)
      setShowAllProfiles(true)

      await expect(addProjectFolder(project.id, '/srv/ws/extra')).resolves.toBeUndefined()

      expect(request).toHaveBeenCalledWith(
        'projects.add_folder',
        expect.objectContaining({ profile, id: project.id, path: '/srv/ws/extra' })
      )
      expect($profileScope.get()).toBe(ALL_PROFILES)
    }
  )

  it.each(['coder'])(
    'deletes a project in the active %s profile without leaving All profiles',
    async profile => {
      const request = vi.fn().mockResolvedValue({ active_id: null, projects: [], scoped_session_ids: [] })
      activeGateway.mockReturnValue({ connectionState: 'open', request } as never)
      $activeGatewayProfile.set(profile)
      setShowAllProfiles(true)

      await expect(deleteProject(project.id)).resolves.toBeUndefined()

      expect(request).toHaveBeenCalledWith('projects.delete', expect.objectContaining({ profile, id: project.id }))
      expect($profileScope.get()).toBe(ALL_PROFILES)
      expect($projects.get()).toEqual([])
    }
  )
})

describe('projects RPC capability', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    $projectsRpcAvailable.set(null)
  })

  it('marks the backend stale when projects.list is missing', async () => {
    activeGateway.mockReturnValue({
      connectionState: 'open',
      request: vi.fn().mockRejectedValue(new Error('unknown method: projects.list'))
    } as never)

    await refreshProjects()

    expect($projectsRpcAvailable.get()).toBe(false)
  })

  it('does not publish a late project list from the previous source', async () => {
    let resolveA: ((value: unknown) => void) | undefined

    const responseA = new Promise(resolve => {
      resolveA = resolve
    })

    const gatewayA = { connectionState: 'open', request: vi.fn(() => responseA) }

    const gatewayB = {
      connectionState: 'open',
      request: vi.fn().mockResolvedValue({ active_id: null, projects: [{ id: 'source-b', name: 'Source B' }] })
    }

    let current = gatewayA

    activeGateway.mockImplementation(() => current as never)
    const pendingA = refreshProjects()

    current = gatewayB
    await refreshProjects()

    resolveA?.({ active_id: null, projects: [{ id: 'source-a', name: 'Source A' }] })
    await pendingA

    expect($projects.get().map(project => project.id)).toEqual(['source-b'])
  })

  it('blocks opening the create dialog once the backend is known stale', () => {
    $projectsRpcAvailable.set(false)

    openProjectCreate()

    expect(notify).toHaveBeenCalledWith(
      expect.objectContaining({ kind: 'warning', message: 'sidebar.projects.staleBackend' })
    )
  })
})

describe('repository discovery policy', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    $activeGatewayProfile.set('default')
    activeGatewayConnectionId.mockReturnValue(null)
    isDesktopFsRemoteMode.mockReturnValue(false)
  })

  function gatewayWith(request: ReturnType<typeof vi.fn>) {
    const gateway = { connectionState: 'open', request }
    activeGateway.mockReturnValue(gateway as never)
    gatewayAtom.set(gateway as never)

    return gateway
  }

  it('records disabled policy without invoking the filesystem scanner', async () => {
    const request = vi.fn(async (method: string) =>
      method === 'projects.tree'
        ? { active_id: null, projects: [], scoped_session_ids: [] }
        : { accepted: false, repos: [] }
    )

    gatewayWith(request)
    const scanRepos = vi.fn()
    desktopGit.mockReturnValue({ scanRepos } as never)
    getHermesConfig.mockResolvedValue({
      desktop: {
        repo_scan_enabled: false,
        repo_scan_exclude_paths: [],
        repo_scan_roots: []
      }
    })

    await scanAndRecordRepos()

    expect(scanRepos).not.toHaveBeenCalled()
    expect(request).toHaveBeenCalledWith('projects.record_repos', {
      discovery_policy: { enabled: false, exclude_paths: [], roots: [] },
      profile: 'default',
      repos: []
    })
  })

  it('passes custom roots and exclusions to Electron and records on the origin gateway', async () => {
    const request = vi.fn(async (method: string) =>
      method === 'projects.tree'
        ? { active_id: null, projects: [], scoped_session_ids: [] }
        : { accepted: true, repos: [] }
    )

    gatewayWith(request)
    const scanRepos = vi.fn().mockResolvedValue([{ label: 'repo', root: '/work/repo' }])
    desktopGit.mockReturnValue({ scanRepos } as never)
    getHermesConfig.mockResolvedValue({
      desktop: {
        repo_scan_enabled: true,
        repo_scan_exclude_paths: ['/work/vendor'],
        repo_scan_roots: ['/work']
      }
    })

    await scanAndRecordRepos()

    expect(getHermesConfig).toHaveBeenCalledWith('default')
    expect(scanRepos).toHaveBeenCalledWith(['/work'], {
      enabled: true,
      excludePaths: ['/work/vendor']
    })
    expect(request).toHaveBeenCalledWith('projects.record_repos', {
      discovery_policy: {
        enabled: true,
        exclude_paths: ['/work/vendor'],
        roots: ['/work']
      },
      profile: 'default',
      repos: [{ label: 'repo', root: '/work/repo' }]
    })
  })

  it('scans server repositories via /api/chat/workspaces?scan=1 in remote/browser mode and refreshes the project tree', async () => {
    isDesktopFsRemoteMode.mockReturnValue(true)
    const scanRepos = vi.fn()
    desktopGit.mockReturnValue({ scanRepos } as never)
    hermesApi.mockResolvedValueOnce({
      home: '/srv',
      repos: [{ label: 'scanned-app', last_active: 0, root: '/srv/scanned-app', sessions: 0 }],
      scan_enabled: true
    })

    const request = vi.fn(async (method: string) =>
      method === 'projects.tree'
        ? {
            active_id: null,
            projects: [
              {
                id: '/srv/scanned-app',
                isAuto: true,
                label: 'scanned-app',
                path: '/srv/scanned-app',
                repos: [],
                sessionCount: 0
              }
            ],
            scoped_session_ids: []
          }
        : { accepted: false, repos: [] }
    )

    gatewayWith(request)
    $projectTree.set([
      { id: 'seed', label: 'seed', path: null, repos: [], sessionCount: 0 } satisfies SidebarProjectTree
    ])

    await scanAndRecordRepos(true)

    expect(scanRepos).not.toHaveBeenCalled()
    expect(getHermesConfig).not.toHaveBeenCalled()
    expect(hermesApi).toHaveBeenCalledWith({
      path: '/api/chat/workspaces?scan=1',
      profile: 'default'
    })
    expect(request).not.toHaveBeenCalledWith('projects.discover_repos', expect.anything())
    expect(request).toHaveBeenCalledWith(
      'projects.tree',
      expect.objectContaining({ preview_limit: expect.any(Number), profile: 'default' })
    )
    expect($projectTree.get().map(project => project.id)).toEqual(['/srv/scanned-app'])
  })

  it('deduplicates non-forced remote scans per profile and rescans on force or profile switch', async () => {
    isDesktopFsRemoteMode.mockReturnValue(true)
    hermesApi.mockResolvedValue({ home: '/srv', repos: [], scan_enabled: true })
    const request = vi.fn(async () => ({ active_id: null, projects: [], scoped_session_ids: [] }))
    gatewayWith(request)

    await scanAndRecordRepos()
    await scanAndRecordRepos()
    expect(hermesApi).toHaveBeenCalledTimes(1)

    await scanAndRecordRepos(true)
    expect(hermesApi).toHaveBeenCalledTimes(2)

    $activeGatewayProfile.set('coder')
    await scanAndRecordRepos()
    expect(hermesApi).toHaveBeenCalledTimes(3)
    expect(hermesApi).toHaveBeenLastCalledWith({
      path: '/api/chat/workspaces?scan=1',
      profile: 'coder'
    })
  })

  it('keeps scan progress visible while another profile on the same gateway is still scanning', async () => {
    isDesktopFsRemoteMode.mockReturnValue(true)
    type Scan = { home: string; repos: never[]; scan_enabled: boolean }
    const launchScan = deferred<Scan>()
    const coderScan = deferred<Scan>()
    hermesApi.mockReturnValueOnce(launchScan.promise).mockReturnValueOnce(coderScan.promise)
    gatewayWith(vi.fn(async () => ({ active_id: null, projects: [], scoped_session_ids: [] })))

    $activeGatewayProfile.set('launch')
    const launch = scanAndRecordRepos()
    await waitFor(() => expect(hermesApi).toHaveBeenCalledTimes(1))
    $activeGatewayProfile.set('coder')
    const coder = scanAndRecordRepos()
    await waitFor(() => expect(hermesApi).toHaveBeenCalledTimes(2))

    launchScan.resolve({ home: '/srv', repos: [], scan_enabled: true })
    await launch
    expect($reposScanning.get()).toBe(true)

    coderScan.resolve({ home: '/srv', repos: [], scan_enabled: true })
    await coder
    expect($reposScanning.get()).toBe(false)
  })

  it('falls back to projects.discover_repos on older gateways lacking /api/chat/workspaces (404)', async () => {
    isDesktopFsRemoteMode.mockReturnValue(true)
    const scanRepos = vi.fn()
    desktopGit.mockReturnValue({ scanRepos } as never)
    hermesApi.mockRejectedValueOnce(new Error('404: {"detail":"No such API endpoint: /api/chat/workspaces"}'))

    const request = vi.fn(async (method: string) =>
      method === 'projects.tree'
        ? { active_id: null, projects: [], scoped_session_ids: [] }
        : { accepted: false, repos: [] }
    )

    gatewayWith(request)
    $projectTree.set([
      { id: 'seed', label: 'seed', path: null, repos: [], sessionCount: 0 } satisfies SidebarProjectTree
    ])

    await scanAndRecordRepos(true)

    expect(scanRepos).not.toHaveBeenCalled()
    expect(getHermesConfig).not.toHaveBeenCalled()
    expect(request).toHaveBeenCalledWith('projects.discover_repos', { profile: 'default', scan: true })
    expect(request).toHaveBeenCalledWith(
      'projects.tree',
      expect.objectContaining({ preview_limit: expect.any(Number), profile: 'default' })
    )
    expect($projectTree.get()).toEqual([])
  })

  it('preserves the cached project tree when /api/chat/workspaces fails with a non-404 error', async () => {
    isDesktopFsRemoteMode.mockReturnValue(true)
    hermesApi.mockRejectedValueOnce(new Error('500: Internal Server Error'))
    const request = vi.fn(async () => ({ active_id: null, projects: [], scoped_session_ids: [] }))
    gatewayWith(request)
    $projectTree.set([
      { id: 'seed', label: 'seed', path: null, repos: [], sessionCount: 0 } satisfies SidebarProjectTree
    ])

    await scanAndRecordRepos(true)

    expect(request).not.toHaveBeenCalledWith('projects.discover_repos', expect.anything())
    expect(request).not.toHaveBeenCalledWith('projects.tree', expect.anything())
    expect($projectTree.get()).toEqual([{ id: 'seed', label: 'seed', path: null, repos: [], sessionCount: 0 }])
  })

  it('surfaces a reject from remote discover_repos without clearing the sidebar', async () => {
    // Backend error (RPC `error` frame) rejects the request — the sidebar must
    // keep its last known list and flag the failure, not go silently blank.
    isDesktopFsRemoteMode.mockReturnValue(true)
    desktopGit.mockReturnValue({ scanRepos: vi.fn() } as never)
    hermesApi.mockRejectedValueOnce(new Error('404: {"detail":"No such API endpoint: /api/chat/workspaces"}'))

    const request = vi.fn(async (method: string) => {
      if (method === 'projects.discover_repos') {
        throw new Error('discover_repos failed')
      }

      if (method === 'projects.tree') {
        return { active_id: null, projects: [], scoped_session_ids: [] }
      }

      return { accepted: false, repos: [] }
    })

    gatewayWith(request)
    $projectTree.set([
      { id: 'seed', label: 'seed', path: null, repos: [], sessionCount: 0 } satisfies SidebarProjectTree
    ])

    await scanAndRecordRepos(true)

    // The tree refresh must NOT run against a failed remote scan ...
    expect(request).not.toHaveBeenCalledWith(
      'projects.tree',
      expect.objectContaining({ preview_limit: expect.any(Number) })
    )
    // ... the cached tree is preserved ...
    expect($projectTree.get()).toEqual([{ id: 'seed', label: 'seed', path: null, repos: [], sessionCount: 0 }])
  })

  it('does not treat an error-shaped discover_repos response as a successful refresh', async () => {
    // A resolved-but-error-shaped body (`{accepted:false}` / no `repos`) must
    // be treated as a failure: keep the old list rather than refreshing into
    // the silent, empty sidebar of #81723.
    isDesktopFsRemoteMode.mockReturnValue(true)
    desktopGit.mockReturnValue({ scanRepos: vi.fn() } as never)
    hermesApi.mockRejectedValueOnce(new Error('404: {"detail":"No such API endpoint: /api/chat/workspaces"}'))

    const request = vi.fn(async (method: string) =>
      method === 'projects.tree' ? { active_id: null, projects: [], scoped_session_ids: [] } : { accepted: false }
    )

    gatewayWith(request)
    $projectTree.set([
      { id: 'seed', label: 'seed', path: null, repos: [], sessionCount: 0 } satisfies SidebarProjectTree
    ])

    await scanAndRecordRepos(true)

    expect(request).not.toHaveBeenCalledWith(
      'projects.tree',
      expect.objectContaining({ preview_limit: expect.any(Number) })
    )
    expect($projectTree.get()).toEqual([{ id: 'seed', label: 'seed', path: null, repos: [], sessionCount: 0 }])
  })

  it('routes remote workspace scan through the active relayed connection and drops late replies after a profile switch', async () => {
    isDesktopFsRemoteMode.mockReturnValue(true)
    activeGatewayConnectionId.mockReturnValue('gw-east')
    $activeGatewayProfile.set('launch')
    $projectTree.set([])

    const apiSpy = vi.fn()
    const { promise: pendingScan, resolve: resolveScan } = deferred<{
      home: string
      repos: { label: string; root: string }[]
      scan_enabled: boolean
    }>()
    apiSpy.mockReturnValueOnce(pendingScan)
    const originalDesktop = (window as { hermesDesktop?: unknown }).hermesDesktop
    ;(window as { hermesDesktop?: unknown }).hermesDesktop = { api: apiSpy }

    const request = vi.fn(async () => ({
      active_id: null,
      projects: [{ id: '/srv/late', isAuto: true, label: 'late', path: '/srv/late', repos: [], sessionCount: 0 }],
      scoped_session_ids: []
    }))
    gatewayWith(request)

    try {
      const running = scanAndRecordRepos(true)
      await waitFor(() => expect(apiSpy).toHaveBeenCalledTimes(1))
      expect(apiSpy).toHaveBeenCalledWith({
        connectionId: 'gw-east',
        path: '/api/chat/workspaces?scan=1',
        priority: 'foreground',
        profile: 'launch'
      })

      $activeGatewayProfile.set('coder')
      resolveScan({ home: '/srv', repos: [{ label: 'late', root: '/srv/late' }], scan_enabled: true })
      await running

      expect(request).not.toHaveBeenCalledWith('projects.tree', expect.anything())
      expect($projectTree.get()).toEqual([])
    } finally {
      ;(window as { hermesDesktop?: unknown }).hermesDesktop = originalDesktop
    }
  })

  it('refreshes the project tree when host discovery reports scan_enabled=false', async () => {
    isDesktopFsRemoteMode.mockReturnValue(true)
    hermesApi.mockResolvedValueOnce({
      home: '/srv',
      repos: [{ label: 'session-repo', last_active: 10, root: '/srv/session-repo', sessions: 1 }],
      scan_enabled: false
    })
    const request = vi.fn(async () => ({
      active_id: null,
      projects: [
        {
          id: '/srv/session-repo',
          isAuto: true,
          label: 'session-repo',
          path: '/srv/session-repo',
          repos: [],
          sessionCount: 1
        }
      ],
      scoped_session_ids: []
    }))
    gatewayWith(request)

    await scanAndRecordRepos(true)

    expect(request).toHaveBeenCalledWith(
      'projects.tree',
      expect.objectContaining({ preview_limit: expect.any(Number), profile: 'default' })
    )
    expect($projectTree.get().map(project => project.id)).toEqual(['/srv/session-repo'])
  })

  it('keeps a newer local scan deduplicated when an older superseded scan finishes', async () => {
    gatewayWith(
      vi.fn(async (method: string) =>
        method === 'projects.tree'
          ? { active_id: null, projects: [], scoped_session_ids: [] }
          : { accepted: true, repos: [] }
      )
    )
    getHermesConfig.mockResolvedValue({
      desktop: { repo_scan_enabled: true, repo_scan_exclude_paths: [], repo_scan_roots: ['/work'] }
    })
    type Repos = Array<{ label: string; root: string }>
    const older = deferred<Repos>()
    const newer = deferred<Repos>()
    const scanRepos = vi
      .fn()
      .mockReturnValueOnce(older.promise)
      .mockReturnValueOnce(newer.promise)
      .mockResolvedValue([])
    desktopGit.mockReturnValue({ scanRepos } as never)

    const olderRun = scanAndRecordRepos()
    await waitFor(() => expect(scanRepos).toHaveBeenCalledTimes(1))
    const newerRun = scanAndRecordRepos(true)
    await waitFor(() => expect(scanRepos).toHaveBeenCalledTimes(2))

    older.resolve([])
    await olderRun
    await scanAndRecordRepos()
    expect(scanRepos).toHaveBeenCalledTimes(2)
    expect($reposScanning.get()).toBe(true)

    newer.resolve([])
    await newerRun
    expect($reposScanning.get()).toBe(false)
  })

  it('records repos under the profile the scan started with, not one focused mid-scan', async () => {
    const { promise: scanResult, resolve: resolveScan } = deferred<Array<{ label: string; root: string }>>()
    const { promise: scanStarted, resolve: markScanStarted } = deferred<void>()

    const request = vi.fn(async (method: string) =>
      method === 'projects.tree'
        ? {
            active_id: null,
            projects: [{ id: 'p_lured', label: 'Lured', path: null, repos: [], sessionCount: 0 }],
            scoped_session_ids: []
          }
        : { accepted: true, repos: [] }
    )

    gatewayWith(request)

    const scanRepos = vi.fn(() => {
      markScanStarted()

      return scanResult
    })

    desktopGit.mockReturnValue({ scanRepos } as never)
    getHermesConfig.mockResolvedValue({
      desktop: {
        repo_scan_enabled: true,
        repo_scan_exclude_paths: [],
        repo_scan_roots: ['/work']
      }
    })
    $activeGatewayProfile.set('launch')
    $projectTree.set([])

    const pending = scanAndRecordRepos()
    await scanStarted
    $activeGatewayProfile.set('coder')
    resolveScan([{ label: 'repo', root: '/work/repo' }])
    await pending

    expect(request).toHaveBeenCalledWith('projects.record_repos', {
      discovery_policy: { enabled: true, exclude_paths: [], roots: ['/work'] },
      profile: 'launch',
      repos: [{ label: 'repo', root: '/work/repo' }]
    })
    expect(request).not.toHaveBeenCalledWith('projects.record_repos', expect.objectContaining({ profile: 'coder' }))
    expect($projectTree.get()).toEqual([])
  })
})

describe('switching agents while the gateway is not answering (#178977)', () => {
  it('drops the previous agent’s projects, and keeps this agent’s own on a failed refresh', async () => {
    const project = { id: 'p_default', name: 'Default project' } as unknown as ProjectInfo

    const request = vi.fn(async (method: string) =>
      method === 'projects.tree' ? { projects: [{ id: 'p_default', repos: [] }] } : { projects: [project] }
    )

    activeGateway.mockReturnValue({ connectionState: 'open', request } as unknown as ReturnType<typeof activeGateway>)
    setShowAllProfiles(false)
    $activeGatewayProfile.set('default')
    await Promise.all([refreshProjects(), refreshProjectTree()])

    request.mockRejectedValue(new Error('gateway restarting'))
    await Promise.all([refreshProjects(), refreshProjectTree()])
    expect([$projects.get().length, $projectTree.get().length]).toEqual([1, 1])

    $activeGatewayProfile.set('plato')
    await Promise.all([refreshProjects(), refreshProjectTree()])
    expect([$projects.get(), $projectTree.get()]).toEqual([[], []])
    $activeGatewayProfile.set('default')
  })
})

describe('project tree profile isolation', () => {
  beforeEach(() => {
    setShowAllProfiles(false)
    $activeGatewayProfile.set('default')
    $projects.set([])
    $projectTree.set([])
  })

  it('mirrors a renamed title into cached tree rows and refreshes the tree (#123337)', async () => {
    // The rename wrote the backend row; the cached snapshot (overview
    // previews + hydrated lanes) kept the old title until an unrelated
    // refetch. applyRenamedSessionTitle patches every cached copy by lineage
    // id and re-pulls the authoritative tree.
    const sess = (id: string, title: string) => ({ id, title })

    const treeProject = {
      id: 'p_1',
      label: 'One',
      path: '/one',
      repos: [
        {
          id: '/one',
          label: 'one',
          path: '/one',
          sessionCount: 2,
          groups: [
            {
              id: '/one::branch::main',
              label: 'main',
              path: '/one',
              sessions: [
                sess('tip-row', 'Old title'),
                sess('other-row', 'Untouched'),
                { ...sess('preview-only', 'Old title'), _lineage_root_id: 'root-x' }
              ]
            }
          ]
        }
      ],
      sessionCount: 2,
      previewSessions: [sess('tip-row', 'Old title')]
    }

    $projectTree.set([treeProject as never])

    const request = vi.fn().mockResolvedValue({ active_id: null, projects: [], scoped_session_ids: [] })
    activeGateway.mockReturnValue({ connectionState: 'open', request } as never)
    gatewayAtom.set({ connectionState: 'open', request } as never)

    applyRenamedSessionTitle('tip-row', 'New title')

    // Synchronous patch: every cached copy carries the new title.
    const project = $projectTree.get()[0]
    const lane = project.repos[0].groups[0]
    expect(lane.sessions.find(s => s.id === 'tip-row')?.title).toBe('New title')
    expect(lane.sessions.find(s => s.id === 'other-row')?.title).toBe('Untouched')
    expect(lane.sessions.find(s => s.id === 'preview-only')?.title).toBe('Old title')
    expect(project.previewSessions?.[0].title).toBe('New title')

    // A lineage-root rename reaches a row the snapshot holds under its tip.
    applyRenamedSessionTitle('root-x', 'Root renamed')
    expect($projectTree.get()[0].repos[0].groups[0].sessions.find(s => s.id === 'preview-only')?.title).toBe(
      'Root renamed'
    )

    // And the authoritative tree is re-pulled.
    await waitFor(() => expect(request).toHaveBeenCalledWith('projects.tree', expect.anything()))
  })

  it('keeps the tree reference when no cached row matches the rename', () => {
    const before = [{ id: 'p_2', label: 'Two', path: '/two', repos: [], sessionCount: 0 }]
    $projectTree.set(before as never)

    const request = vi.fn()
    activeGateway.mockReturnValue({ connectionState: 'open', request } as never)

    applyRenamedSessionTitle('absent-row', 'Whatever')

    expect($projectTree.get()).toBe(before)
  })

  it('retries a dropped projects.tree request once on the active gateway', async () => {
    const request = vi
      .fn()
      .mockRejectedValueOnce(new Error('request timed out after 30s: projects.tree'))
      .mockResolvedValueOnce({
        active_id: null,
        projects: [{ id: 'remote-tree', label: 'Remote tree', path: null, repos: [], sessionCount: 0 }],
        scoped_session_ids: []
      })

    const gateway = { connectionState: 'open', request }
    activeGateway.mockReturnValue(gateway as never)
    gatewayAtom.set(gateway as never)

    await refreshProjectTree()

    expect(request).toHaveBeenCalledTimes(2)
    expect($projectTree.get().map(project => project.id)).toEqual(['remote-tree'])
  })

  it('does not publish a late response from the previous gateway', async () => {
    let resolveA: ((value: unknown) => void) | undefined

    const responseA = new Promise(resolve => {
      resolveA = resolve
    })

    const gatewayA = { connectionState: 'open', request: vi.fn(() => responseA) }

    const gatewayB = {
      connectionState: 'open',
      request: vi.fn().mockResolvedValue({
        active_id: null,
        projects: [{ id: 'profile-b', label: 'Profile B', path: null, repos: [], sessionCount: 0 }],
        scoped_session_ids: []
      })
    }

    let current = gatewayA
    activeGateway.mockImplementation(() => current as never)
    gatewayAtom.set(gatewayA as never)

    const pendingA = refreshProjectTree()
    current = gatewayB
    $activeGatewayProfile.set('profile-b')
    gatewayAtom.set(gatewayB as never)
    await refreshProjectTree()
    resolveA?.({
      active_id: null,
      projects: [{ id: 'profile-a', label: 'Profile A', path: null, repos: [], sessionCount: 0 }],
      scoped_session_ids: []
    })
    await pendingA

    expect($projectTree.get().map(project => project.id)).toEqual(['profile-b'])
  })

  it('does not publish a late projects.list response from the previous profile', async () => {
    const { promise: defaultResponse, resolve: resolveDefault } = deferred<unknown>()

    const request = vi.fn((_method: string, params: Record<string, unknown>) =>
      params.profile === 'default'
        ? defaultResponse
        : Promise.resolve({
            active_id: null,
            projects: [{ id: 'profile-b', label: 'Profile B' }]
          })
    )

    const gateway = { connectionState: 'open', request }
    activeGateway.mockReturnValue(gateway as never)
    gatewayAtom.set(gateway as never)

    const pendingDefault = refreshProjects()
    $activeGatewayProfile.set('profile-b')
    await refreshProjects()
    resolveDefault({
      active_id: null,
      projects: [{ id: 'profile-a', label: 'Profile A' }]
    })
    await pendingDefault

    expect($projects.get().map(project => project.id)).toEqual(['profile-b'])
  })

  it('does not publish a late projects.tree response from the previous profile', async () => {
    const { promise: defaultResponse, resolve: resolveDefault } = deferred<unknown>()

    const request = vi.fn((_method: string, params: Record<string, unknown>) =>
      params.profile === 'default'
        ? defaultResponse
        : Promise.resolve({
            active_id: null,
            projects: [{ id: 'profile-b', label: 'Profile B', path: null, repos: [], sessionCount: 0 }],
            scoped_session_ids: []
          })
    )

    const gateway = { connectionState: 'open', request }
    activeGateway.mockReturnValue(gateway as never)
    gatewayAtom.set(gateway as never)

    const pendingDefault = refreshProjectTree()
    $activeGatewayProfile.set('profile-b')
    await refreshProjectTree()
    resolveDefault({
      active_id: null,
      projects: [{ id: 'profile-a', label: 'Profile A', path: null, repos: [], sessionCount: 0 }],
      scoped_session_ids: []
    })
    await pendingDefault

    expect($projectTree.get().map(project => project.id)).toEqual(['profile-b'])
  })

  it('drops a late hydrated-project response from the previous profile', async () => {
    const { promise: defaultResponse, resolve: resolveDefault } = deferred<unknown>()

    const request = vi.fn((_method: string, params: Record<string, unknown>) =>
      params.profile === 'default'
        ? defaultResponse
        : Promise.resolve({
            project: { id: 'profile-b', label: 'Profile B', path: null, repos: [], sessionCount: 0 }
          })
    )

    const gateway = { connectionState: 'open', request }
    activeGateway.mockReturnValue(gateway as never)
    gatewayAtom.set(gateway as never)

    const pendingDefault = fetchProjectSessions('p_123')
    $activeGatewayProfile.set('profile-b')
    const profileB = await fetchProjectSessions('p_123')
    resolveDefault({
      project: { id: 'profile-a', label: 'Profile A', path: null, repos: [], sessionCount: 0 }
    })

    expect(profileB?.id).toBe('profile-b')
    await expect(pendingDefault).resolves.toBeNull()
  })
})

describe('tombstone pruning', () => {
  const openGatewayReturning = (scopedIds: string[]) => {
    const gateway = {
      connectionState: 'open',
      request: vi.fn().mockResolvedValue({ active_id: null, projects: [], scoped_session_ids: scopedIds })
    }

    activeGateway.mockImplementation(() => gateway as never)
    gatewayAtom.set(gateway as never)

    return gateway
  }

  beforeEach(() => {
    $removedSessionIds.set(new Set())
    $sessionMutationsInFlight.set(new Set())
  })

  it('keeps an in-flight delete tombstone even when the backend snapshot omits it', async () => {
    // Optimistic delete: hide the row, mark the RPC as in flight.
    tombstoneSessions(['sess-1'])
    beginSessionMutation(['sess-1'])

    // A projects.tree refresh races the pending delete: the id is already gone
    // from scope, but the RPC hasn't landed — the tombstone must survive so the
    // row doesn't flash back.
    openGatewayReturning([])
    await refreshProjectTree()

    expect($removedSessionIds.get().has('sess-1')).toBe(true)
  })

  it('prunes the tombstone once the mutation settles and scope no longer lists it', async () => {
    tombstoneSessions(['sess-1'])
    beginSessionMutation(['sess-1'])
    openGatewayReturning([])
    await refreshProjectTree()

    // Delete RPC settled; the next refresh with the id absent from scope drops it.
    endSessionMutation(['sess-1'])
    await refreshProjectTree()

    expect($removedSessionIds.get().has('sess-1')).toBe(false)
  })

  it('drops a removed chat from its own agent’s cached Portal pages when the tombstone is pruned, so it never flashes back (HADESK-744)', async () => {
    const { $portalProjectSessions, portalProjectCacheKey } = await import('./portal-projects')
    const key = portalProjectCacheKey({ connectionId: null, profile: 'default' }, 'p_atlas')
    const twinKey = portalProjectCacheKey({ connectionId: 'lab', profile: 'default' }, 'p_lab')
    const workKey = portalProjectCacheKey({ connectionId: null, profile: 'work' }, 'p_work')
    const row = (id: string, connection_id?: string) =>
      ({ connection_id, id, profile: 'default', started_at: 1, title: id }) as SessionInfo
    const page = (rows: SessionInfo[]) => ({
      failed: false,
      loading: false,
      sessionCount: rows.length,
      sessionIds: rows.map(item => item.id),
      sessions: rows
    })

    // An expanded project page cached the chat before the user archived it; another machine's agent
    // holds a different chat under the same id.
    $portalProjectSessions.set({
      [key]: page([row('sess-1'), row('sess-2')]),
      [workKey]: page([{ ...row('sess-3'), profile: 'work' }]),
      [twinKey]: page([row('sess-1', 'lab')])
    })
    tombstoneSessions(['sess-1'], row('sess-1'))
    // A tab archives a chat by bare id: the owner is the profile the archive was routed to.
    tombstoneSessions(['sess-3'], 'work')
    beginSessionMutation(['sess-1', 'sess-3'])
    endSessionMutation(['sess-1', 'sess-3'])

    // The backend already dropped it: this refresh prunes the tombstone that was hiding the cached copy.
    openGatewayReturning([])
    await refreshProjectTree()

    const cache = $portalProjectSessions.get()

    expect($removedSessionIds.get().has('sess-1')).toBe(false)
    expect($removedSessionIds.get().has('sess-3')).toBe(false)
    expect(cache[key]?.sessions?.map(session => session.id)).toEqual(['sess-2'])
    expect(cache[key]?.sessionIds).toEqual(['sess-2'])
    expect(cache[twinKey]?.sessions?.map(session => session.id)).toEqual(['sess-1'])
    expect(cache[workKey]?.sessions).toEqual([])
    $portalProjectSessions.set({})
  })

  it('records a projectTree refresh commit watermark so older in-flight delta GETs cannot revert a fresher tree title', async () => {
    const { isDeltaTargetCurrent, nextDeltaFenceTick } = await import('@/store/delta-refresh-watermarks')
    const { resetLiveSync } = await import('@/store/live-sync')
    resetLiveSync()
    $activeGatewayProfile.set('default')
    const olderDeltaTick = nextDeltaFenceTick()

    openGatewayReturning(['sess-tree-1'])
    await refreshProjectTree()

    expect(isDeltaTargetCurrent('projectTree', { connectionId: null, profile: 'default' }, olderDeltaTick)).toBe(false)
    expect(isDeltaTargetCurrent('projectTree', { connectionId: 'homelab', profile: 'default' }, olderDeltaTick)).toBe(
      true
    )
    expect(isDeltaTargetCurrent('recents', { connectionId: null, profile: 'default' }, olderDeltaTick)).toBe(true)
  })
})

describe('followActiveSessionCwd pin lock', () => {
  const treeProjects = [
    { id: 'p1', label: 'Project 1', path: '/work/proj1', repos: [], sessionCount: 0 },
    { id: 'p2', label: 'Project 2', path: '/work/proj2', repos: [], sessionCount: 0 }
  ]

  beforeEach(() => {
    window.localStorage.clear()
    vi.clearAllMocks()
    $projectScope.set('p1')
    $projectTree.set(treeProjects as SidebarProjectTree[])
    $selectedStoredSessionId.set('sess-1')
    $sessions.set([{ id: 'sess-1', cwd: '/work/proj1' } as never])
    $pinnedSessionIds.set([])
    $activeGatewayProfile.set('default')
    setShowAllProfiles(false)
    setSidebarAgentsGrouped(true)

    const request = vi.fn(async (method: string) => {
      if (method === 'projects.tree') {
        return { active_id: null, projects: treeProjects, scoped_session_ids: [] }
      }

      return { active_id: null, projects: [] }
    })
    const gateway = { connectionState: 'open', request }

    activeGateway.mockReturnValue(gateway as never)
    gatewayAtom.set(gateway as never)
  })

  afterEach(() => {
    $projectScope.set(ALL_PROJECTS)
    $projectTree.set([])
    $selectedStoredSessionId.set(null)
    $sessions.set([])
    $pinnedSessionIds.set([])
    activeGateway.mockReturnValue(null as never)
    gatewayAtom.set(null)
  })

  it.each(['local', 'persisted'])('keeps the sidebar on the original project for a %s pin', async pin => {
    if (pin === 'local') {
      pinSession('sess-1')
    } else {
      $sessions.set([{ ...$sessions.get()[0]!, pinned: true }])
    }

    setSidebarAgentsGrouped(false)

    await followActiveSessionCwd('/work/proj2')

    expect($projectScope.get()).toBe('p1')
    expect($sidebarAgentsGrouped.get()).toBe(false)
  })

  it('still follows an unpinned session into the project that now owns its cwd', async () => {
    await followActiveSessionCwd('/work/proj2')

    expect($projectScope.get()).toBe('p2')
    expect($sidebarAgentsGrouped.get()).toBe(true)
  })
})
