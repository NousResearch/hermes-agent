// @vitest-environment jsdom
import { beforeEach, describe, expect, it, vi } from 'vitest'

import type * as SessionsApi from '@/api/sessions'
import type * as GatewayStore from '@/store/gateway'
import type * as ProjectsStore from '@/store/projects'

const requestGatewayForAgent = vi.fn()
const setSessionProjectMembershipRemote = vi.fn()
const moveSessionToProject = vi.fn().mockResolvedValue(undefined)
const refreshProjects = vi.fn().mockResolvedValue(undefined)
const refreshProjectTree = vi.fn().mockResolvedValue(undefined)

// The profile-migration tests below load the real session-states graph, so every
// dependency stays real here and only the gateway/file-system edges are replaced
// (a partial store mock would leave that graph without exports it imports).
vi.mock('@/api/sessions', async importOriginal => ({
  ...(await importOriginal<typeof SessionsApi>()),
  setSessionProjectMembershipRemote: (...args: unknown[]) => setSessionProjectMembershipRemote(...args)
}))
vi.mock('@/store/gateway', async importOriginal => ({
  ...(await importOriginal<typeof GatewayStore>()),
  activeGatewayConnectionId: () => null,
  requestGatewayForAgent: (...args: unknown[]) => requestGatewayForAgent(...args)
}))
vi.mock('@/store/projects', async importOriginal => ({
  ...(await importOriginal<typeof ProjectsStore>()),
  refreshProjects: () => refreshProjects(),
  refreshProjectTree: () => refreshProjectTree()
}))

import { isDeltaTargetCurrent, nextDeltaFenceTick } from '@/store/delta-refresh-watermarks'
import { resetLiveSync } from '@/store/live-sync'
import { backendProjectOwnerMapForAgent } from '@/store/portal-project-owner-map'
import {
  $pendingPortalProjectForNewChat,
  $portalAgentProjects,
  $portalOptimisticSessionProject,
  $portalProjectBackendSupport,
  $portalProjectExpanded,
  $portalProjectSessions,
  agentPortalProjectsFor,
  armPortalProjectNewChat,
  claimPendingPortalProjectSession,
  createPortalProject,
  deletePortalProject,
  DETACHED_PORTAL_PROJECT,
  mergeBackendPortalProjects,
  mergePortalProjectView,
  moveSessionToPortalProject,
  pendingProjectClaimCandidate,
  PORTAL_PROJECT_NAME_MAX,
  portalProjectCacheKey,
  recordPortalBackendProjectSupport,
  rekeyPortalAgentProjects,
  renamePortalProject,
  resolvePortalProjectForSession
} from '@/store/portal-projects'
import { $portalCarriedSessions, carryPortalSession, visiblePortalCarriedRows } from '@/store/portal-projects-carried'
import {
  addPortalProjectFolderSynced,
  createPortalProjectSynced,
  fetchPortalProjectSessions,
  moveSessionToPortalProjectSynced,
  restorePortalSessionMembershipSynced,
  setPortalProjectAppearanceSynced,
  syncChangedPortalAgentProjects,
  syncPortalAgentProjects
} from '@/store/portal-projects-sync'
import { $sessions } from '@/store/session'
import { dropTilesForProfile, migrateTilesForProfile } from '@/store/session-states'
import { makeSessionInfo } from '@/test/session-info'
const owner = { connectionId: null, profile: 'default' }

beforeEach(() => {
  window.localStorage.clear()
  $portalAgentProjects.set({})
  $portalCarriedSessions.set({})
  $portalProjectExpanded.set({})
  $portalProjectSessions.set({})
  $portalProjectBackendSupport.set({})
  $portalOptimisticSessionProject.set({})
  $sessions.set([])
  requestGatewayForAgent.mockReset()
  setSessionProjectMembershipRemote.mockReset()
  moveSessionToProject.mockClear()
  refreshProjects.mockClear()
  refreshProjectTree.mockClear()
})

describe('portal-projects store', () => {
  it('creates an empty project (Flow B) and rejects empty or >25 char names', () => {
    expect(createPortalProject(owner, '   ')).toBeNull()
    expect(createPortalProject(owner, 'a'.repeat(PORTAL_PROJECT_NAME_MAX + 1))).toBeNull()

    const created = createPortalProject(owner, '  Q4 planning  ')
    expect(created).not.toBeNull()
    expect(created?.project.name).toBe('Q4 planning')

    const entry = agentPortalProjectsFor($portalAgentProjects.get(), owner)
    expect(entry.projects).toHaveLength(1)
    expect(entry.sessionProject).toEqual({})
  })

  it('creates a project and moves a chat into it (Flow A), and Undo deletes + restores membership', () => {
    const first = createPortalProject(owner, 'Existing', 's1')!
    const created = createPortalProject(owner, 'Design reviews', 's1')!

    expect(created.previousProjectId).toBe(first.project.id)
    expect(agentPortalProjectsFor($portalAgentProjects.get(), owner).sessionProject.s1).toBe(created.project.id)

    deletePortalProject(owner, created.project.id, {
      previousProjectId: created.previousProjectId,
      sessionId: 's1'
    })

    const afterUndo = agentPortalProjectsFor($portalAgentProjects.get(), owner)
    expect(afterUndo.projects.map(p => p.name)).toEqual(['Existing'])
    expect(afterUndo.sessionProject.s1).toBe(first.project.id)
  })

  it('moves chats into a project, removes them back to loose chats, renames, and rekeys on agent rename', () => {
    const p1 = createPortalProject(owner, 'Launch prep')!.project
    moveSessionToPortalProject(owner, 's2', p1.id)
    expect(agentPortalProjectsFor($portalAgentProjects.get(), owner).sessionProject.s2).toBe(p1.id)

    expect(renamePortalProject(owner, p1.id, 'Launch v2')).toBe(true)
    expect(agentPortalProjectsFor($portalAgentProjects.get(), owner).projects[0].name).toBe('Launch v2')

    moveSessionToPortalProject(owner, 's2', null)
    expect(agentPortalProjectsFor($portalAgentProjects.get(), owner).sessionProject.s2).toBeUndefined()

    const toOwner = { connectionId: null, profile: 'ops' }
    rekeyPortalAgentProjects(owner, toOwner)
    expect(agentPortalProjectsFor($portalAgentProjects.get(), owner).projects).toHaveLength(0)
    expect(agentPortalProjectsFor($portalAgentProjects.get(), toOwner).projects[0].name).toBe('Launch v2')
  })

  it("carries a renamed profile's projects and drops them with the profile, so a recreated one starts clean", async () => {
    const research = { connectionId: null, profile: 'research' }
    const renamed = { connectionId: null, profile: 'renamed' }
    const project = createPortalProject(research, 'Research notes', 's1')!.project
    const older = makeSessionInfo({ id: 's-older', profile: 'research', title: 'Older moved chat' })
    carryPortalSession(research, 's-older', project.id, { hydrated: older, loaded: false })

    await migrateTilesForProfile('research', 'renamed')

    // An older chat carried after a move goes with the profile, under its new name.
    expect(visiblePortalCarriedRows($portalCarriedSessions.get())).toEqual([
      expect.objectContaining({ id: 's-older', profile: 'renamed', project_id: project.id })
    ])

    expect(agentPortalProjectsFor($portalAgentProjects.get(), research).projects).toEqual([])
    expect(agentPortalProjectsFor($portalAgentProjects.get(), renamed).projects.map(p => p.name)).toEqual([
      'Research notes'
    ])
    expect(agentPortalProjectsFor($portalAgentProjects.get(), renamed).sessionProject.s1).toBe(project.id)
    expect($portalProjectExpanded.get()[project.id]).toBe(true)

    dropTilesForProfile('renamed')

    expect($portalAgentProjects.get()).toEqual({})
    expect($portalProjectExpanded.get()).toEqual({})
    expect($portalCarriedSessions.get()).toEqual({})
  })

  it('arms from an existing chat without prematurely disarming and files the newly created session', () => {
    const p1 = createPortalProject(owner, 'Q4 planning')!.project
    armPortalProjectNewChat(owner, p1.id, ['existing-1'], 'existing-1')
    expect($portalProjectExpanded.get()[p1.id]).toBe(true)
    expect($pendingPortalProjectForNewChat.get()?.armedAtSessionId).toBe('existing-1')
    expect($pendingPortalProjectForNewChat.get()?.leftArmedSession).toBe(false)

    expect(claimPendingPortalProjectSession(owner, 'existing-1')).toBe(false)
    expect(claimPendingPortalProjectSession({ connectionId: null, profile: 'other' }, 'new-1')).toBe(false)

    expect(claimPendingPortalProjectSession(owner, 'new-1')).toBe(true)
    expect($pendingPortalProjectForNewChat.get()).toBeNull()
    expect(agentPortalProjectsFor($portalAgentProjects.get(), owner).sessionProject['new-1']).toBe(p1.id)
  })

  it('never hands an armed project New chat a provisional draft', () => {
    const draft = makeSessionInfo({ id: '__hermes-new-session-draft__', provisional: true })
    const stub = makeSessionInfo({ id: 'draft-stub', provisional: true })
    const real = makeSessionInfo({ id: 'real-new' })
    const baseline = new Set(['existing-1'])

    expect(pendingProjectClaimCandidate([draft, stub], baseline)).toBeUndefined()
    expect(pendingProjectClaimCandidate([draft, stub, real], baseline)).toBe(real)
    expect(pendingProjectClaimCandidate([draft], new Set())).toBeUndefined()
  })

  it('merges backend projects.db records and matches sessions by longest workspace folder prefix', () => {
    mergeBackendPortalProjects(owner, [
      {
        color: '#22c55e',
        created_at: 100,
        folders: [{ is_primary: true, path: '/work' }],
        icon: 'repo',
        id: 'p_root',
        name: 'Work',
        primary_path: '/work',
        slug: 'work'
      },
      {
        created_at: 200,
        folders: [{ is_primary: true, path: '/work/hermes' }],
        id: 'p_hermes',
        name: 'Hermes',
        primary_path: '/work/hermes',
        slug: 'hermes'
      }
    ])

    const entry = agentPortalProjectsFor($portalAgentProjects.get(), owner)
    expect(entry.projects.map(p => [p.id, p.path, p.color, p.icon, p.backend])).toEqual([
      ['p_root', '/work', '#22c55e', 'repo', true],
      ['p_hermes', '/work/hermes', null, null, true]
    ])

    expect(resolvePortalProjectForSession(entry, { cwd: '/work/hermes/apps/desktop', id: 's-nested' })).toBe('p_hermes')
    expect(resolvePortalProjectForSession(entry, { cwd: '/work/other', id: 's-parent' })).toBe('p_root')
    expect(resolvePortalProjectForSession(entry, { cwd: '/tmp', id: 's-outside' })).toBeNull()

    // Explicit override takes precedence over cwd matching.
    moveSessionToPortalProject(owner, 's-nested', 'p_root')
    const updated = agentPortalProjectsFor($portalAgentProjects.get(), owner)
    expect(resolvePortalProjectForSession(updated, { cwd: '/work/hermes/apps/desktop', id: 's-nested' })).toBe('p_root')

    // Explicit detach prevents cwd prefix matching from re-filing the chat back into its folder project.
    moveSessionToPortalProject(owner, 's-nested', null, { detach: true })
    const detached = agentPortalProjectsFor($portalAgentProjects.get(), owner)
    expect(resolvePortalProjectForSession(detached, { cwd: '/work/hermes/apps/desktop', id: 's-nested' })).toBeNull()

    // Identical backend merge is a no-op (preserves store reference identity).
    const beforeRef = $portalAgentProjects.get()
    mergeBackendPortalProjects(owner, [
      {
        color: '#22c55e',
        created_at: 999,
        folders: [{ is_primary: true, path: '/work' }],
        icon: 'repo',
        id: 'p_root',
        name: 'Work',
        primary_path: '/work',
        slug: 'work'
      },
      {
        created_at: 999,
        folders: [{ is_primary: true, path: '/work/hermes' }],
        id: 'p_hermes',
        name: 'Hermes',
        primary_path: '/work/hermes',
        slug: 'hermes'
      }
    ])
    expect($portalAgentProjects.get()).toBe(beforeRef)
  })

  it('syncs folder-backed & folder-less creation, appearance, and folder attachment through gateway RPCs', async () => {
    requestGatewayForAgent
      .mockResolvedValueOnce({
        project: {
          created_at: 300,
          folders: [{ is_primary: true, path: '/repo/app' }],
          id: 'p_app',
          name: 'App',
          primary_path: '/repo/app',
          slug: 'app'
        }
      })
      .mockResolvedValueOnce({})

    const created = await createPortalProjectSynced(owner, 'App', {
      folder: '/repo/app',
      moveSessionId: 's-move'
    })
    expect(created?.project.id).toBe('p_app')
    expect(created?.project.path).toBe('/repo/app')
    expect(created?.project.backend).toBe(true)
    expect(requestGatewayForAgent).toHaveBeenNthCalledWith(
      1,
      null,
      'default',
      'projects.create',
      { folders: ['/repo/app'], name: 'App', primary_path: '/repo/app', profile: 'default' },
      8000,
      undefined,
      { spawnPriority: 'foreground' }
    )
    expect(requestGatewayForAgent).toHaveBeenNthCalledWith(
      2,
      null,
      'default',
      'session.workspace.move',
      { cwd: '/repo/app', profile: 'default', session_key: 's-move' },
      8000,
      undefined,
      { spawnPriority: 'foreground' }
    )
    requestGatewayForAgent.mockResolvedValueOnce({})
    setPortalProjectAppearanceSynced(owner, created!.project, { color: '#f59e0b', icon: 'rocket' })
    expect(agentPortalProjectsFor($portalAgentProjects.get(), owner).projects[0]).toMatchObject({
      color: '#f59e0b',
      icon: 'rocket'
    })

    requestGatewayForAgent.mockResolvedValueOnce({})
    addPortalProjectFolderSynced(owner, created!.project, '/repo/docs')
    expect(agentPortalProjectsFor($portalAgentProjects.get(), owner).projects[0].folders).toEqual([
      '/repo/app',
      '/repo/docs'
    ])

    requestGatewayForAgent.mockResolvedValueOnce({
      projects: [
        {
          created_at: 400,
          folders: [],
          id: 'p_notes',
          name: 'Q4 notes',
          primary_path: null,
          slug: 'q4-notes'
        }
      ]
    })
    await syncPortalAgentProjects(owner)
    expect(agentPortalProjectsFor($portalAgentProjects.get(), owner).projects.map(p => p.id)).toEqual(['p_notes'])
  })

  it('reads again when a project changes while an older read is still running', async () => {
    const older = Promise.withResolvers<unknown>()
    const list = (name: string) => ({ projects: [{ created_at: 1, folders: [], id: 'p_trip', name, primary_path: null }] })
    let reads = 0
    requestGatewayForAgent.mockImplementation((_conn, _profile, method) =>
      method !== 'projects.list' ? Promise.resolve({ projects: [] }) : ++reads === 1 ? older.promise : Promise.resolve(list('Summer trip'))
    )

    void syncPortalAgentProjects(owner)
    const changed = [syncChangedPortalAgentProjects(owner), syncChangedPortalAgentProjects(owner)]
    older.resolve(list('Trip'))
    await Promise.all(changed)

    expect(agentPortalProjectsFor($portalAgentProjects.get(), owner).projects.map(p => p.name)).toEqual(['Summer trip'])
    expect(reads).toBe(2)
  })

  it('HADESK-230: syncs authoritative projects.tree counts per owner without touching unscoped $projectTree', async () => {
    const remoteOwner = { connectionId: 'ham', profile: 'default' }
    requestGatewayForAgent.mockImplementation(async (_conn, _profile, method) => {
      if (method === 'projects.list') {
        return {
          projects: [
            {
              created_at: 100,
              folders: [{ is_primary: true, path: '/srv/mercury' }],
              id: 'p_mercury',
              name: 'mercury-relay-plugin',
              primary_path: '/srv/mercury'
            }
          ]
        }
      }

      if (method === 'projects.tree') {
        return {
          projects: [
            {
              id: 'p_mercury',
              isAuto: false,
              isNoProject: false,
              label: 'mercury-relay-plugin',
              path: '/srv/mercury',
              repos: [],
              sessionCount: 5,
              sessionIds: ['s-old-1', 's-old-2', 's-old-3', 's-old-4', 's-old-5']
            },
            {
              id: '/srv/auto-repo',
              isAuto: true,
              isNoProject: false,
              label: 'auto-repo',
              path: '/srv/auto-repo',
              repos: [],
              sessionCount: 9,
              sessionIds: ['s-auto-1']
            }
          ]
        }
      }

      return {}
    })

    await syncPortalAgentProjects(remoteOwner)

    expect(requestGatewayForAgent).toHaveBeenCalledWith(
      'ham',
      'default',
      'projects.tree',
      { preview_limit: 3, profile: 'default' },
      15_000
    )

    const entry = agentPortalProjectsFor($portalAgentProjects.get(), remoteOwner)
    const project = entry.projects[0]
    const backendEntry = $portalProjectSessions.get()[portalProjectCacheKey(remoteOwner, 'p_mercury')]
    expect(backendEntry?.sessionCount).toBe(5)
    expect(backendEntry?.sessionIds).toHaveLength(5)
    // Auto projects are excluded from explicit portal projects cache.
    expect($portalProjectSessions.get()[portalProjectCacheKey(remoteOwner, '/srv/auto-repo')]).toBeUndefined()

    // With 0 sessions loaded on page 1, merged view still reports authoritative count = 5.
    const view = mergePortalProjectView({
      agentProjects: entry,
      allAgentSessionsById: new Map(),
      archivedIds: new Set(),
      backendEntry,
      isPinned: () => false,
      loadedProjectSessions: [],
      project,
      removedIds: new Set(),
      searching: false
    })
    expect(view.count).toBe(5)
    expect(view.hydrated).toBe(false)
  })

  it('HADESK-230: fetches projects.project_sessions for the owning machine/profile, tags rows, deduplicates live rows, and respects detach/tombstone/archive/pin', async () => {
    const remoteOwner = { connectionId: 'ham', profile: 'ops' }
    mergeBackendPortalProjects(remoteOwner, [
      {
        created_at: 100,
        folders: [{ is_primary: true, path: '/srv/mercury' }],
        id: 'p_mercury',
        name: 'mercury-relay-plugin',
        primary_path: '/srv/mercury'
      }
    ])

    requestGatewayForAgent.mockResolvedValueOnce({
      project: {
        id: 'p_mercury',
        label: 'mercury-relay-plugin',
        path: '/srv/mercury',
        repos: [
          {
            groups: [
              {
                id: 'lane-main',
                label: 'main',
                path: '/srv/mercury',
                sessions: [
                  { id: 's-1', last_active: 500, started_at: 500, title: 'Stale title 1' },
                  { id: 's-2', last_active: 400, started_at: 400, title: 'Old chat 2' },
                  { id: 's-3', last_active: 300, started_at: 300, title: 'Detached chat 3' },
                  { id: 's-4', last_active: 200, started_at: 200, title: 'Deleted chat 4' },
                  { id: 's-5', last_active: 100, started_at: 100, title: 'Pinned chat 5' }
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
        sessionIds: ['s-1', 's-2', 's-3', 's-4', 's-5']
      }
    })

    await fetchPortalProjectSessions(remoteOwner, 'p_mercury')

    expect(requestGatewayForAgent).toHaveBeenCalledWith(
      'ham',
      'ops',
      'projects.project_sessions',
      { profile: 'ops', project_id: 'p_mercury' },
      15_000
    )

    const backendEntry = $portalProjectSessions.get()[portalProjectCacheKey(remoteOwner, 'p_mercury')]
    expect(backendEntry?.sessions?.map(s => [s.id, s.connection_id, s.profile])).toEqual([
      ['s-1', 'ham', 'ops'],
      ['s-2', 'ham', 'ops'],
      ['s-3', 'ham', 'ops'],
      ['s-4', 'ham', 'ops'],
      ['s-5', 'ham', 'ops']
    ])

    // Detach s-3 back to loose chats.
    moveSessionToPortalProject(remoteOwner, 's-3', null, { detach: true })
    const entry = agentPortalProjectsFor($portalAgentProjects.get(), remoteOwner)
    expect(entry.sessionProject['s-3']).toBe(DETACHED_PORTAL_PROJECT)

    const validIds = new Set(entry.projects.map(p => p.id))
    const backendOwnerMap = backendProjectOwnerMapForAgent($portalProjectSessions.get(), remoteOwner, validIds)
    // Worktree session matched by backend tree stays in project (never duplicates in looseSessions).
    expect(resolvePortalProjectForSession(entry, { cwd: '/srv/worktree-elsewhere', id: 's-2' }, backendOwnerMap)).toBe(
      'p_mercury'
    )
    // Explicit detach still wins over backend tree ownership.
    expect(resolvePortalProjectForSession(entry, { cwd: '/srv/mercury', id: 's-3' }, backendOwnerMap)).toBeNull()

    const liveRow1 = {
      connection_id: 'ham',
      cwd: '/srv/mercury',
      id: 's-1',
      last_active: 550,
      profile: 'ops',
      started_at: 500,
      title: 'Live fresh title 1'
    } as never

    const view = mergePortalProjectView({
      agentProjects: entry,
      allAgentSessionsById: new Map([['s-1', liveRow1]]),
      archivedIds: new Set(),
      backendEntry,
      backendOwnerMap,
      isPinned: id => id === 's-5',
      loadedProjectSessions: [liveRow1],
      project: entry.projects[0],
      removedIds: new Set(['s-4']),
      searching: false
    })

    // Live row wins for s-1; s-2 comes from fetched project_sessions; s-3 detached, s-4 deleted, s-5 pinned.
    expect(view.hydrated).toBe(true)
    expect(view.count).toBe(2)
    expect(view.sessions.map(s => [s.id, s.title])).toEqual([
      ['s-1', 'Live fresh title 1'],
      ['s-2', 'Old chat 2']
    ])
  })

  it('resolves authoritative tri-state backend project_id, archived/deleted fallback, and keeps stale localStorage inert', () => {
    mergeBackendPortalProjects(owner, [
      { id: 'p_bundles', name: 'Bundles' },
      { id: 'p_repo', name: 'Repo', primary_path: '/work/repo' }
    ])
    // Seed a legacy localStorage entry that disagrees with backend state.
    moveSessionToPortalProject(owner, 's-legacy-only', 'p_bundles')
    const entry = agentPortalProjectsFor($portalAgentProjects.get(), owner)
    const ownerMap = new Map([['s-detached', 'p_repo']])

    // 1. Explicit backend project_id claims pathless & overrides folder prefix.
    expect(
      resolvePortalProjectForSession(
        entry,
        { cwd: null, id: 's-pathless', project_id: 'p_bundles' },
        ownerMap,
        { backendSupportsProjectId: true }
      )
    ).toBe('p_bundles')
    expect(
      resolvePortalProjectForSession(
        entry,
        { cwd: '/work/repo/sub', id: 's-override', project_id: 'p_bundles' },
        ownerMap,
        { backendSupportsProjectId: true }
      )
    ).toBe('p_bundles')

    // 2. Explicit backend detach ("") beats folder prefix AND backendOwnerMap.
    expect(
      resolvePortalProjectForSession(
        entry,
        { cwd: '/work/repo/sub', id: 's-detached', project_id: DETACHED_PORTAL_PROJECT },
        ownerMap,
        { backendSupportsProjectId: true }
      )
    ).toBeNull()

    // 3. On a project_id-capable backend, unimported legacy localStorage entry stays inert.
    expect(
      resolvePortalProjectForSession(
        entry,
        { cwd: null, id: 's-legacy-only', project_id: null },
        ownerMap,
        { backendSupportsProjectId: true }
      )
    ).toBeNull()

    // 4. Archived project_id falls back to active folder prefix; unarchiving restores ownership.
    mergeBackendPortalProjects(owner, [
      { archived: true, id: 'p_bundles', name: 'Bundles' },
      { id: 'p_repo', name: 'Repo', primary_path: '/work/repo' }
    ])
    const archivedEntry = agentPortalProjectsFor($portalAgentProjects.get(), owner)
    expect(
      resolvePortalProjectForSession(
        archivedEntry,
        { cwd: '/work/repo/sub', id: 's-override', project_id: 'p_bundles' },
        undefined,
        { backendSupportsProjectId: true }
      )
    ).toBe('p_repo')
    expect(
      resolvePortalProjectForSession(
        archivedEntry,
        { cwd: null, id: 's-pathless', project_id: 'p_bundles' },
        undefined,
        { backendSupportsProjectId: true }
      )
    ).toBeNull()

    mergeBackendPortalProjects(owner, [
      { archived: false, id: 'p_bundles', name: 'Bundles' },
      { id: 'p_repo', name: 'Repo', primary_path: '/work/repo' }
    ])
    const unarchivedEntry = agentPortalProjectsFor($portalAgentProjects.get(), owner)
    expect(
      resolvePortalProjectForSession(
        unarchivedEntry,
        { cwd: '/work/repo/sub', id: 's-override', project_id: 'p_bundles' },
        undefined,
        { backendSupportsProjectId: true }
      )
    ).toBe('p_bundles')

    // 5. Deleted project (absent from projects) also falls back to active folder prefix.
    mergeBackendPortalProjects(owner, [{ id: 'p_repo', name: 'Repo', primary_path: '/work/repo' }])
    const deletedEntry = agentPortalProjectsFor($portalAgentProjects.get(), owner)
    expect(
      resolvePortalProjectForSession(
        deletedEntry,
        { cwd: '/work/repo/sub', id: 's-override', project_id: 'p_bundles' },
        undefined,
        { backendSupportsProjectId: true }
      )
    ).toBe('p_repo')
  })

  it('persists metadata-only filing and exact Undo on project_id-capable backends without moving cwd', async () => {
    recordPortalBackendProjectSupport(owner, true)
    mergeBackendPortalProjects(owner, [
      { id: 'p_bundles', name: 'Bundles' },
      { id: 'p_repo', name: 'Repo', primary_path: '/work/repo' }
    ])
    $sessions.set([
      { cwd: '/work/other', id: 's-1', profile: 'default', project_id: null, started_at: 1 } as never
    ])
    setSessionProjectMembershipRemote.mockResolvedValue({ ok: true, project_id: 'p_repo', revision: 2 })
    requestGatewayForAgent.mockResolvedValue({ projects: [] })

    const repoProject = agentPortalProjectsFor($portalAgentProjects.get(), owner).projects[1]
    const moved = await moveSessionToPortalProjectSynced(owner, 's-1', repoProject)
    expect(moved).toBe(true)
    expect(setSessionProjectMembershipRemote).toHaveBeenCalledTimes(1)

    // Sent metadata-only PATCH (never session.workspace.move, even for folder-backed projects!).
    expect(setSessionProjectMembershipRemote).toHaveBeenCalledWith(
      's-1',
      { project_id: 'p_repo', state: 'assigned' },
      { profile: 'default' }
    )
    expect(requestGatewayForAgent).not.toHaveBeenCalledWith(
      expect.anything(),
      expect.anything(),
      'session.workspace.move',
      expect.anything(),
      expect.anything(),
      expect.anything(),
      expect.anything()
    )
    expect($sessions.get()[0].project_id).toBe('p_repo')

    // Exact Undo restores prior NULL via { state: 'auto' } (not detached!).
    setSessionProjectMembershipRemote.mockResolvedValueOnce({ ok: true, project_id: null, revision: 3 })
    await restorePortalSessionMembershipSynced(owner, 's-1', {
      backendSupported: true,
      fallbackProject: null,
      storedProjectId: null
    })
    expect(setSessionProjectMembershipRemote).toHaveBeenLastCalledWith(
      's-1',
      { state: 'auto' },
      { profile: 'default' }
    )
    expect($sessions.get()[0].project_id).toBeNull()

    // On refusal, moveSessionToPortalProjectSynced resolves false and rolls back optimistic state
    // so callers suppress misleading "Moved to ..." success toasts.
    setSessionProjectMembershipRemote.mockRejectedValueOnce(new Error('422 invalid_project'))
    const ok = await moveSessionToPortalProjectSynced(owner, 's-1', { backend: true, id: 'p_deleted', path: null })
    expect(ok).toBe(false)
    expect($portalOptimisticSessionProject.get()).toEqual({})
    expect($sessions.get()[0].project_id).toBeNull()
  })

  it('keeps legacy workspace.move fallback for folder-backed moves on older backends lacking project_id', async () => {
    recordPortalBackendProjectSupport(owner, false)
    mergeBackendPortalProjects(owner, [{ id: 'p_repo', name: 'Repo', primary_path: '/work/repo' }])
    requestGatewayForAgent.mockResolvedValue({ projects: [] })

    const repoProject = agentPortalProjectsFor($portalAgentProjects.get(), owner).projects[0]
    const ok = await moveSessionToPortalProjectSynced(owner, 's-legacy', repoProject)
    expect(ok).toBe(true)
    expect(requestGatewayForAgent).toHaveBeenCalledWith(
      null,
      'default',
      'session.workspace.move',
      { cwd: '/work/repo', profile: 'default', session_key: 's-legacy' },
      expect.any(Number),
      undefined,
      { spawnPriority: 'foreground' }
    )
    expect(setSessionProjectMembershipRemote).not.toHaveBeenCalled()
  })

  it('commits a per-project portalProjects watermark only when fetchPortalProjectSessions publishes rows', async () => {
    resetLiveSync()
    const olderTick = nextDeltaFenceTick()

    // syncPortalAgentProjects with unchanged/empty counts must NOT advance the watermark for proj-a.
    requestGatewayForAgent.mockImplementation(async (_conn: unknown, _profile: unknown, method: string) => {
      if (method === 'projects.list') {
        return { projects: [{ id: 'proj-a', name: 'A', primary_path: '/a' }] }
      }

      if (method === 'projects.tree') {
        return { projects: [{ id: 'proj-a', name: 'A', repos: [], sessionCount: 0, sessionIds: [] }] }
      }

      return {}
    })
    await syncPortalAgentProjects(owner)

    // Tree commit fences the non-explicit shelf (`__no_project__`), while untouched explicit
    // projects remain unfenced until fetchPortalProjectSessions publishes their rows.
    expect(isDeltaTargetCurrent('portalProjects', owner, olderTick, '__no_project__')).toBe(false)
    expect(isDeltaTargetCurrent('portalProjects', owner, olderTick, 'proj-a')).toBe(true)

    // Fetching proj-a's project_sessions commits a watermark ONLY for proj-a (not proj-b).
    requestGatewayForAgent.mockResolvedValueOnce({
      project: {
        id: 'proj-a',
        name: 'A',
        repos: [
          {
            groups: [{ sessions: [makeSessionInfo({ id: 's-pa-1', title: 'Fresh A' })] }],
            name: 'repo'
          }
        ],
        sessionCount: 1,
        sessionIds: ['s-pa-1']
      }
    })
    await fetchPortalProjectSessions(owner, 'proj-a', { force: true })

    expect(isDeltaTargetCurrent('portalProjects', owner, olderTick, 'proj-a')).toBe(false)
    expect(isDeltaTargetCurrent('portalProjects', owner, olderTick, 'proj-b')).toBe(true)
  })

  it('fences paged head rows on syncPortalAgentProjects and fetchPortalProjectSessions while leaving carried older-page rows (and lineage roots) eligible and refreshing shelf-returned tail copies', async () => {
    resetLiveSync()
    const headRow = makeSessionInfo({ id: 's-head', last_active: 300, title: 'Head row' })
    const pinnedTailRow = makeSessionInfo({
      id: 's-pinned-tail',
      last_active: 150,
      pinned: true,
      title: 'Stale pinned tail'
    })
    const tailRow = makeSessionInfo({
      _lineage_ids: ['s-tail-root', 's-tail-tip'],
      _lineage_root_id: 's-tail-root',
      id: 's-tail-tip',
      last_active: 100,
      title: 'Older page-2 row'
    })

    // Pre-seed a paged project that already loaded older page-2 rows (`s-pinned-tail` + lineage `s-tail-tip`).
    $portalProjectSessions.set({
      [portalProjectCacheKey(owner, 'proj-paged')]: {
        failed: false,
        hasMore: true,
        loading: false,
        nextCursor: 'cur-2',
        paged: true,
        sessionCount: 5,
        sessionIds: ['s-head', 's-pinned-tail', 's-tail-tip'],
        sessions: [headRow, pinnedTailRow, tailRow]
      }
    })

    const beforeTreeDelta = nextDeltaFenceTick()
    requestGatewayForAgent.mockImplementation(async (_conn: unknown, _profile: unknown, method: string) => {
      if (method === 'projects.list') {
        return { projects: [{ id: 'proj-paged', name: 'Paged', primary_path: '/p' }] }
      }

      if (method === 'projects.tree') {
        return {
          projects: [
            {
              hasMore: true,
              id: 'proj-paged',
              name: 'Paged',
              nextCursor: 'cur-1',
              previewSessions: [makeSessionInfo({ id: 's-head', last_active: 400, title: 'Fresh head from tree' })],
              repos: [],
              sessionCount: 5,
              sessionIds: ['s-head'],
              shelfSessions: [
                makeSessionInfo({
                  id: 's-pinned-tail',
                  last_active: 160,
                  pinned: true,
                  title: 'Fresh pinned shelf title'
                })
              ]
            }
          ]
        }
      }

      return {}
    })
    await syncPortalAgentProjects(owner)

    // Paged syncPortalAgentProjects fences fresh page-1 row `s-head` and shelf-refreshed `s-pinned-tail`
    // (whose list copy in `sessions` is replaced with the fresh shelf row), while keeping carried
    // `s-tail-tip` AND its lineage root `s-tail-root` eligible.
    const afterTree = $portalProjectSessions.get()[portalProjectCacheKey(owner, 'proj-paged')]
    expect(afterTree?.sessions?.find(row => row.id === 's-pinned-tail')?.title).toBe('Fresh pinned shelf title')
    expect(
      isDeltaTargetCurrent('portalProjects', owner, beforeTreeDelta, { projectId: 'proj-paged', sessionId: 's-head' })
    ).toBe(false)
    expect(
      isDeltaTargetCurrent('portalProjects', owner, beforeTreeDelta, {
        projectId: 'proj-paged',
        sessionId: 's-pinned-tail'
      })
    ).toBe(false)
    expect(
      isDeltaTargetCurrent('portalProjects', owner, beforeTreeDelta, {
        projectId: 'proj-paged',
        sessionId: 's-tail-tip'
      })
    ).toBe(true)
    expect(
      isDeltaTargetCurrent('portalProjects', owner, beforeTreeDelta, {
        projectId: 'proj-paged',
        sessionId: 's-tail-root'
      })
    ).toBe(true)

    const beforeFetchDelta = nextDeltaFenceTick()
    requestGatewayForAgent.mockResolvedValueOnce({
      project: {
        hasMore: true,
        id: 'proj-paged',
        name: 'Paged',
        nextCursor: 'cur-1',
        repos: [
          {
            groups: [
              {
                sessions: [
                  makeSessionInfo({ id: 's-head', last_active: 500, title: 'Fresh head from fetch' }),
                  // Compressed chat `s-tail-tip` rotated onto page 1 under a new tip id sharing `_lineage_root_id`.
                  makeSessionInfo({
                    _lineage_ids: ['s-tail-root', 's-tail-tip', 's-tail-tip-v2'],
                    _lineage_root_id: 's-tail-root',
                    id: 's-tail-tip-v2',
                    last_active: 450,
                    title: 'Compressed chat new tip'
                  })
                ]
              }
            ],
            name: 'repo'
          }
        ],
        sessionCount: 5,
        sessionIds: ['s-head', 's-tail-tip-v2'],
        shelfSessions: []
      }
    })
    await fetchPortalProjectSessions(owner, 'proj-paged', { force: true })

    // Only the new compressed tip survives in `sessions` (the old `s-tail-tip` copy is dropped by lineage match),
    // and both the new and old tip/root identities are now fenced while unrelated carried rows stay eligible.
    const afterFetch = $portalProjectSessions.get()[portalProjectCacheKey(owner, 'proj-paged')]
    const afterFetchIds = (afterFetch?.sessions ?? []).map(row => row.id)
    expect(afterFetchIds).toContain('s-tail-tip-v2')
    expect(afterFetchIds).not.toContain('s-tail-tip')
    expect(
      isDeltaTargetCurrent('portalProjects', owner, beforeFetchDelta, { projectId: 'proj-paged', sessionId: 's-head' })
    ).toBe(false)
    expect(
      isDeltaTargetCurrent('portalProjects', owner, beforeFetchDelta, {
        projectId: 'proj-paged',
        sessionId: 's-tail-tip-v2'
      })
    ).toBe(false)
    expect(
      isDeltaTargetCurrent('portalProjects', owner, beforeFetchDelta, {
        projectId: 'proj-paged',
        sessionId: 's-tail-tip'
      })
    ).toBe(false)
    expect(
      isDeltaTargetCurrent('portalProjects', owner, beforeFetchDelta, {
        projectId: 'proj-paged',
        sessionId: 's-tail-root'
      })
    ).toBe(false)
    expect(
      isDeltaTargetCurrent('portalProjects', owner, beforeFetchDelta, {
        projectId: 'proj-paged',
        sessionId: 's-pinned-tail'
      })
    ).toBe(true)

    // When a rotated compressed tip is the ONLY overlap with the previous tail, exact-ID
    // contiguity does NOT hold -> reset to page 1 + fresh cursor rather than skipping unseen rows.
    requestGatewayForAgent.mockResolvedValueOnce({
      project: {
        hasMore: true,
        id: 'proj-paged',
        name: 'Paged',
        nextCursor: 'cur-fresh-gap',
        repos: [
          {
            groups: [
              {
                sessions: [
                  makeSessionInfo({ id: 's-burst-new', last_active: 700, title: 'Burst new chat' }),
                  makeSessionInfo({
                    _lineage_ids: ['s-tail-root', 's-tail-tip', 's-tail-tip-v2', 's-tail-tip-v3'],
                    _lineage_root_id: 's-tail-root',
                    id: 's-tail-tip-v3',
                    last_active: 650,
                    title: 'Compressed chat rotated again'
                  })
                ]
              }
            ],
            name: 'repo'
          }
        ],
        sessionCount: 35,
        sessionIds: ['s-burst-new', 's-tail-tip-v3'],
        shelfSessions: []
      }
    })
    await fetchPortalProjectSessions(owner, 'proj-paged', { force: true })

    const afterGap = $portalProjectSessions.get()[portalProjectCacheKey(owner, 'proj-paged')]
    expect(afterGap?.nextCursor).toBe('cur-fresh-gap')
    expect((afterGap?.sessions ?? []).map(row => row.id)).toEqual(['s-burst-new', 's-tail-tip-v3'])
  })
})
