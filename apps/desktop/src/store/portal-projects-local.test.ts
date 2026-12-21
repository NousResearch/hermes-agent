// @vitest-environment jsdom
import { act, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type * as SessionsApi from '@/api/sessions'
import { useSyncPortalBackendProjects } from '@/app/chat/sidebar/portal/use-sync-portal-backend-projects'
import type { SessionInfo } from '@/hermes'
import type * as GatewayStore from '@/store/gateway'
import { notifySessionsChanged, resetLiveSync } from '@/store/live-sync'
import { patchPortalProjectSessionRow, removePortalProjectSessionRow } from '@/store/portal-project-delta'
import {
  $portalAgentProjects,
  $portalLocalProjectSessions,
  $portalOptimisticSessionProject,
  $portalProjectSessions,
  agentPortalProjectsFor,
  createPortalProject,
  dropPortalAgentProjects,
  mergeBackendPortalProjects,
  mergePortalProjectView,
  moveSessionToPortalProject,
  portalOptimisticKey,
  type PortalProject,
  portalProjectCacheKey,
  recordPortalBackendProjectSupport,
  rekeyPortalAgentProjects
} from '@/store/portal-projects'
import {
  $portalCarriedSessions,
  $portalDetachedSessionIds,
  $portalNoProjectPreviewSessions,
  carryPortalSession,
  persistedPortalDetachedIdsFor,
  sidebarPortalCarriedRows,
  visiblePortalCarriedRows
} from '@/store/portal-projects-carried'
import {
  fetchLocalPortalProjectSessions,
  portalProjectSessionsEntry,
  resetLocalPortalProjectHydration
} from '@/store/portal-projects-local'
import {
  fetchDetachedPortalSessions,
  moveSessionToPortalProjectSynced,
  resetDetachedPortalSessionHydration,
  syncPortalAgentProjects
} from '@/store/portal-projects-sync'
import { $sessions } from '@/store/session'
import { $removedSessionIds, tombstoneSessions } from '@/store/session-removal'
import { $archivedSessions } from '@/store/sidebar-archive'

const getSession = vi.fn()
const setSessionProjectMembershipRemote = vi.fn()
const requestGatewayForAgent = vi.fn()

vi.mock('@/api/sessions', async importOriginal => ({
  ...(await importOriginal<typeof SessionsApi>()),
  getSession: (...args: unknown[]) => getSession(...args),
  setSessionProjectMembershipRemote: (...args: unknown[]) => setSessionProjectMembershipRemote(...args)
}))
vi.mock('@/store/gateway', async importOriginal => ({
  ...(await importOriginal<typeof GatewayStore>()),
  activeGatewayConnectionId: () => null,
  requestGatewayForAgent: (...args: unknown[]) => requestGatewayForAgent(...args)
}))

const owner = { connectionId: null, profile: 'default' }

const row = (id: string, startedAt: number, cwd?: string): SessionInfo =>
  ({ cwd, id, message_count: 2, profile: 'default', project_id: null, started_at: startedAt, title: id }) as SessionInfo

const recent = row('recent-1', 2000)

const viewIds = (project: PortalProject) =>
  mergePortalProjectView({
    agentProjects: agentPortalProjectsFor($portalAgentProjects.get(), owner),
    allAgentSessionsById: new Map([[recent.id, recent]]),
    archivedIds: new Set(),
    backendEntry: portalProjectSessionsEntry(project, owner, {}, $portalLocalProjectSessions.get()),
    backendSupportsProjectId: true,
    isPinned: () => false,
    loadedProjectSessions: [],
    owner,
    project,
    removedIds: new Set(),
    searching: false
  }).sessions.map(session => session.id)

beforeEach(() => {
  window.localStorage.clear()
  $portalAgentProjects.set({})
  $portalLocalProjectSessions.set({})
  $portalProjectSessions.set({})
  $portalOptimisticSessionProject.set({})
  $portalCarriedSessions.set({})
  $portalDetachedSessionIds.set({})
  $portalNoProjectPreviewSessions.set({})
  $archivedSessions.set([])
  resetLiveSync()
  resetLocalPortalProjectHydration()
  resetDetachedPortalSessionHydration()
  getSession.mockReset()
  setSessionProjectMembershipRemote.mockReset()
  requestGatewayForAgent.mockReset()
  requestGatewayForAgent.mockResolvedValue({ projects: [] })
  recordPortalBackendProjectSupport(owner, true)
  // After a reload only the recents window is loaded; the filed chats are older than it.
  $sessions.set([recent])
})

afterEach(() => {
  vi.useRealTimers()
})

describe('a local-only project after a reload', () => {
  it('lists a filed chat older than the loaded window, and not once it is deleted', async () => {
    const created = createPortalProject(owner, 'Notes', 'old-1')
    const project = created!.project
    expect(project.backend).toBeFalsy()

    // After a reload only the recents window is loaded; the filed chat is older than it.
    const recent = row('recent-1', 2000)
    $sessions.set([recent])
    getSession.mockImplementation(async (id: string) => (id === 'old-1' ? row('old-1', 10) : Promise.reject()))

    await fetchLocalPortalProjectSessions(owner, project.id)

    const agentProjects = agentPortalProjectsFor($portalAgentProjects.get(), owner)

    const view = () =>
      mergePortalProjectView({
        agentProjects,
        allAgentSessionsById: new Map([[recent.id, recent]]),
        archivedIds: new Set(),
        backendEntry: portalProjectSessionsEntry(project, owner, {}, $portalLocalProjectSessions.get()),
        backendSupportsProjectId: true,
        isPinned: () => false,
        loadedProjectSessions: [],
        owner,
        project,
        removedIds: new Set(),
        searching: false
      })

    expect(view().sessions.map(session => session.id)).toEqual(['old-1'])
    expect(view().count).toBe(1)

    // Deleted, then a tree refresh no longer lists it and prunes the tombstone: it stays gone.
    tombstoneSessions(['old-1'])
    $removedSessionIds.set(new Set())

    expect(view().sessions).toEqual([])
  })

  it('lists a filed chat whose first lookup failed once a retry reaches it', async () => {
    vi.useFakeTimers()
    const project = createPortalProject(owner, 'Notes', 'old-1')!.project
    getSession.mockRejectedValueOnce(new Error('fetch failed')).mockResolvedValue(row('old-1', 10))

    await fetchLocalPortalProjectSessions(owner, project.id)
    expect(viewIds(project)).toEqual([])

    await vi.advanceTimersByTimeAsync(30_000)
    await fetchLocalPortalProjectSessions(owner, project.id)

    expect(viewIds(project)).toEqual(['old-1'])
  })

  it('never counts an open unsent draft as a project chat', () => {
    const project = createPortalProject(owner, 'Notes', 'old-1')!.project
    const draft = { ...row('draft', 3000), provisional: true }
    const view = mergePortalProjectView({
      agentProjects: agentPortalProjectsFor($portalAgentProjects.get(), owner),
      allAgentSessionsById: new Map([
        [recent.id, recent],
        [draft.id, draft]
      ]),
      archivedIds: new Set(),
      backendEntry: undefined,
      backendSupportsProjectId: true,
      isPinned: () => false,
      loadedProjectSessions: [draft, recent],
      owner,
      project,
      removedIds: new Set(),
      searching: true
    })

    expect(view.sessions.map(session => session.id)).toEqual(['recent-1'])
    expect(view.count).toBe(1)
  })

  it('drops a read chat from its folder-backed project once it is detached', async () => {
    const project = createPortalProject(owner, 'Notes', 'old-1', '/work/notes')!.project
    getSession.mockResolvedValue(row('old-1', 10, '/work/notes'))

    await fetchLocalPortalProjectSessions(owner, project.id)
    expect(viewIds(project)).toEqual(['old-1'])

    moveSessionToPortalProject(owner, 'old-1', null, { detach: true })

    expect(viewIds(project)).toEqual([])
  })

  it('counts persisted older filed chats while collapsed without fetching, respecting exclusions, search, and filter', () => {
    mergeBackendPortalProjects(owner, [{ id: 'p_backend', name: 'Backend' }])
    const project = createPortalProject(owner, 'Local notes', 'loaded-1')!.project
    moveSessionToPortalProject(owner, 'older-alive-1', project.id)
    moveSessionToPortalProject(owner, 'older-alive-2', project.id)
    moveSessionToPortalProject(owner, 'older-removed', project.id)
    moveSessionToPortalProject(owner, 'older-archived', project.id)
    moveSessionToPortalProject(owner, 'older-pinned', project.id)
    moveSessionToPortalProject(owner, 'older-opt-moved', project.id)
    moveSessionToPortalProject(owner, 'loaded-reassigned', project.id)
    moveSessionToPortalProject(owner, 'lineage-root', project.id)

    const loadedRow = row('loaded-1', 3000)
    const compressedTip = {
      ...row('lineage-tip', 2500),
      _lineage_ids: ['lineage-root', 'lineage-tip'],
      _lineage_root_id: 'lineage-root'
    } as SessionInfo
    const reassignedRow = { ...row('loaded-reassigned', 2400), project_id: 'p_backend' } as SessionInfo
    const allById = new Map<string, SessionInfo>([
      [loadedRow.id, loadedRow],
      [compressedTip.id, compressedTip],
      [reassignedRow.id, reassignedRow]
    ])
    const agentProjects = agentPortalProjectsFor($portalAgentProjects.get(), owner)

    const collapsed = mergePortalProjectView({
      agentProjects,
      allAgentSessionsById: allById,
      archivedIds: new Set(['older-archived']),
      backendEntry: portalProjectSessionsEntry(project, owner, {}, $portalLocalProjectSessions.get()),
      backendSupportsProjectId: true,
      isPinned: id => id === 'older-pinned',
      loadedProjectSessions: [loadedRow, compressedTip],
      optimisticMap: { [portalOptimisticKey(owner, 'older-opt-moved')]: 'p_backend' },
      owner,
      project,
      removedIds: new Set(['older-removed']),
      searching: false
    })

    // loaded-1 + lineage-tip (deduped with lineage-root) + older-alive-1 + older-alive-2 = 4.
    // Excludes older-removed, older-archived, older-pinned, older-opt-moved, loaded-reassigned.
    expect(collapsed.count).toBe(4)
    expect(collapsed.sessions.map(s => s.id)).toEqual(['loaded-1', 'lineage-tip'])
    expect(getSession).not.toHaveBeenCalled()

    // While searching or status-filtering, only loaded matching rows are counted.
    const searching = mergePortalProjectView({
      agentProjects,
      allAgentSessionsById: allById,
      archivedIds: new Set(),
      backendEntry: portalProjectSessionsEntry(project, owner, {}, $portalLocalProjectSessions.get()),
      backendSupportsProjectId: true,
      isPinned: () => false,
      loadedProjectSessions: [loadedRow],
      owner,
      project,
      removedIds: new Set(),
      searching: true
    })
    expect(searching.count).toBe(1)

    const filtering = mergePortalProjectView({
      agentProjects,
      allAgentSessionsById: allById,
      archivedIds: new Set(),
      backendEntry: portalProjectSessionsEntry(project, owner, {}, $portalLocalProjectSessions.get()),
      backendSupportsProjectId: true,
      filtering: true,
      isPinned: () => false,
      loadedProjectSessions: [loadedRow],
      owner,
      project,
      removedIds: new Set(),
      searching: false
    })
    expect(filtering.count).toBe(1)
  })

  it('keeps persisted count and reports loading while expanding, then reconciles 404/archived/moved rows', async () => {
    mergeBackendPortalProjects(owner, [{ id: 'p_backend', name: 'Backend' }])
    const project = createPortalProject(owner, 'Notes', 'old-alive')!.project
    moveSessionToPortalProject(owner, 'old-gone', project.id)
    moveSessionToPortalProject(owner, 'old-archived', project.id)
    moveSessionToPortalProject(owner, 'old-moved', project.id)

    let release!: () => void
    const gate = new Promise<void>(resolve => {
      release = resolve
    })
    getSession.mockImplementation(async (id: string) => {
      await gate

      if (id === 'old-alive') {
        return row('old-alive', 100)
      }

      if (id === 'old-archived') {
        return { ...row('old-archived', 90), archived: true } as SessionInfo
      }

      if (id === 'old-moved') {
        return { ...row('old-moved', 80), project_id: 'p_backend' } as SessionInfo
      }

      throw new Error('404 Session not found')
    })

    const readView = () =>
      mergePortalProjectView({
        agentProjects: agentPortalProjectsFor($portalAgentProjects.get(), owner),
        allAgentSessionsById: new Map([[recent.id, recent]]),
        archivedIds: new Set(),
        backendEntry: portalProjectSessionsEntry(project, owner, {}, $portalLocalProjectSessions.get()),
        backendSupportsProjectId: true,
        isPinned: () => false,
        loadedProjectSessions: [],
        owner,
        project,
        removedIds: new Set(),
        searching: false
      })

    const fetching = fetchLocalPortalProjectSessions(owner, project.id)
    // While lookups are in flight: loading is true and count does not drop to 0.
    expect(readView().loading).toBe(true)
    expect(readView().count).toBe(4)

    release()
    await fetching

    // After lookups settle: only old-alive survives; old-gone (404) is pruned from sessionProject.
    expect(readView().loading).toBe(false)
    expect(readView().count).toBe(1)
    expect(readView().sessions.map(s => s.id)).toEqual(['old-alive'])
    expect(agentPortalProjectsFor($portalAgentProjects.get(), owner).sessionProject['old-gone']).toBeUndefined()
  })

  it('carries an older chat detached from a local-only project after reload instead of dropping it', async () => {
    const project = createPortalProject(owner, 'Notes', 'old-local')!.project
    getSession.mockResolvedValueOnce(row('old-local', 10))
    await fetchLocalPortalProjectSessions(owner, project.id)

    setSessionProjectMembershipRemote.mockResolvedValueOnce({ ok: true, project_id: '', revision: 2 })
    expect(await moveSessionToPortalProjectSynced(owner, 'old-local', null, { detach: true })).toBe(true)

    expect(visiblePortalCarriedRows($portalCarriedSessions.get())).toEqual([
      expect.objectContaining({ id: 'old-local', project_id: '' })
    ])
  })

  it('keeps an older detached chat reachable after reload via projects.tree and via by-id revalidation', async () => {
    // 1. After reload, an older detached chat in __no_project__.previewSessions survives syncPortalAgentProjects
    //    (excluding non-chat sources like acp/cron).
    const oldDetached = { ...row('old-det-1', 10), project_id: '', source: 'desktop' } as SessionInfo
    const acpRow = { ...row('acp-ignored', 9), project_id: '', source: 'acp' } as SessionInfo
    requestGatewayForAgent.mockImplementation(async (_conn: unknown, _profile: unknown, method: string) =>
      method === 'projects.tree'
        ? {
            projects: [
              {
                hasMore: false,
                id: '__no_project__',
                isNoProject: true,
                label: 'Home',
                previewSessions: [oldDetached, acpRow],
                repos: [],
                sessionCount: 2,
                sessionIds: ['old-det-1', 'acp-ignored'],
                shelfSessions: []
              }
            ]
          }
        : { projects: [] }
    )

    await syncPortalAgentProjects(owner)

    const previewRows = Object.values($portalNoProjectPreviewSessions.get()).flat()
    expect(previewRows.map(item => item.id)).toEqual(['old-det-1'])

    // 2. Detaching a deeper older chat (outside both $sessions and __no_project__ preview) persists its ID
    //    and revalidates cleanly after reload via getSession.
    const deepDetached = { ...row('old-det-deep', 5), project_id: 'p_backend' } as SessionInfo
    mergeBackendPortalProjects(owner, [{ id: 'p_backend', name: 'Backend' }])
    $portalProjectSessions.set({
      [portalProjectCacheKey(owner, 'p_backend')]: {
        failed: false,
        loading: false,
        sessionCount: 1,
        sessionIds: ['old-det-deep'],
        sessions: [deepDetached]
      }
    })
    setSessionProjectMembershipRemote.mockResolvedValueOnce({ ok: true, project_id: '', revision: 2 })
    expect(await moveSessionToPortalProjectSynced(owner, 'old-det-deep', null, { detach: true })).toBe(true)
    expect(persistedPortalDetachedIdsFor($portalDetachedSessionIds.get(), owner)).toEqual(['old-det-deep'])

    // Simulate reload: in-memory carried rows & hydration state are cleared, persisted detached IDs survive.
    $portalCarriedSessions.set({})
    resetDetachedPortalSessionHydration()
    getSession.mockResolvedValueOnce({
      ...row('old-det-deep', 5),
      project_id: '',
      title: 'Deep detached'
    } as SessionInfo)

    await fetchDetachedPortalSessions(owner)

    expect(getSession).toHaveBeenCalledWith('old-det-deep', { profile: 'default' })
    expect(visiblePortalCarriedRows($portalCarriedSessions.get())).toEqual([
      expect.objectContaining({ id: 'old-det-deep', project_id: '', title: 'Deep detached' })
    ])

    // 3. Revalidation drops chats that were deleted (404), archived, or re-filed on another device.
    $portalCarriedSessions.set({})
    $portalNoProjectPreviewSessions.set({})
    resetDetachedPortalSessionHydration()
    $portalDetachedSessionIds.set({
      '[null,"default"]': ['det-gone', 'det-archived', 'det-refiled']
    })
    getSession.mockImplementation(async (id: string) => {
      if (id === 'det-archived') {
        return { ...row(id, 4), archived: true, project_id: '' } as SessionInfo
      }

      if (id === 'det-refiled') {
        return { ...row(id, 3), project_id: 'p_backend' } as SessionInfo
      }

      throw new Error('404 Session not found')
    })

    await fetchDetachedPortalSessions(owner)

    expect(visiblePortalCarriedRows($portalCarriedSessions.get())).toEqual([])
    expect(persistedPortalDetachedIdsFor($portalDetachedSessionIds.get(), owner)).toEqual([])
  })

  it('rekeys and drops persisted detached IDs and local-only reads on profile rename/delete, ignoring late replies', async () => {
    const project = createPortalProject(owner, 'Notes', 'old-race')!.project
    let resolveLookup!: (value: SessionInfo) => void
    getSession.mockReturnValueOnce(
      new Promise<SessionInfo>(resolve => {
        resolveLookup = resolve
      })
    )

    const pending = fetchLocalPortalProjectSessions(owner, project.id)
    $portalDetachedSessionIds.set({ '[null,"default"]': ['old-det-moved'] })

    const renamed = { connectionId: null, profile: 'renamed' }
    rekeyPortalAgentProjects(owner, renamed)
    expect(persistedPortalDetachedIdsFor($portalDetachedSessionIds.get(), owner)).toEqual([])
    expect(persistedPortalDetachedIdsFor($portalDetachedSessionIds.get(), renamed)).toEqual(['old-det-moved'])

    resolveLookup(row('old-race', 10))
    await pending
    expect($portalLocalProjectSessions.get()[portalProjectCacheKey(owner, project.id)]).toBeUndefined()

    dropPortalAgentProjects(renamed)
    expect(persistedPortalDetachedIdsFor($portalDetachedSessionIds.get(), renamed)).toEqual([])
  })

  it('keeps a compressed chat filed under its lineage root visible in its local-only project after reload', async () => {
    const project = createPortalProject(owner, 'Lineage', 'root-1')!.project
    const compressedTip = {
      ...row('tip-2', 100),
      _lineage_ids: ['root-1', 'tip-2'],
      _lineage_root_id: 'root-1'
    } as SessionInfo
    getSession.mockResolvedValueOnce(compressedTip)

    await fetchLocalPortalProjectSessions(owner, project.id)

    expect(viewIds(project)).toEqual(['tip-2'])
  })

  it('hydrates legacy detached older chats without stamping project_id onto legacy rows', async () => {
    recordPortalBackendProjectSupport(owner, false)
    mergeBackendPortalProjects(owner, [{ id: 'p_legacy', name: 'Legacy', primary_path: '/repo' }])
    moveSessionToPortalProject(owner, 'legacy-det', null, { detach: true })
    $sessions.set([{ id: 'recent-legacy', message_count: 2, profile: 'default', started_at: 2000 } as SessionInfo])
    getSession.mockResolvedValueOnce({
      cwd: '/repo',
      id: 'legacy-det',
      message_count: 2,
      profile: 'default',
      started_at: 10,
      title: 'Legacy detached'
    } as SessionInfo)

    await fetchDetachedPortalSessions(owner)

    const carried = visiblePortalCarriedRows($portalCarriedSessions.get())
    expect(carried).toHaveLength(1)
    expect(carried[0].id).toBe('legacy-det')
    expect(Object.hasOwn(carried[0], 'project_id')).toBe(false)
  })

  it('patches and removes carried sessions created via carryPortalSession on live deltas', () => {
    const carriedRow = { ...row('old-carried', 10), project_id: '', title: 'Original title' } as SessionInfo
    const otherOwner = { connectionId: null, profile: 'other' }
    const otherRow = {
      ...row('old-carried', 10),
      profile: 'other',
      project_id: '',
      title: 'Other profile copy'
    } as SessionInfo

    carryPortalSession(owner, 'old-carried', '', { hydrated: carriedRow, loaded: false })
    carryPortalSession(otherOwner, 'old-carried', '', { hydrated: otherRow, loaded: false })

    // Live rename delta updates only the matching owner's carried row.
    const renamed = patchPortalProjectSessionRow(owner, { ...carriedRow, title: 'Renamed title' })
    expect(renamed.matched).toBe(true)
    expect(visiblePortalCarriedRows($portalCarriedSessions.get()).find(item => item.profile === 'default')?.title).toBe(
      'Renamed title'
    )
    expect(visiblePortalCarriedRows($portalCarriedSessions.get()).find(item => item.profile === 'other')?.title).toBe(
      'Other profile copy'
    )

    // Live archive delta removes the carried row and forgets its persisted detached ID.
    const archived = patchPortalProjectSessionRow(owner, { ...carriedRow, archived: true })
    expect(archived.matched).toBe(true)
    expect(visiblePortalCarriedRows($portalCarriedSessions.get()).filter(item => item.profile === 'default')).toEqual(
      []
    )
    expect(persistedPortalDetachedIdsFor($portalDetachedSessionIds.get(), owner)).toEqual([])

    // Live deletion delta removes a carried row created via carryPortalSession (and forgets detached ID).
    const deleteTarget = { ...row('old-deleted', 8), project_id: '', title: 'Soon deleted' } as SessionInfo
    carryPortalSession(owner, 'old-deleted', '', { hydrated: deleteTarget, loaded: false })
    expect(removePortalProjectSessionRow(owner, 'old-deleted')).toBe(true)
    expect(visiblePortalCarriedRows($portalCarriedSessions.get()).filter(item => item.profile === 'default')).toEqual(
      []
    )
    expect(persistedPortalDetachedIdsFor($portalDetachedSessionIds.get(), owner)).toEqual([])
  })

  it('persists detached ID even when the chat is currently loaded in $sessions (after Load more)', () => {
    const loadedOld = { ...row('loaded-older', 5), project_id: '' } as SessionInfo
    $sessions.set([loadedOld])

    carryPortalSession(owner, 'loaded-older', '', { hydrated: loadedOld, loaded: true })

    expect(visiblePortalCarriedRows($portalCarriedSessions.get())).toEqual([])
    expect(persistedPortalDetachedIdsFor($portalDetachedSessionIds.get(), owner)).toEqual(['loaded-older'])
  })

  it('revalidates a persisted detached chat when a live tree refresh pushes it out of __no_project__ preview', async () => {
    vi.useFakeTimers()
    const detached = {
      ...row('det-evicted', 10),
      project_id: '',
      source: 'desktop',
      title: 'Evicted detach'
    } as SessionInfo
    const newerLoose = {
      ...row('loose-new', 200),
      project_id: '',
      source: 'desktop',
      title: 'Newer loose'
    } as SessionInfo
    $portalDetachedSessionIds.set({ '[null,"default"]': ['det-evicted'] })

    let treeCall = 0
    requestGatewayForAgent.mockImplementation(async (_conn: unknown, _profile: unknown, method: string) => {
      if (method !== 'projects.tree') {
        return { projects: [] }
      }
      treeCall += 1
      return {
        projects: [
          {
            hasMore: true,
            id: '__no_project__',
            isNoProject: true,
            label: 'Home',
            previewSessions: treeCall === 1 ? [detached] : [newerLoose],
            repos: [],
            sessionCount: 30,
            sessionIds: treeCall === 1 ? ['det-evicted'] : ['loose-new'],
            shelfSessions: []
          }
        ]
      }
    })
    getSession.mockResolvedValue(detached)

    const agent = {
      connectionId: null,
      id: 'default',
      key: '[null,"default"]',
      label: 'Hermes',
      profile: 'default'
    } as Parameters<typeof useSyncPortalBackendProjects>[1][number]

    const { unmount } = renderHook(() => useSyncPortalBackendProjects('open', [agent], new Map(), null, 'default'))

    // Initial boot sync: det-evicted is in __no_project__.previewSessions, so no by-id lookup yet.
    await act(async () => {
      await vi.runAllTicks()
      await Promise.resolve()
    })
    expect(getSession).not.toHaveBeenCalled()

    // Live session notice triggers tree refresh that evicts det-evicted past page 1 -> must revalidate by-id.
    act(() => {
      notifySessionsChanged({ connectionId: null, profile: 'default', treeChanged: true })
    })
    await act(async () => {
      await vi.advanceTimersByTimeAsync(1_000)
      await Promise.resolve()
    })

    expect(getSession).toHaveBeenCalledWith('det-evicted', { profile: 'default' })
    expect(visiblePortalCarriedRows($portalCarriedSessions.get()).map(item => item.id)).toContain('det-evicted')
    unmount()
  })

  it('caps combined persisted and legacy detached lookups per owner at 50', async () => {
    recordPortalBackendProjectSupport(owner, false)
    mergeBackendPortalProjects(owner, [{ id: 'p_legacy', name: 'Legacy', primary_path: '/repo' }])
    const sessionProject: Record<string, string> = {}
    for (let i = 0; i < 80; i += 1) {
      sessionProject[`legacy-det-${i}`] = ''
    }
    $portalAgentProjects.set({
      '[null,"default"]': {
        projects: [{ createdAt: 1, id: 'p_legacy', name: 'Legacy', backend: true }],
        sessionProject
      }
    })
    getSession.mockImplementation(async (id: string) => row(id, 10))

    await fetchDetachedPortalSessions(owner)

    expect(getSession).toHaveBeenCalledTimes(50)
  })

  it('excludes already-loaded legacy detached IDs before applying the 50-lookup cap', async () => {
    recordPortalBackendProjectSupport(owner, false)
    mergeBackendPortalProjects(owner, [{ id: 'p_legacy', name: 'Legacy', primary_path: '/repo' }])
    const loadedRows: SessionInfo[] = []
    const sessionProject: Record<string, string> = {}

    const legacyRow = (id: string, startedAt: number): SessionInfo =>
      ({ id, message_count: 2, profile: 'default', started_at: startedAt, title: id }) as SessionInfo

    for (let i = 0; i < 50; i += 1) {
      const id = `legacy-loaded-${i}`
      sessionProject[id] = ''
      loadedRows.push(legacyRow(id, 1000 + i))
    }

    sessionProject['legacy-unloaded-51'] = ''
    $sessions.set(loadedRows)
    $portalAgentProjects.set({
      '[null,"default"]': {
        projects: [{ backend: true, createdAt: 1, id: 'p_legacy', name: 'Legacy' }],
        sessionProject
      }
    })
    getSession.mockResolvedValueOnce(legacyRow('legacy-unloaded-51', 5))

    await fetchDetachedPortalSessions(owner)

    expect(getSession).toHaveBeenCalledTimes(1)
    expect(getSession).toHaveBeenCalledWith('legacy-unloaded-51', { profile: 'default' })
    expect(visiblePortalCarriedRows($portalCarriedSessions.get()).map(item => item.id)).toEqual(['legacy-unloaded-51'])
  })

  it('revalidates evicted persisted detached chats on direct syncPortalAgentProjects calls', async () => {
    const detached = {
      ...row('det-direct-evict', 10),
      project_id: '',
      source: 'desktop',
      title: 'Direct evicted'
    } as SessionInfo
    const newerLoose = {
      ...row('loose-newer', 200),
      project_id: '',
      source: 'desktop',
      title: 'Newer loose'
    } as SessionInfo
    $portalDetachedSessionIds.set({ '[null,"default"]': ['det-direct-evict'] })

    let treeCall = 0
    requestGatewayForAgent.mockImplementation(async (_conn: unknown, _profile: unknown, method: string) => {
      if (method !== 'projects.tree') {
        return { projects: [] }
      }
      treeCall += 1
      return {
        projects: [
          {
            hasMore: true,
            id: '__no_project__',
            isNoProject: true,
            label: 'Home',
            previewSessions: treeCall === 1 ? [detached] : [newerLoose],
            repos: [],
            sessionCount: 30,
            sessionIds: treeCall === 1 ? ['det-direct-evict'] : ['loose-newer'],
            shelfSessions: []
          }
        ]
      }
    })
    getSession.mockResolvedValueOnce(detached)

    await syncPortalAgentProjects(owner)
    expect(getSession).not.toHaveBeenCalled()

    await syncPortalAgentProjects(owner)
    await Promise.resolve()

    expect(getSession).toHaveBeenCalledWith('det-direct-evict', { profile: 'default' })
    expect(visiblePortalCarriedRows($portalCarriedSessions.get()).map(item => item.id)).toContain('det-direct-evict')
  })

  it('bounds a boot sidebar sync with 80 legacy detaches to a single 50-lookup pass', async () => {
    $sessions.set([])
    recordPortalBackendProjectSupport(owner, false)
    const sessionProject: Record<string, string> = {}
    const legacyRow = (id: string): SessionInfo =>
      ({ id, message_count: 2, profile: 'default', started_at: 10, title: id }) as SessionInfo

    for (let i = 0; i < 80; i += 1) {
      sessionProject[`boot-legacy-${i}`] = ''
    }

    $portalAgentProjects.set({
      '[null,"default"]': {
        projects: [{ backend: true, createdAt: 1, id: 'p_legacy', name: 'Legacy' }],
        sessionProject
      }
    })
    requestGatewayForAgent.mockImplementation(async (_conn: unknown, _profile: unknown, method: string) => {
      if (method === 'projects.tree') {
        return { projects: [] }
      }

      throw new Error('unsupported')
    })
    getSession.mockImplementation(async (id: string) => legacyRow(id))

    const agent = {
      connectionId: null,
      id: 'default',
      key: '[null,"default"]',
      label: 'Hermes',
      profile: 'default'
    } as Parameters<typeof useSyncPortalBackendProjects>[1][number]

    const { unmount } = renderHook(() => useSyncPortalBackendProjects('open', [agent], new Map(), null, 'default'))

    await act(async () => {
      await new Promise(resolve => setTimeout(resolve, 10))
    })

    expect(getSession).toHaveBeenCalledTimes(50)
    unmount()
  })

  it('preserves explicit local connection ownership on hydrated detached rows when a remote connection is active', async () => {
    const localOwner = { connectionId: 'local', profile: 'default' }
    $portalDetachedSessionIds.set({ '[null,"default"]': ['det-local-explicit'] })
    getSession.mockResolvedValueOnce({
      id: 'det-local-explicit',
      message_count: 2,
      profile: 'default',
      project_id: '',
      started_at: 20,
      title: 'Explicit local detach'
    } as SessionInfo)

    await fetchDetachedPortalSessions(localOwner)

    expect(
      sidebarPortalCarriedRows($portalCarriedSessions.get(), 'remote-a')
        .filter(item => (item.connection_id ?? null) === 'local')
        .map(item => item.id)
    ).toEqual(['det-local-explicit'])
  })

  it('does not let another profile archived row or non-archived pin suppress detached revalidation', async () => {
    $portalDetachedSessionIds.set({ '[null,"default"]': ['shared-id'] })
    $archivedSessions.set([
      { ...row('shared-id', 10), archived: true, profile: 'other-profile' } as SessionInfo,
      { ...row('shared-id', 10), archived: false, pinned: true, profile: 'default' } as SessionInfo
    ])
    getSession.mockResolvedValueOnce({ ...row('shared-id', 10), project_id: '', title: 'Still active' } as SessionInfo)

    await fetchDetachedPortalSessions(owner)

    expect(getSession).toHaveBeenCalledWith('shared-id', { profile: 'default' })
    expect(visiblePortalCarriedRows($portalCarriedSessions.get()).map(item => item.id)).toEqual(['shared-id'])
  })

  it('rechecks for newly filed older chats added while an expanded local-only fetch is in flight', async () => {
    const project = createPortalProject(owner, 'Notes', 'old-1')!.project
    let resolveFirst!: (value: SessionInfo) => void
    getSession.mockImplementation((id: string) => {
      if (id === 'old-1') {
        return new Promise<SessionInfo>(resolve => {
          resolveFirst = resolve
        })
      }
      return Promise.resolve(row(id, 50))
    })

    const first = fetchLocalPortalProjectSessions(owner, project.id)
    moveSessionToPortalProject(owner, 'old-2', project.id)
    const second = fetchLocalPortalProjectSessions(owner, project.id)

    resolveFirst(row('old-1', 100))
    await Promise.all([first, second])

    expect(viewIds(project)).toEqual(['old-1', 'old-2'])
  })
})
