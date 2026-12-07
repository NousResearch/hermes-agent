// @vitest-environment jsdom
import { atom } from 'nanostores'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { filterPortalSessions } from '@/app/chat/sidebar/portal/portal-session-filter'
import { sessionOwnerKey, sessionRowKey } from '@/app/chat/sidebar/simplified-session-identity'
import { mergeSidebarCandidateRows } from '@/app/chat/sidebar/use-agent-sidebar'
import type { DesktopConnectionsRegistry } from '@/global'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $pinnedSessionIds } from '@/store/layout'
import { $portalNoProjectPreviewSessions } from '@/store/portal-projects-carried'
import { $connection, $sessions } from '@/store/session'
import { $removedSessionIds, tombstoneSessions } from '@/store/session-removal'
import type { SessionInfo } from '@/types/hermes'

const gatewayMock = vi.hoisted(() => ({
  activeGateway: vi.fn(),
  activeGatewayConnectionId: vi.fn<() => null | string>(() => 'local'),
  ensureActiveGatewayOpen: vi.fn(),
  gatewayRouteState: vi.fn<() => { gateway: { projectSessionsPaging?: boolean; waitForCapabilities?: () => Promise<void> } | null; open: boolean }>(() => ({
    gateway: null,
    open: false
  })),
  isActivePrimary: vi.fn(() => true),
  requestGatewayForAgent: vi.fn()
}))

vi.mock('@/store/gateway', () => ({
  $gateway: atom({}),
  activeGateway: gatewayMock.activeGateway,
  activeGatewayConnectionId: gatewayMock.activeGatewayConnectionId,
  ensureActiveGatewayOpen: gatewayMock.ensureActiveGatewayOpen,
  gatewayRouteState: gatewayMock.gatewayRouteState,
  isActivePrimary: gatewayMock.isActivePrimary,
  requestGatewayForAgent: gatewayMock.requestGatewayForAgent
}))

vi.mock('@/store/profile', async importOriginal => {
  const actual = await importOriginal<Record<string, unknown>>()
  return {
    ...actual,
    $activeGatewayProfile: atom('default'),
    $profileScope: atom('default')
  }
})

import { agentSidebarKey } from '@/store/agent-sidebar-preferences'
import { isDeltaTargetCurrent, nextDeltaFenceTick, resetDeltaRefreshWatermarks } from '@/store/delta-refresh-watermarks'
import { patchPortalProjectSessionRow } from '@/store/portal-project-delta'
import {
  $portalAgentProjects,
  $portalNonExplicitShelfSessions,
  $portalProjectSessions,
  appendPortalProjectSessionsPage,
  applyBackendProjectTreeCounts,
  dropPortalAgentProjects,
  mergePortalProjectView,
  type PortalProject,
  portalProjectCacheKey,
  rekeyPortalAgentProjects,
  setPortalNonExplicitShelfSessions,
  setPortalProjectSessionsLoaded
} from '@/store/portal-projects'
import {
  fetchPortalProjectSessions,
  loadMorePortalProjectSessions,
  syncPortalAgentProjects
} from '@/store/portal-projects-sync'

function makeSession(id: string, lastActive: number, overrides: Partial<SessionInfo> = {}): SessionInfo {
  return {
    cwd: '/repo',
    ended_at: null,
    id,
    input_tokens: 0,
    is_active: false,
    last_active: lastActive,
    message_count: 2,
    model: 'test-model',
    output_tokens: 0,
    preview: `preview ${id}`,
    project_id: 'p_big',
    source: 'desktop',
    started_at: lastActive,
    title: `Chat ${id}`,
    tool_call_count: 0,
    ...overrides
  }
}

function makeRegistry(ids: string[]): DesktopConnectionsRegistry {
  return {
    connections: ids.map(id => ({
      id,
      kind: id === 'local' ? 'local' : 'remote',
      label: id === 'local' ? 'This device' : id
    })),
    primary: ids[0] ?? 'local'
  } as unknown as DesktopConnectionsRegistry
}

function deferred<T>() {
  let resolve!: (value: T) => void
  let reject!: (reason?: unknown) => void
  const promise = new Promise<T>((res, rej) => {
    resolve = res
    reject = rej
  })
  return { promise, reject, resolve }
}

describe('store/portal-projects S4 paged sync, shelf, filter, and lifecycle', () => {
  const owner = { connectionId: 'local', profile: 'default' }
  const project: PortalProject = {
    archived: false,
    backend: true,
    createdAt: 1,
    id: 'p_big',
    name: 'Big',
    path: '/repo'
  }

  /** A 26-chat project paged to the end: page 1 is s-26..s-2, the tail row is s-01, no cursor left. */
  function seedFullyPagedProject(projectId: string) {
    const page1 = Array.from({ length: 25 }, (_, i) => makeSession(`s-${26 - i}`, 1_700_000_000 + (26 - i) * 10))
    const lastRow = makeSession('s-01', 1_700_000_010)

    applyBackendProjectTreeCounts(owner, [
      {
        hasMore: true,
        id: projectId,
        nextCursor: 'cur-1',
        previewSessions: page1,
        sessionCount: 26,
        sessionIds: page1.map(r => r.id),
        shelfSessions: []
      } as never
    ])
    appendPortalProjectSessionsPage(owner, projectId, [lastRow], {
      hasMore: false,
      nextCursor: null,
      sessionCount: 26,
      sessionIds: [lastRow.id]
    })

    return { key: portalProjectCacheKey(owner, projectId), lastRow, page1 }
  }

  beforeEach(() => {
    vi.clearAllMocks()
    gatewayMock.activeGatewayConnectionId.mockReturnValue('local')
    gatewayMock.gatewayRouteState.mockReturnValue({
      gateway: { projectSessionsPaging: true, waitForCapabilities: async () => undefined },
      open: true
    })
    $connectionsRegistry.set(null)
    $connection.set({ mode: 'local' } as never)
    $pinnedSessionIds.set([])
    $sessions.set([])
    $removedSessionIds.set(new Set())
    resetDeltaRefreshWatermarks()
    $portalNoProjectPreviewSessions.set({})
    $portalNonExplicitShelfSessions.set({})
    $portalProjectSessions.set({})
    $portalAgentProjects.set({
      [agentSidebarKey(owner)]: { projects: [project], sessionProject: {} }
    })
  })

  afterEach(() => {
    $connectionsRegistry.set(null)
    $connection.set(null)
  })

  it('keeps exact total count (80) on an expanded paged project with 25 loaded rows and surfaces running shelf items when filtering', () => {
    const page1 = Array.from({ length: 25 }, (_, i) => makeSession(`s-${80 - i}`, 1_700_000_000 + (80 - i) * 10))
    const runningOld = makeSession('s-05', 1_700_000_050, { is_active: true })
    const pinnedOld = makeSession('s-02', 1_700_000_020)

    applyBackendProjectTreeCounts(owner, [
      {
        hasMore: true,
        id: 'p_big',
        nextCursor: 'cur-1',
        previewSessions: page1,
        sessionCount: 80,
        sessionIds: [...page1.map(s => s.id), runningOld.id, pinnedOld.id],
        shelfSessions: [runningOld, pinnedOld]
      } as never
    ])

    const cacheKey = portalProjectCacheKey(owner, 'p_big')
    const entry = $portalProjectSessions.get()[cacheKey]
    expect(entry?.sessions?.length).toBe(25)

    const view = mergePortalProjectView({
      agentProjects: $portalAgentProjects.get()[agentSidebarKey(owner)],
      allAgentSessionsById: new Map(),
      archivedIds: new Set(),
      backendEntry: entry,
      backendOwnerMap: new Map(),
      backendSupportsProjectId: true,
      filtering: false,
      isPinned: id => id === pinnedOld.id,
      loadedProjectSessions: [],
      optimisticMap: {},
      owner,
      project,
      removedIds: new Set(),
      searching: false
    })

    // 80 total minus 1 pinned chat = 79 unpinned project chats (NEVER collapses to 25!).
    expect(view.count).toBe(79)
    expect(view.sessions.some(s => s.id === runningOld.id)).toBe(true)
    expect(view.sessions.some(s => s.id === pinnedOld.id)).toBe(false)

    // Filtering for running chats finds the running chat from shelfSessions even though it was #76!
    const filtered = mergePortalProjectView({
      agentProjects: $portalAgentProjects.get()[agentSidebarKey(owner)],
      allAgentSessionsById: new Map(),
      archivedIds: new Set(),
      backendEntry: entry,
      backendOwnerMap: new Map(),
      backendSupportsProjectId: true,
      filtering: true,
      filterSession: row => Boolean(row.is_active),
      isPinned: id => id === pinnedOld.id,
      loadedProjectSessions: [],
      optimisticMap: {},
      owner,
      project,
      removedIds: new Set(),
      searching: false
    })
    expect(filtered.count).toBe(1)
    expect(filtered.sessions.map(s => s.id)).toEqual([runningOld.id])

    // Legacy setPortalProjectSessionsLoaded (no hasMore) still uses exact loaded length.
    setPortalProjectSessionsLoaded(owner, 'p_big', page1, page1.map(s => s.id), 25)
    const legacyView = mergePortalProjectView({
      agentProjects: $portalAgentProjects.get()[agentSidebarKey(owner)],
      allAgentSessionsById: new Map(),
      archivedIds: new Set(),
      backendEntry: $portalProjectSessions.get()[cacheKey],
      backendOwnerMap: new Map(),
      backendSupportsProjectId: true,
      filtering: false,
      isPinned: () => false,
      loadedProjectSessions: [],
      optimisticMap: {},
      owner,
      project,
      removedIds: new Set(),
      searching: false
    })
    expect(legacyView.count).toBe(25)
  })

  describe('first chat list of an agent', () => {
    const paging = { gateway: { projectSessionsPaging: true, waitForCapabilities: async () => undefined }, open: true }
    const chats = (count: number) => Array.from({ length: count }, (_, i) => makeSession(`c-${i}`, 1_700_000_000 - i, { project_id: undefined }))
    const shown = () => $portalNoProjectPreviewSessions.get()[agentSidebarKey(owner)]?.length

    const newerThanList = (tick: number) => isDeltaTargetCurrent('portalProjects', owner, tick, { projectId: '__no_project__' })
    let duringPreview = 0

    const serve = (options: { found: boolean; page?: () => unknown; pages?: boolean; preview?: () => unknown }) => {
      const trees: unknown[] = []
      gatewayMock.gatewayRouteState.mockReturnValue({ gateway: null, open: false })
      gatewayMock.requestGatewayForAgent.mockImplementation(
        async (_conn: unknown, _prof: unknown, method: string, params: Record<string, unknown>) => {
          if (method !== 'projects.tree') {
            return { projects: [] }
          }
          trees.push(params)
          if (!params.per_project_limit) {
            duringPreview = nextDeltaFenceTick()
          }
          if (options.found) {
            const unpaged = { gateway: { projectSessionsPaging: false }, open: true }
            gatewayMock.gatewayRouteState.mockReturnValue(options.pages === false ? unpaged : paging)
          }
          return params.per_project_limit
            ? (options.page?.() ?? { projects: [{ id: '__no_project__', isNoProject: true, previewSessions: chats(25) }] })
            : (options.preview?.() ?? { projects: [{ id: '__no_project__', isNoProject: true, previewSessions: chats(3) }] })
        }
      )
      return trees
    }

    it('is asked for again in full when only the first requests found its gateway', async () => {
      const trees = serve({ found: true })
      await syncPortalAgentProjects(owner)
      expect(trees).toEqual([{ preview_limit: 3, profile: 'default' }, { per_project_limit: 25, profile: 'default' }])
      expect(shown()).toBe(25)
      expect(newerThanList(duringPreview)).toBe(false)
    })

    it('is asked for in full also when the preview request failed', async () => {
      serve({
        found: true,
        preview: () => {
          throw new Error('timed out')
        }
      })
      await syncPortalAgentProjects(owner)
      expect(shown()).toBe(25)
    })

    it('is asked for once when its gateway was already known, after that gateway said what it supports', async () => {
      const trees = serve({ found: true })
      const answer = deferred<undefined>()
      const gateway = { projectSessionsPaging: false, waitForCapabilities: () => answer.promise }
      gatewayMock.gatewayRouteState.mockReturnValue({ gateway, open: true })
      const synced = syncPortalAgentProjects(owner)
      await new Promise(resolve => setTimeout(resolve))
      expect(trees).toEqual([])
      const duringWait = nextDeltaFenceTick()
      gateway.projectSessionsPaging = true
      answer.resolve(undefined)
      await synced
      expect(trees).toEqual([{ per_project_limit: 25, profile: 'default' }])
      expect(shown()).toBe(25)
      expect(newerThanList(duringWait)).toBe(false)
    })

    it.each([
      ['can load the rest when the unpaged list ended short', 30, true],
      ['has nothing left to load when the unpaged list was whole', 40, false]
    ])('is asked for again for an open project too, which then %s', async (_label, unpaged, hasMore) => {
      const rows = chats(40).map(row => ({ ...row, project_id: 'p_open' }))
      const listed = (count: number) => ({ repos: [{ groups: [{ id: 'g', sessions: rows.slice(0, count) }], id: 'r' }] })
      const sent: unknown[] = []
      gatewayMock.gatewayRouteState.mockReturnValue({ gateway: null, open: false })
      gatewayMock.requestGatewayForAgent.mockImplementation(
        async (_conn: unknown, _prof: unknown, _method: string, params: Record<string, unknown>) => {
          sent.push(params.limit)
          duringPreview = params.limit ? duringPreview : nextDeltaFenceTick()
          gatewayMock.gatewayRouteState.mockReturnValue(paging)
          const answer = params.limit
            ? { ...listed(25), hasMore: true, nextCursor: 'c1', sessionCount: 40 }
            : { ...listed(unpaged), sessionCount: unpaged }
          return { project: { id: 'p_open', label: 'Open', ...answer } }
        }
      )
      await fetchPortalProjectSessions(owner, 'p_open')
      expect(sent).toEqual([undefined, 25])
      const entry = $portalProjectSessions.get()[portalProjectCacheKey(owner, 'p_open')]
      expect(entry).toMatchObject({ hasMore, nextCursor: hasMore ? 'c1' : null, sessionCount: 40 })
      expect(entry?.sessions).toHaveLength(unpaged)
      expect(isDeltaTargetCurrent('portalProjects', owner, duringPreview, { projectId: 'p_open' })).toBe(false)
    })

    it('is not asked for again when the gateway was removed meanwhile', async () => {
      const homelab = { connectionId: 'homelab', profile: 'default' }
      const methods: string[] = []
      $connectionsRegistry.set(makeRegistry(['local', 'homelab']))
      gatewayMock.gatewayRouteState.mockReturnValue({ gateway: null, open: false })
      gatewayMock.requestGatewayForAgent.mockImplementation(async (_conn: unknown, _prof: unknown, method: string) => {
        methods.push(method)
        if (method === 'projects.tree') {
          gatewayMock.gatewayRouteState.mockReturnValue(paging)
          $connectionsRegistry.set(makeRegistry(['local']))
        }
        return { projects: [] }
      })
      await syncPortalAgentProjects(homelab)
      expect(methods).toEqual(['projects.list', 'projects.tree'])
    })

    it('stays the preview when that second request fails', async () => {
      serve({
        found: true,
        page: () => {
          throw new Error('timed out')
        }
      })
      await syncPortalAgentProjects(owner)
      expect(shown()).toBe(3)
      expect(newerThanList(duringPreview)).toBe(true)
    })

    it.each([
      ['the connection was only opened for these requests', { found: false }],
      ['the gateway cannot page chats', { found: true, pages: false }]
    ])('stays the preview when %s', async (_case, options) => {
      const trees = serve(options)
      await syncPortalAgentProjects(owner)
      expect(trees).toHaveLength(1)
      expect(shown()).toBe(3)
    })

    it('is requested together with the project list, so both share one connection', async () => {
      const list = deferred<unknown>()
      const methods: string[] = []
      gatewayMock.gatewayRouteState.mockReturnValue({ gateway: null, open: false })
      gatewayMock.requestGatewayForAgent.mockImplementation((_conn: unknown, _prof: unknown, method: string) => {
        methods.push(method)
        return method === 'projects.list' ? list.promise : Promise.resolve({ projects: [] })
      })
      const synced = syncPortalAgentProjects(owner)
      await vi.waitFor(() => expect(methods).toEqual(['projects.list', 'projects.tree']))
      list.resolve({ projects: [] })
      await synced
    })
  })

  it('syncPortalAgentProjects + loadMorePortalProjectSessions walks pages without duplicates even when a new chat arrives mid-scroll', async () => {
    $pinnedSessionIds.set(['pin-portal-old'])

    const page1 = Array.from({ length: 25 }, (_, idx) => makeSession(`s-${60 - idx}`, 1_700_000_000 + (60 - idx) * 10))
    const page2 = Array.from({ length: 25 }, (_, idx) => makeSession(`s-${35 - idx}`, 1_700_000_000 + (35 - idx) * 10))

    gatewayMock.requestGatewayForAgent.mockImplementation(
      async (_conn: unknown, _prof: unknown, method: string, params: Record<string, unknown>) => {
        if (method === 'projects.list') {
          return { projects: [{ archived: false, created_at: 1, folders: [{ path: '/repo' }], id: 'p_big', name: 'Big' }] }
        }
        if (method === 'projects.tree') {
          expect(params).toMatchObject({
            per_project_limit: 25,
            pinned_ids: ['pin-portal-old'],
            profile: 'default'
          })
          return {
            projects: [
              {
                hasMore: true,
                id: 'p_big',
                isAuto: false,
                label: 'Big',
                nextCursor: 'cur-1',
                path: '/repo',
                previewSessions: page1,
                repos: [],
                sessionCount: 60,
                sessionIds: page1.map(r => r.id),
                shelfSessions: []
              }
            ]
          }
        }
        if (method === 'projects.project_sessions') {
          expect(params).toEqual({ cursor: 'cur-1', limit: 25, profile: 'default', project_id: 'p_big' })
          return {
            project: {
              hasMore: true,
              id: 'p_big',
              isAuto: false,
              label: 'Big',
              nextCursor: 'cur-2',
              path: '/repo',
              repos: [
                {
                  groups: [{ id: '/repo::branch::main', isMain: true, label: 'main', path: '/repo', sessions: page2 }],
                  id: '/repo',
                  label: 'repo',
                  path: '/repo',
                  sessionCount: 61
                }
              ],
              sessionCount: 61,
              sessionIds: page2.map(r => r.id),
              shelfSessions: []
            }
          }
        }
        return {}
      }
    )

    await syncPortalAgentProjects(owner)
    const cacheKey = portalProjectCacheKey(owner, 'p_big')
    const afterTree = $portalProjectSessions.get()[cacheKey]
    expect(afterTree?.sessions?.length).toBe(25)
    expect(afterTree?.sessionCount).toBe(60)
    expect(afterTree?.hasMore).toBe(true)

    await loadMorePortalProjectSessions(owner, 'p_big')
    const afterMore = $portalProjectSessions.get()[cacheKey]
    expect(afterMore?.sessions?.length).toBe(50)
    expect(new Set(afterMore?.sessions?.map(r => r.id)).size).toBe(50)
    expect(afterMore?.nextCursor).toBe('cur-2')
    expect(afterMore?.sessionCount).toBe(61)
  })

  it('clips older $sessions rows behind the 25-row page tail in Portal view without double-counting', () => {
    const clipProject: PortalProject = { backend: true, createdAt: 1, id: 'p_clip', name: 'Clip', path: '/repo' }
    $portalAgentProjects.set({ [agentSidebarKey(owner)]: { projects: [clipProject], sessionProject: {} } })

    const page1 = Array.from({ length: 25 }, (_, i) =>
      makeSession(`s-${85 - i}`, 1_700_000_000 + (85 - i) * 10, { project_id: 'p_clip' })
    )
    const olderFromFlatList = Array.from({ length: 25 }, (_, i) =>
      makeSession(`s-${60 - i}`, 1_700_000_000 + (60 - i) * 10, { project_id: 'p_clip' })
    )
    const brandNew = makeSession('s-86', 1_700_000_000 + 860, { project_id: 'p_clip' })
    const runningOld = makeSession('s-05', 1_700_000_050, { is_active: true, project_id: 'p_clip' })

    applyBackendProjectTreeCounts(owner, [
      {
        hasMore: true,
        id: 'p_clip',
        nextCursor: 'cur-1',
        previewSessions: page1,
        sessionCount: 85,
        sessionIds: [...page1.map(s => s.id), runningOld.id],
        shelfSessions: [runningOld]
      } as never
    ])

    const cacheKey = portalProjectCacheKey(owner, 'p_clip')
    const flat50 = [brandNew, ...page1, ...olderFromFlatList]
    const portalView = mergePortalProjectView({
      agentProjects: $portalAgentProjects.get()[agentSidebarKey(owner)],
      allAgentSessionsById: new Map(flat50.map(row => [row.id, row])),
      archivedIds: new Set(),
      backendEntry: $portalProjectSessions.get()[cacheKey],
      backendOwnerMap: new Map(),
      backendSupportsProjectId: true,
      isPinned: () => false,
      loadedProjectSessions: flat50,
      optimisticMap: {},
      owner,
      project: clipProject,
      removedIds: new Set(),
      searching: false
    })

    expect(portalView.sessions.map(s => s.id)).toContain('s-86')
    expect(portalView.sessions.map(s => s.id)).toContain('s-61')
    expect(portalView.sessions.map(s => s.id)).toContain('s-05')
    expect(portalView.sessions.map(s => s.id)).not.toContain('s-60')
    expect(portalView.sessions).toHaveLength(27)
    expect(portalView.count).toBe(86)
  })

  it('drops removed older-page chats across tree refreshes even after tombstones clear, and drops stale tails on external shrinkage', () => {
    const page1 = Array.from({ length: 25 }, (_, i) => makeSession(`s-${60 - i}`, 1_700_000_000 + (60 - i) * 10))
    const page2 = Array.from({ length: 25 }, (_, i) => makeSession(`s-${35 - i}`, 1_700_000_000 + (35 - i) * 10))

    applyBackendProjectTreeCounts(owner, [
      {
        hasMore: true,
        id: 'p_del',
        nextCursor: 'cur-1',
        previewSessions: page1,
        sessionCount: 60,
        sessionIds: page1.map(r => r.id),
        shelfSessions: []
      } as never
    ])
    appendPortalProjectSessionsPage(owner, 'p_del', page2, {
      hasMore: true,
      nextCursor: 'cur-2',
      sessionCount: 60,
      sessionIds: page2.map(r => r.id)
    })

    tombstoneSessions(['s-20'])
    $removedSessionIds.set(new Set())

    applyBackendProjectTreeCounts(owner, [
      {
        hasMore: true,
        id: 'p_del',
        nextCursor: 'cur-1b',
        previewSessions: page1,
        sessionCount: 59,
        sessionIds: page1.map(r => r.id),
        shelfSessions: []
      } as never
    ])

    const key = portalProjectCacheKey(owner, 'p_del')
    const afterLocalDelete = $portalProjectSessions.get()[key]
    expect(afterLocalDelete?.sessions?.map(r => r.id)).not.toContain('s-20')
    expect(afterLocalDelete?.sessions).toHaveLength(49)
    expect(afterLocalDelete?.sessionCount).toBe(59)
    expect(afterLocalDelete?.nextCursor).toBe('cur-2')

    applyBackendProjectTreeCounts(owner, [
      {
        hasMore: true,
        id: 'p_del',
        nextCursor: 'cur-1c',
        previewSessions: page1,
        sessionCount: 58,
        sessionIds: page1.map(r => r.id),
        shelfSessions: []
      } as never
    ])
    const afterExternalDelete = $portalProjectSessions.get()[key]
    expect(afterExternalDelete?.sessions).toHaveLength(25)
    expect(afterExternalDelete?.nextCursor).toBe('cur-1c')
    expect(afterExternalDelete?.sessionCount).toBe(58)
  })

  it('re-enables Load older on a fully paged project when the backend total grows without any new row on page 1 or the shelf', () => {
    const { key, lastRow, page1 } = seedFullyPagedProject('p_grow')

    const fullyPaged = $portalProjectSessions.get()[key]
    expect(fullyPaged?.sessions).toHaveLength(26)
    expect(fullyPaged?.hasMore).toBe(false)
    expect(fullyPaged?.nextCursor).toBeNull()

    applyBackendProjectTreeCounts(owner, [
      {
        hasMore: true,
        id: 'p_grow',
        nextCursor: 'cur-1b',
        previewSessions: page1,
        sessionCount: 27,
        sessionIds: page1.map(r => r.id),
        shelfSessions: []
      } as never
    ])

    const afterGrowth = $portalProjectSessions.get()[key]
    expect(afterGrowth?.sessions).toHaveLength(25)
    expect(afterGrowth?.hasMore).toBe(true)
    expect(afterGrowth?.nextCursor).toBe('cur-1b')
    expect(afterGrowth?.sessionCount).toBe(27)

    const hiddenOlder = makeSession('s-hidden', 1_700_000_015)

    appendPortalProjectSessionsPage(owner, 'p_grow', [hiddenOlder, lastRow], {
      expectedCursor: 'cur-1b',
      hasMore: false,
      nextCursor: null,
      sessionCount: 27,
      sessionIds: [hiddenOlder.id, lastRow.id]
    })

    const afterLoadOlder = $portalProjectSessions.get()[key]
    const expectedIds = [...page1, hiddenOlder, lastRow].map(r => r.id)
    expect(afterLoadOlder?.sessions?.map(r => r.id).sort()).toEqual(expectedIds.sort())
    expect(afterLoadOlder?.hasMore).toBe(false)
    expect(afterLoadOlder?.nextCursor).toBeNull()
  })

  it('keeps the loaded older tail of a fully paged project when the total grows only by a new chat on page 1', () => {
    const { key, page1 } = seedFullyPagedProject('p_grow_new')
    const brandNew = makeSession('s-27', 1_700_000_270)

    const refreshedPage1 = [brandNew, ...page1.slice(0, 24)]

    applyBackendProjectTreeCounts(owner, [
      {
        hasMore: true,
        id: 'p_grow_new',
        nextCursor: 'cur-1b',
        previewSessions: refreshedPage1,
        sessionCount: 27,
        sessionIds: refreshedPage1.map(r => r.id),
        shelfSessions: []
      } as never
    ])

    const afterNewChat = $portalProjectSessions.get()[key]
    const ids = afterNewChat?.sessions?.map(r => r.id)
    expect(ids).toContain('s-01')
    expect(ids).toContain('s-2')
    expect(afterNewChat?.sessions).toHaveLength(27)
    expect(afterNewChat?.sessionCount).toBe(27)
    expect(afterNewChat?.hasMore).toBe(false)
    expect(afterNewChat?.nextCursor).toBeNull()
  })

  it('keeps the loaded older tail when a session delta already inserted the new chat before the head refresh', () => {
    const { key, page1 } = seedFullyPagedProject('p_grow_delta')
    const brandNew = makeSession('s-27', 1_700_000_270, { project_id: 'p_grow_delta' })

    patchPortalProjectSessionRow(owner, brandNew)

    const afterDelta = $portalProjectSessions.get()[key]
    expect(afterDelta?.sessions).toHaveLength(27)
    expect(afterDelta?.sessionCount).toBe(26)

    const refreshedPage1 = [brandNew, ...page1.slice(0, 24)]

    applyBackendProjectTreeCounts(owner, [
      {
        hasMore: true,
        id: 'p_grow_delta',
        nextCursor: 'cur-1b',
        previewSessions: refreshedPage1,
        sessionCount: 27,
        sessionIds: refreshedPage1.map(r => r.id),
        shelfSessions: []
      } as never
    ])

    const afterHeadRefresh = $portalProjectSessions.get()[key]
    const ids = afterHeadRefresh?.sessions?.map(r => r.id)
    expect(ids).toContain('s-01')
    expect(ids).toContain('s-2')
    expect(afterHeadRefresh?.sessions).toHaveLength(27)
    expect(afterHeadRefresh?.hasMore).toBe(false)
    expect(afterHeadRefresh?.nextCursor).toBeNull()
  })

  it('keeps the loaded older tail when the only new head row is removed locally before the head refresh lands', () => {
    const { key, page1 } = seedFullyPagedProject('p_grow_removed')
    const brandNew = makeSession('s-27', 1_700_000_270)

    tombstoneSessions([brandNew.id])

    const refreshedPage1 = [brandNew, ...page1.slice(0, 24)]

    applyBackendProjectTreeCounts(owner, [
      {
        hasMore: true,
        id: 'p_grow_removed',
        nextCursor: 'cur-1b',
        previewSessions: refreshedPage1,
        sessionCount: 27,
        sessionIds: refreshedPage1.map(r => r.id),
        shelfSessions: []
      } as never
    ])

    const afterHeadRefresh = $portalProjectSessions.get()[key]
    const ids = afterHeadRefresh?.sessions?.map(r => r.id)
    expect(ids).not.toContain('s-27')
    expect(ids).toContain('s-01')
    expect(ids).toContain('s-2')
    expect(afterHeadRefresh?.hasMore).toBe(false)
    expect(afterHeadRefresh?.nextCursor).toBeNull()
  })

  it('reopens paging when a delta-inserted chat is removed and an unseen older chat joins', () => {
    const { key, page1 } = seedFullyPagedProject('p_grow_delta_removed')
    const brandNew = makeSession('s-27', 1_700_000_270, { project_id: 'p_grow_delta_removed' })

    patchPortalProjectSessionRow(owner, brandNew)

    const afterDelta = $portalProjectSessions.get()[key]
    expect(afterDelta?.sessions).toHaveLength(27)
    expect(afterDelta?.sessionCount).toBe(26)

    tombstoneSessions([brandNew.id])

    applyBackendProjectTreeCounts(owner, [
      {
        hasMore: true,
        id: 'p_grow_delta_removed',
        nextCursor: 'cur-1b',
        previewSessions: page1,
        sessionCount: 27,
        sessionIds: page1.map(r => r.id),
        shelfSessions: []
      } as never
    ])

    const afterHeadRefresh = $portalProjectSessions.get()[key]
    expect(afterHeadRefresh?.hasMore).toBe(true)
    expect(afterHeadRefresh?.nextCursor).toBe('cur-1b')
  })

  it('reopens paging when an existing page-1 chat is removed locally while an unseen older chat joins', () => {
    const { key, page1 } = seedFullyPagedProject('p_grow_page1_removed')

    tombstoneSessions(['s-20'])

    // The backend has not processed the removal yet, so its page 1 still lists s-20.
    applyBackendProjectTreeCounts(owner, [
      {
        hasMore: true,
        id: 'p_grow_page1_removed',
        nextCursor: 'cur-1b',
        previewSessions: page1,
        sessionCount: 27,
        sessionIds: page1.map(r => r.id),
        shelfSessions: []
      } as never
    ])

    const afterHeadRefresh = $portalProjectSessions.get()[key]
    expect(afterHeadRefresh?.hasMore).toBe(true)
    expect(afterHeadRefresh?.nextCursor).toBe('cur-1b')
  })

  it('reopens paging when a locally removed page-1 chat survives one refresh and an unseen older chat joins on the next', () => {
    const { key, page1 } = seedFullyPagedProject('p_grow_removed_twice')

    tombstoneSessions(['s-20'])

    // The backend has not processed the removal on either refresh, so its page 1 still lists s-20.
    applyBackendProjectTreeCounts(owner, [
      {
        hasMore: true,
        id: 'p_grow_removed_twice',
        nextCursor: 'cur-1b',
        previewSessions: page1,
        sessionCount: 26,
        sessionIds: page1.map(r => r.id),
        shelfSessions: []
      } as never
    ])
    applyBackendProjectTreeCounts(owner, [
      {
        hasMore: true,
        id: 'p_grow_removed_twice',
        nextCursor: 'cur-1c',
        previewSessions: page1,
        sessionCount: 27,
        sessionIds: page1.map(r => r.id),
        shelfSessions: []
      } as never
    ])

    const afterSecondRefresh = $portalProjectSessions.get()[key]
    expect(afterSecondRefresh?.hasMore).toBe(true)
    expect(afterSecondRefresh?.nextCursor).toBe('cur-1c')
  })

  it('reopens paging when a fully paged project with excluded rows grows and the excluded rows surface on page 1', () => {
    const walked85 = Array.from({ length: 85 }, (_, i) => makeSession(`s-${85 - i}`, 1_700_000_000 + (85 - i) * 10))
    const excluded1 = makeSession('s-86', 1_700_000_000 + 86 * 10)
    const excluded2 = makeSession('s-87', 1_700_000_000 + 87 * 10)
    const key = portalProjectCacheKey(owner, 'p_grow_excluded')

    // s-86 and s-87 are in the authoritative total of 87 but were never paged in.
    setPortalProjectSessionsLoaded(owner, 'p_grow_excluded', walked85, walked85.map(r => r.id), 87, {
      hasMore: false,
      nextCursor: null,
      shelfSessions: []
    })

    const refreshedPage1 = [excluded2, excluded1, ...walked85.slice(0, 23)]

    applyBackendProjectTreeCounts(owner, [
      {
        hasMore: true,
        id: 'p_grow_excluded',
        nextCursor: 'cur-1b',
        previewSessions: refreshedPage1,
        sessionCount: 88,
        sessionIds: refreshedPage1.map(r => r.id),
        shelfSessions: []
      } as never
    ])

    const afterHeadRefresh = $portalProjectSessions.get()[key]
    expect(afterHeadRefresh?.hasMore).toBe(true)
    expect(afterHeadRefresh?.nextCursor).toBe('cur-1b')
  })

  it('resets Portal caches to fresh page 1 + fresh cursor when >=25 new chats arrive with zero overlap', () => {
    const oldPage1 = Array.from({ length: 25 }, (_, i) => makeSession(`s-${50 - i}`, 1_700_000_000 + (50 - i) * 10))
    const oldPage2 = Array.from({ length: 25 }, (_, i) => makeSession(`s-${25 - i}`, 1_700_000_000 + (25 - i) * 10))
    const burstPage1 = Array.from({ length: 25 }, (_, i) => makeSession(`s-${76 - i}`, 1_700_000_000 + (76 - i) * 10))

    applyBackendProjectTreeCounts(owner, [
      {
        hasMore: true,
        id: 'p_gap',
        nextCursor: 'cur-old-1',
        previewSessions: oldPage1,
        sessionCount: 60,
        sessionIds: oldPage1.map(r => r.id),
        shelfSessions: []
      } as never
    ])
    appendPortalProjectSessionsPage(owner, 'p_gap', oldPage2, {
      hasMore: true,
      nextCursor: 'cur-old-2',
      sessionCount: 60,
      sessionIds: oldPage2.map(r => r.id)
    })

    applyBackendProjectTreeCounts(owner, [
      {
        hasMore: true,
        id: 'p_gap',
        nextCursor: 'cur-burst-1',
        previewSessions: burstPage1,
        sessionCount: 86,
        sessionIds: burstPage1.map(r => r.id),
        shelfSessions: []
      } as never
    ])

    const key = portalProjectCacheKey(owner, 'p_gap')
    const portalAfterBurst = $portalProjectSessions.get()[key]
    expect(portalAfterBurst?.sessions).toHaveLength(25)
    expect(portalAfterBurst?.nextCursor).toBe('cur-burst-1')
    expect(portalAfterBurst?.hasMore).toBe(true)

    appendPortalProjectSessionsPage(owner, 'p_gap', oldPage2, {
      hasMore: true,
      nextCursor: 'cur-old-2',
      sessionCount: 86,
      sessionIds: oldPage2.map(r => r.id)
    })
    const burstPage2 = Array.from({ length: 25 }, (_, i) => makeSession(`s-${120 - i}`, 1_700_000_000 + (120 - i) * 10))
    setPortalProjectSessionsLoaded(owner, 'p_gap', burstPage2, burstPage2.map(r => r.id), 130, {
      hasMore: true,
      nextCursor: 'cur-burst-2',
      shelfSessions: []
    })
    const portalAfterForcedBurst = $portalProjectSessions.get()[key]
    expect(portalAfterForcedBurst?.sessions).toHaveLength(25)
    expect(portalAfterForcedBurst?.nextCursor).toBe('cur-burst-2')
  })

  it('keeps matching older live rows behind page-1 tail when a status filter is active', () => {
    const filterProject: PortalProject = {
      archived: false,
      backend: true,
      createdAt: 1,
      id: 'p_filter',
      name: 'Filter',
      path: '/repo'
    }
    const page1 = Array.from({ length: 25 }, (_, i) => makeSession(`s-${60 - i}`, 1_700_000_000 + (60 - i) * 10))
    const olderMatch = makeSession('s-20', 1_700_000_000 + 20 * 10)
    const key = portalProjectCacheKey(owner, 'p_filter')

    setPortalProjectSessionsLoaded(owner, 'p_filter', page1, page1.map(r => r.id), 60, {
      hasMore: true,
      nextCursor: 'cur-1',
      shelfSessions: []
    })

    const view = mergePortalProjectView({
      agentProjects: { projects: [filterProject], sessionProject: {} },
      allAgentSessionsById: new Map([...page1, olderMatch].map(r => [r.id, r])),
      archivedIds: new Set(),
      backendEntry: $portalProjectSessions.get()[key],
      filtering: true,
      filterSession: row => row.id === 's-20',
      isPinned: () => false,
      loadedProjectSessions: [olderMatch],
      owner,
      project: filterProject,
      removedIds: new Set(),
      searching: false
    })

    expect(view.sessions.map(r => r.id)).toEqual(['s-20'])
    expect(view.hasMore).toBe(true)
  })

  it('ignores stale Load older replies when nextCursor rotated during a concurrent head refresh (A2)', () => {
    const page1 = Array.from({ length: 25 }, (_, i) => makeSession(`s-${60 - i}`, 1_700_000_000 + (60 - i) * 10))
    const refreshedPage1 = Array.from({ length: 25 }, (_, i) =>
      makeSession(`s-${61 - i}`, 1_700_000_000 + (61 - i) * 10)
    )
    const stalePage2 = Array.from({ length: 25 }, (_, i) => makeSession(`s-${35 - i}`, 1_700_000_000 + (35 - i) * 10))

    applyBackendProjectTreeCounts(owner, [
      {
        hasMore: true,
        id: 'p_race',
        nextCursor: 'cur-60-36',
        previewSessions: page1,
        sessionCount: 60,
        sessionIds: page1.map(r => r.id),
        shelfSessions: []
      } as never
    ])

    applyBackendProjectTreeCounts(owner, [
      {
        hasMore: true,
        id: 'p_race',
        nextCursor: 'cur-61-37',
        previewSessions: refreshedPage1,
        sessionCount: 61,
        sessionIds: refreshedPage1.map(r => r.id),
        shelfSessions: []
      } as never
    ])

    const applied = appendPortalProjectSessionsPage(owner, 'p_race', stalePage2, {
      expectedCursor: 'cur-60-36',
      hasMore: true,
      nextCursor: 'cur-35-11',
      sessionCount: 60,
      sessionIds: stalePage2.map(r => r.id)
    })

    const key = portalProjectCacheKey(owner, 'p_race')
    const cached = $portalProjectSessions.get()[key]
    expect(applied).toBe(false)
    expect(cached?.nextCursor).toBe('cur-61-37')
    expect(cached?.sessions).toHaveLength(25)
    expect(cached?.loadingMore).toBe(false)
  })

  it('retains authoritative backend total minus exclusions on the final paged response without double-counting mid-scroll live rows (A4)', () => {
    const finalProject: PortalProject = {
      archived: false,
      backend: true,
      createdAt: 1,
      id: 'p_final',
      name: 'Final',
      path: '/repo'
    }
    const walked85 = Array.from({ length: 85 }, (_, i) => makeSession(`s-${85 - i}`, 1_700_000_000 + (85 - i) * 10))
    const midScroll1 = makeSession('s-86', 1_700_000_000 + 86 * 10)
    const midScroll2 = makeSession('s-87', 1_700_000_000 + 87 * 10)
    const key = portalProjectCacheKey(owner, 'p_final')

    setPortalProjectSessionsLoaded(owner, 'p_final', walked85, walked85.map(r => r.id), 87, {
      hasMore: false,
      nextCursor: null,
      shelfSessions: []
    })

    const allLive = [midScroll2, midScroll1, ...walked85]
    const view = mergePortalProjectView({
      agentProjects: { projects: [finalProject], sessionProject: {} },
      allAgentSessionsById: new Map(allLive.map(r => [r.id, r])),
      archivedIds: new Set(),
      backendEntry: $portalProjectSessions.get()[key],
      isPinned: id => id === 's-1',
      loadedProjectSessions: allLive.filter(r => r.id !== 's-1'),
      owner,
      project: finalProject,
      removedIds: new Set(),
      searching: false
    })

    expect(view.hasMore).toBe(false)
    expect(view.count).toBe(86)
  })

  it('retains Home and auto-project shelf rows for Portal Working filter when dot state is absent (A5)', async () => {
    const remoteOwner = { connectionId: 'remote-b', profile: 'default' }
    const homeRunning = makeSession('home-run-1', 1_700_000_010, { is_active: true })
    const autoRunning = makeSession('auto-run-1', 1_700_000_020, { is_active: true })

    gatewayMock.requestGatewayForAgent.mockImplementation(async (_conn: unknown, _prof: unknown, method: string) => {
      if (method === 'projects.list') {
        return { projects: [] }
      }
      if (method === 'projects.tree') {
        return {
          projects: [
            {
              hasMore: true,
              id: '__no_project__',
              isNoProject: true,
              label: 'Home',
              nextCursor: 'c-h',
              previewSessions: [],
              repos: [],
              sessionCount: 30,
              sessionIds: ['home-run-1'],
              shelfSessions: [homeRunning]
            },
            {
              hasMore: true,
              id: '/auto/repo',
              isAuto: true,
              label: 'auto',
              nextCursor: 'c-a',
              previewSessions: [],
              repos: [],
              sessionCount: 30,
              sessionIds: ['auto-run-1'],
              shelfSessions: [autoRunning]
            }
          ]
        }
      }
      return {}
    })

    await syncPortalAgentProjects(remoteOwner)

    const extraShelf = Object.values($portalNonExplicitShelfSessions.get()).flat()
    expect(extraShelf.map(r => r.id).sort()).toEqual(['auto-run-1', 'home-run-1'])
    expect(extraShelf.every(r => r.connection_id === 'remote-b')).toBe(true)

    const filteredWorking = filterPortalSessions(extraShelf, ['working'], {})
    expect(filteredWorking.map(r => r.id).sort()).toEqual(['auto-run-1', 'home-run-1'])

    // A normal session.list row with 300s is_active=true (never stamped by projects.tree) is idle, not working.
    const recentFinished = makeSession('recent-finished', 1_700_000_999, { is_active: true })
    expect(filterPortalSessions([recentFinished, ...extraShelf], ['working'], {}).map(r => r.id).sort()).toEqual([
      'auto-run-1',
      'home-run-1'
    ])
    expect(filterPortalSessions([recentFinished, ...extraShelf], ['idle'], {}).map(r => r.id)).toEqual([
      'recent-finished'
    ])
  })

  it('promotes is_running on Home preview rows from older gateways and preserves it when loaded $sessions replaces them (#175950)', async () => {
    const localOwner = { connectionId: 'local', profile: 'default' }
    // Older gateway (e.g. v1.1.1): projects.tree sends only is_active=true for a running Home chat (no is_running field).
    const cliRunningHome = makeSession('cli-home-run', 1_700_000_200, { is_active: true, project_id: null })
    const idleHome = makeSession('idle-home', 1_700_000_190, { is_active: false, project_id: null })
    const cliRunningProject = makeSession('cli-proj-run', 1_700_000_180, {
      is_active: true,
      is_running: true,
      project_id: 'p_big'
    })

    $portalNoProjectPreviewSessions.set({})
    gatewayMock.requestGatewayForAgent.mockImplementation(async (_conn: unknown, _prof: unknown, method: string) => {
      if (method === 'projects.list') {
        return { projects: [{ id: 'p_big', name: 'Big' }] }
      }
      if (method === 'projects.tree') {
        return {
          projects: [
            {
              hasMore: false,
              id: '__no_project__',
              isNoProject: true,
              label: 'Home',
              nextCursor: null,
              previewSessions: [cliRunningHome, idleHome],
              repos: [],
              sessionCount: 2,
              sessionIds: ['cli-home-run', 'idle-home'],
              shelfSessions: []
            },
            {
              hasMore: false,
              id: 'p_big',
              isNoProject: false,
              label: 'Big',
              nextCursor: null,
              previewSessions: [cliRunningProject],
              repos: [],
              sessionCount: 1,
              sessionIds: ['cli-proj-run'],
              shelfSessions: []
            }
          ]
        }
      }
      return {}
    })

    await syncPortalAgentProjects(localOwner)

    const noProjectPreview = $portalNoProjectPreviewSessions.get()[agentSidebarKey(localOwner)] ?? []
    expect(noProjectPreview.find(r => r.id === 'cli-home-run')?.is_running).toBe(true)
    expect(noProjectPreview.find(r => r.id === 'idle-home')?.is_running).toBe(false)

    // Loaded /api/profiles/sessions/sidebar rows arrive without is_running (only 300s is_active=true).
    const loadedHomeRunning = makeSession('cli-home-run', 1_700_000_205, {
      connection_id: 'local',
      is_active: true,
      profile: 'default',
      project_id: null,
      title: 'Fresh CLI title'
    })
    const loadedHomeFinished = makeSession('idle-home', 1_700_000_195, {
      connection_id: 'local',
      is_active: true,
      profile: 'default',
      project_id: null
    })
    const loadedProjRunning = makeSession('cli-proj-run', 1_700_000_185, {
      connection_id: 'local',
      is_active: true,
      profile: 'default',
      project_id: 'p_big',
      title: 'Fresh project title'
    })
    const projectPageRows = $portalProjectSessions.get()[portalProjectCacheKey(localOwner, 'p_big')]?.sessions ?? []

    const merged = mergeSidebarCandidateRows(
      [noProjectPreview, [loadedHomeRunning, loadedHomeFinished, loadedProjRunning]],
      [noProjectPreview, projectPageRows],
      row => sessionRowKey(row),
      row => sessionOwnerKey(row, row.id, 'local')
    )

    // Loaded row wins for fresh metadata while keeping is_running=true from the project tree.
    expect(merged.find(r => r.id === 'cli-home-run')?.title).toBe('Fresh CLI title')
    expect(merged.find(r => r.id === 'cli-proj-run')?.title).toBe('Fresh project title')
    expect(filterPortalSessions(merged, ['working'], {}).map(r => r.id).sort()).toEqual([
      'cli-home-run',
      'cli-proj-run'
    ])
    expect(filterPortalSessions(merged, ['idle'], {}).map(r => r.id)).toEqual(['idle-home'])
  })

  it('lists the newest running chat of an auto-detected repository on another machine as Working', async () => {
    const remoteOwner = { connectionId: 'remote-b', profile: 'default' }
    const row = (id: string, extra: Partial<SessionInfo>) => makeSession(id, 1_700_000_500, { cwd: '/auto/repo', ...extra })

    gatewayMock.requestGatewayForAgent.mockImplementation(async (_conn: unknown, _prof: unknown, method: string) =>
      method === 'projects.tree'
        ? {
            projects: [
              {
                hasMore: false,
                id: '/auto/repo',
                isAuto: true,
                label: 'auto',
                nextCursor: null,
                // The page's own rows, never on the shelf. An older gateway flags a live turn with is_active alone.
                previewSessions: [
                  row('running', { is_active: true, is_running: true }),
                  row('older-gateway', { is_active: true }),
                  row('finished', { is_active: false })
                ],
                repos: [],
                sessionCount: 3,
                sessionIds: ['running', 'older-gateway', 'finished'],
                shelfSessions: []
              }
            ]
          }
        : { projects: [] }
    )

    await syncPortalAgentProjects(remoteOwner)

    // The chat list only says each was active in the last five minutes.
    const shelf = Object.values($portalNonExplicitShelfSessions.get()).flat()
    const loaded = ['running', 'older-gateway', 'finished'].map(id =>
      row(id, { connection_id: 'remote-b', is_active: true, profile: 'default' })
    )
    const merged = mergeSidebarCandidateRows(
      [shelf, loaded],
      [shelf],
      item => sessionRowKey(item),
      item => sessionOwnerKey(item, item.id, 'local')
    )

    expect(filterPortalSessions(merged, ['working'], {}).map(item => item.id)).toEqual(['running', 'older-gateway'])
  })

  it('blocks pin-hint bleed across non-foreground, null-descriptor, and mismatched-socket scopes (A6)', async () => {
    $pinnedSessionIds.set(['local-pin-secret'])
    gatewayMock.requestGatewayForAgent.mockResolvedValue({ projects: [] })

    // Non-foreground connection never receives foreground local pin hints.
    await syncPortalAgentProjects({ connectionId: 'remote-b', profile: 'default' })
    await fetchPortalProjectSessions({ connectionId: 'remote-b', profile: 'default' }, 'p_exp', { force: true })
    const remoteCalls = gatewayMock.requestGatewayForAgent.mock.calls.filter(call => call[0] === 'remote-b')
    expect(remoteCalls.some(call => 'pinned_ids' in ((call[3] ?? {}) as Record<string, unknown>))).toBe(false)

    // Null descriptor (e.g. reconnect retaining prior pin storage scope) omits hints.
    $connection.set(null)
    gatewayMock.requestGatewayForAgent.mockClear()
    await syncPortalAgentProjects(owner)
    const nullTreeCall = gatewayMock.requestGatewayForAgent.mock.calls.find(call => call[2] === 'projects.tree')
    expect(nullTreeCall?.[3]).not.toHaveProperty('pinned_ids')

    // Retained-primary socket mismatch ($connection says remote-a while activeSocket is local) omits hints.
    $connection.set({ baseUrl: 'https://remote-a', connectionId: 'remote-a', mode: 'remote' } as never)
    gatewayMock.requestGatewayForAgent.mockClear()
    await syncPortalAgentProjects(owner)
    const mismatchedCall = gatewayMock.requestGatewayForAgent.mock.calls.find(call => call[2] === 'projects.tree')
    expect(mismatchedCall?.[3]).not.toHaveProperty('pinned_ids')

    // Aligned local descriptor + active socket sends local pin hints.
    $connection.set({ mode: 'local' } as never)
    gatewayMock.requestGatewayForAgent.mockClear()
    await syncPortalAgentProjects(owner)
    const localTreeCall = gatewayMock.requestGatewayForAgent.mock.calls.find(call => call[2] === 'projects.tree')
    expect(localTreeCall?.[3]).toMatchObject({ pinned_ids: ['local-pin-secret'] })
  })

  it('cleans shelf and project session caches on profile delete and strips stale shelf rows on rename (A9)', () => {
    const homeRunning = makeSession('home-run-1', 1_700_000_010, { is_active: true })
    const expRunning = makeSession('exp-run-1', 1_700_000_020, { is_active: true })

    // Profile with NO $portalAgentProjects entry still drops non-explicit shelf AND project session entries on delete.
    const orphanOwner = { connectionId: 'local', profile: 'ephemeral' }
    setPortalNonExplicitShelfSessions(orphanOwner, [homeRunning])
    setPortalProjectSessionsLoaded(orphanOwner, 'p_orphan', [], [], 5, {
      hasMore: true,
      nextCursor: 'c-1',
      shelfSessions: [expRunning]
    })
    dropPortalAgentProjects(orphanOwner)
    expect($portalNonExplicitShelfSessions.get()[agentSidebarKey(orphanOwner)]).toBeUndefined()
    expect($portalProjectSessions.get()[portalProjectCacheKey(orphanOwner, 'p_orphan')]).toBeUndefined()

    // Profile rename drops non-explicit shelf AND drops old-profile backend page caches so stale profile tags cannot survive.
    const renamedFrom = { connectionId: 'local', profile: 'old-name' }
    const renamedTo = { connectionId: 'local', profile: 'new-name' }
    setPortalNonExplicitShelfSessions(renamedFrom, [homeRunning])
    setPortalProjectSessionsLoaded(renamedFrom, 'p_ren', [homeRunning], [homeRunning.id], 5, {
      hasMore: true,
      nextCursor: 'c-1',
      shelfSessions: [expRunning]
    })
    rekeyPortalAgentProjects(renamedFrom, renamedTo)
    expect($portalNonExplicitShelfSessions.get()[agentSidebarKey(renamedFrom)]).toBeUndefined()
    expect($portalProjectSessions.get()[portalProjectCacheKey(renamedFrom, 'p_ren')]).toBeUndefined()
    expect($portalProjectSessions.get()[portalProjectCacheKey(renamedTo, 'p_ren')]).toBeUndefined()
  })

  it('drops backend page entries on profile rename so an in-flight Load older cannot leave loadingMore stuck or retain old-profile sessions (A2)', async () => {
    const renamedFrom = { connectionId: 'local', profile: 'old-name' }
    const renamedTo = { connectionId: 'local', profile: 'new-name' }
    const oldPage = [makeSession('s-old-1', 1_700_000_100, { profile: 'old-name', project_id: 'p_lm' })]

    setPortalProjectSessionsLoaded(renamedFrom, 'p_lm', oldPage, ['s-old-1'], 40, {
      hasMore: true,
      nextCursor: 'cur-1',
      shelfSessions: []
    })

    const moreDef = deferred<{ project: unknown }>()
    const moreCalled = deferred<void>()
    gatewayMock.requestGatewayForAgent.mockImplementation(() => {
      moreCalled.resolve()
      return moreDef.promise
    })

    const moreJob = loadMorePortalProjectSessions(renamedFrom, 'p_lm')
    await moreCalled.promise
    expect($portalProjectSessions.get()[portalProjectCacheKey(renamedFrom, 'p_lm')]?.loadingMore).toBe(true)

    rekeyPortalAgentProjects(renamedFrom, renamedTo)

    // Old page entry (with loadingMore=true and old-name profile tags) is dropped, not copied under new-name.
    expect($portalProjectSessions.get()[portalProjectCacheKey(renamedFrom, 'p_lm')]).toBeUndefined()
    expect($portalProjectSessions.get()[portalProjectCacheKey(renamedTo, 'p_lm')]).toBeUndefined()

    moreDef.resolve({
      project: {
        hasMore: true,
        id: 'p_lm',
        isAuto: false,
        label: 'LM',
        nextCursor: 'cur-2',
        repos: [],
        sessionCount: 40,
        sessionIds: []
      }
    })
    await moreJob

    // Subsequent paged tree refresh for new-name hydrates cleanly with loadingMore=false and new-name profile tags.
    const freshRow = makeSession('s-old-1', 1_700_000_100, { project_id: 'p_lm' })
    applyBackendProjectTreeCounts(renamedTo, [
      {
        hasMore: true,
        id: 'p_lm',
        nextCursor: 'cur-new-1',
        previewSessions: [freshRow],
        sessionCount: 40,
        sessionIds: ['s-old-1'],
        shelfSessions: []
      } as never
    ])
    const rehydrated = $portalProjectSessions.get()[portalProjectCacheKey(renamedTo, 'p_lm')]
    expect(rehydrated?.loadingMore).toBe(false)
    expect(rehydrated?.sessions?.[0]?.profile).toBe('new-name')
  })

  it('prunes non-explicit and project shelf caches when a gateway connection is removed from $connectionsRegistry', () => {
    const homelab = { connectionId: 'homelab', profile: 'default' }
    const localRunning = makeSession('local-run', 1_700_000_010, { is_active: true })
    const remoteRunning = makeSession('hl-run', 1_700_000_020, { is_active: true })

    $connectionsRegistry.set(makeRegistry(['local', 'homelab']))
    setPortalNonExplicitShelfSessions(owner, [localRunning])
    setPortalNonExplicitShelfSessions(homelab, [remoteRunning])
    setPortalProjectSessionsLoaded(homelab, 'p_hl', [], [], 10, {
      hasMore: true,
      nextCursor: 'c-1',
      shelfSessions: [remoteRunning]
    })

    expect($portalNonExplicitShelfSessions.get()[agentSidebarKey(homelab)]).toHaveLength(1)
    expect($portalProjectSessions.get()[portalProjectCacheKey(homelab, 'p_hl')]).toBeDefined()

    // Removing homelab from the connections registry must prune both caches while keeping local intact.
    $connectionsRegistry.set(makeRegistry(['local']))

    expect($portalNonExplicitShelfSessions.get()[agentSidebarKey(homelab)]).toBeUndefined()
    expect($portalProjectSessions.get()[portalProjectCacheKey(homelab, 'p_hl')]).toBeUndefined()
    expect($portalNonExplicitShelfSessions.get()[agentSidebarKey(owner)]).toHaveLength(1)
  })

  it('discards late syncPortalAgentProjects, fetchPortalProjectSessions, and loadMorePortalProjectSessions replies for removed gateways or renamed/deleted profiles', async () => {
    const homelab = { connectionId: 'homelab', profile: 'default' }
    const staleRow = makeSession('hl-late', 1_700_000_030, { is_active: true })
    $connectionsRegistry.set(makeRegistry(['local', 'homelab']))

    // 1. Late syncPortalAgentProjects reply after homelab is removed from $connectionsRegistry (even if re-added later).
    const treeDef = deferred<{ projects: unknown[] }>()
    const listDef = deferred<{ projects: unknown[] }>()
    const treeCalled = deferred<void>()
    const listCalled = deferred<void>()
    gatewayMock.requestGatewayForAgent.mockImplementation((_conn: unknown, _prof: unknown, method: string) => {
      if (method === 'projects.list') {
        listCalled.resolve()
        return listDef.promise
      }
      treeCalled.resolve()
      return treeDef.promise
    })

    const syncJob = syncPortalAgentProjects(homelab)
    // Wait until the original sync has resumed past its capability await and captured both deferred RPCs.
    await Promise.all([listCalled.promise, treeCalled.promise])

    // Remove homelab while RPCs are in flight, then re-add a new gateway reusing the same slug.
    $connectionsRegistry.set(makeRegistry(['local']))
    $connectionsRegistry.set(makeRegistry(['local', 'homelab']))

    // A fresh sync started for the re-added gateway must not join the dead stale syncJob.
    const freshRow = makeSession('hl-fresh', 1_700_000_040, { is_active: true })
    gatewayMock.requestGatewayForAgent.mockImplementation(async (_conn: unknown, _prof: unknown, method: string) => {
      if (method === 'projects.list') {
        return { projects: [{ id: 'p_hl_new', name: 'New HL' }] }
      }
      return {
        projects: [
          {
            hasMore: true,
            id: '__no_project__',
            isNoProject: true,
            label: 'Home',
            nextCursor: 'c-new',
            previewSessions: [],
            repos: [],
            sessionCount: 5,
            sessionIds: ['hl-fresh'],
            shelfSessions: [freshRow]
          }
        ]
      }
    })
    const freshSyncJob = syncPortalAgentProjects(homelab)
    expect(freshSyncJob).not.toBe(syncJob)
    await freshSyncJob

    listDef.resolve({ projects: [{ id: 'p_hl', name: 'Old HL' }] })
    treeDef.resolve({
      projects: [
        {
          hasMore: true,
          id: '__no_project__',
          isNoProject: true,
          label: 'Home',
          nextCursor: 'c-h',
          previewSessions: [],
          repos: [],
          sessionCount: 5,
          sessionIds: ['hl-late'],
          shelfSessions: [staleRow]
        }
      ]
    })
    await syncJob

    expect($portalNonExplicitShelfSessions.get()[agentSidebarKey(homelab)]?.map(r => r.id)).toEqual(['hl-fresh'])
    expect($portalAgentProjects.get()[agentSidebarKey(homelab)]?.projects.map(p => p.id)).toEqual(['p_hl_new'])

    // 2. Pending projects.tree reply across a remote profile rename must be discarded under the old profile.
    const remoteFrom = { connectionId: 'homelab', profile: 'selena' }
    const remoteTo = { connectionId: 'homelab', profile: 'renamed' }
    const renameListDef = deferred<{ projects: unknown[] }>()
    const renameTreeDef = deferred<{ projects: unknown[] }>()
    const renameListCalled = deferred<void>()
    const renameTreeCalled = deferred<void>()
    gatewayMock.requestGatewayForAgent.mockImplementation((_conn: unknown, _prof: unknown, method: string) => {
      if (method === 'projects.list') {
        renameListCalled.resolve()
        return renameListDef.promise
      }
      renameTreeCalled.resolve()
      return renameTreeDef.promise
    })

    const renameSyncJob = syncPortalAgentProjects(remoteFrom)
    await Promise.all([renameListCalled.promise, renameTreeCalled.promise])
    rekeyPortalAgentProjects(remoteFrom, remoteTo)

    renameListDef.resolve({ projects: [{ id: 'p_old_prof', name: 'Old Profile Proj' }] })
    renameTreeDef.resolve({
      projects: [
        {
          hasMore: true,
          id: '__no_project__',
          isNoProject: true,
          label: 'Home',
          nextCursor: 'c-ren',
          previewSessions: [],
          repos: [],
          sessionCount: 5,
          sessionIds: ['hl-late'],
          shelfSessions: [staleRow]
        }
      ]
    })
    await renameSyncJob
    expect($portalNonExplicitShelfSessions.get()[agentSidebarKey(remoteFrom)]).toBeUndefined()
    expect($portalAgentProjects.get()[agentSidebarKey(remoteFrom)]).toBeUndefined()

    // 3. Late fetchPortalProjectSessions & loadMorePortalProjectSessions replies after profile delete / gateway removal.
    const doomed = { connectionId: 'local', profile: 'doomed' }
    const fetchDef = deferred<{ project: unknown }>()
    const fetchCalled = deferred<void>()
    gatewayMock.requestGatewayForAgent.mockImplementation(() => {
      fetchCalled.resolve()
      return fetchDef.promise
    })

    const fetchJob = fetchPortalProjectSessions(doomed, 'p_doomed', { force: true })
    await fetchCalled.promise
    dropPortalAgentProjects(doomed)
    fetchDef.resolve({
      project: {
        hasMore: true,
        id: 'p_doomed',
        isAuto: false,
        label: 'Doomed',
        nextCursor: 'c-d',
        repos: [],
        sessionCount: 5,
        sessionIds: ['hl-late'],
        shelfSessions: [staleRow]
      }
    })
    await fetchJob
    expect($portalProjectSessions.get()[portalProjectCacheKey(doomed, 'p_doomed')]).toBeUndefined()

    const moreOwner = { connectionId: 'homelab', profile: 'default' }
    setPortalProjectSessionsLoaded(moreOwner, 'p_more', [makeSession('s-1', 100)], ['s-1'], 30, {
      hasMore: true,
      nextCursor: 'cur-1',
      shelfSessions: []
    })
    const moreDef = deferred<{ project: unknown }>()
    const moreCalled = deferred<void>()
    gatewayMock.requestGatewayForAgent.mockImplementation(() => {
      moreCalled.resolve()
      return moreDef.promise
    })
    const moreJob = loadMorePortalProjectSessions(moreOwner, 'p_more')
    await moreCalled.promise
    $connectionsRegistry.set(makeRegistry(['local']))
    moreDef.resolve({
      project: {
        hasMore: false,
        id: 'p_more',
        isAuto: false,
        label: 'More',
        nextCursor: null,
        repos: [{ groups: [{ id: 'g', isMain: true, label: 'main', path: '/r', sessions: [staleRow] }], id: 'r', label: 'r', path: '/r', sessionCount: 30 }],
        sessionCount: 30,
        sessionIds: ['hl-late']
      }
    })
    await moreJob
    expect($portalProjectSessions.get()[portalProjectCacheKey(moreOwner, 'p_more')]).toBeUndefined()
  })
})
