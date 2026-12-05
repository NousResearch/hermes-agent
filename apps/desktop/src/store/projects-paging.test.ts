// @vitest-environment jsdom
import { JsonRpcRequestChannel, type JsonRpcTransport } from '@hermes/shared/json-rpc-channel'
import { atom } from 'nanostores'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { filterPortalSessions } from '@/app/chat/sidebar/portal/portal-session-filter'
import {
  computeProjectPageTail,
  excludeProjectSessions,
  liveSessionProjectId,
  mergePagedProjectHead,
  mergePagedProjectTreePage,
  overlayLiveLanes,
  type SidebarProjectTree
} from '@/app/chat/sidebar/projects/workspace-groups'
import { $pinnedSessionIds, $sidebarShowAllSessions } from '@/store/layout'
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
import {
  $projectTree,
  applyRenamedSessionTitle,
  fetchProjectSessions,
  refreshProjectTree
} from '@/store/projects'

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

function makePagedTreeNode(count: number, total: number, overrides: Partial<SidebarProjectTree> = {}): SidebarProjectTree {
  const rows = Array.from({ length: count }, (_, idx) => makeSession(`s-${total - idx}`, 1_700_000_000 + (total - idx) * 10))
  return {
    id: 'p_big',
    isAuto: false,
    label: 'Big Project',
    lastActive: rows[0]?.last_active ?? 0,
    path: '/repo',
    previewSessions: rows,
    repos: [
      {
        groups: [
          {
            id: '/repo::branch::main',
            isGit: true,
            isKanban: false,
            isMain: true,
            label: 'main',
            path: '/repo',
            sessions: rows
          }
        ],
        id: '/repo',
        label: 'repo',
        path: '/repo',
        sessionCount: total
      }
    ],
    sessionCount: total,
    sessionIds: rows.map(r => r.id),
    ...overrides
  }
}

describe('JsonRpcRequestChannel project_sessions_paging capability', () => {
  it('tracks project_sessions_paging from client.capabilities and resets on detach', async () => {
    const sent: string[] = []
    const transport: JsonRpcTransport = { send: frame => sent.push(frame) }
    const channel = new JsonRpcRequestChannel()

    channel.attach(transport)
    expect(channel.projectSessionsPaging).toBe(false)

    channel.handleFrame(JSON.stringify({ jsonrpc: '2.0', method: 'event', params: { type: 'gateway.ready' } }))
    const capReq = JSON.parse(sent[0]) as { id: string; method: string }
    expect(capReq.method).toBe('client.capabilities')

    channel.handleFrame(
      JSON.stringify({
        id: capReq.id,
        jsonrpc: '2.0',
        result: { project_sessions_paging: true, server_requests: [] }
      })
    )
    await channel.waitForCapabilities()
    expect(channel.projectSessionsPaging).toBe(true)

    channel.detach(new Error('closed'))
    expect(channel.projectSessionsPaging).toBe(false)
  })
})

describe('store/projects S4 capability gate and count preservation', () => {
  beforeEach(() => {
    $connection.set({ mode: 'local' } as never)
    $projectTree.set([])
    $sessions.set([])
    $pinnedSessionIds.set([])
    $removedSessionIds.set(new Set())
    $sidebarShowAllSessions.set(false)
    vi.clearAllMocks()
  })

  afterEach(() => {
    $sidebarShowAllSessions.set(false)
  })

  it('sends per_project_limit=25 on projects.tree and limit=25 on projects.project_sessions only when gateway advertises capability', async () => {
    const calls: Array<{ method: string; params: Record<string, unknown> }> = []
    const pagedGateway = {
      projectSessionsPaging: true,
      request: vi.fn(async (method: string, params: Record<string, unknown>) => {
        calls.push({ method, params })
        if (method === 'projects.tree') {
          return { active_id: null, projects: [makePagedTreeNode(25, 80)], scoped_session_ids: [] }
        }
        return { project: makePagedTreeNode(25, 80) }
      }),
      waitForCapabilities: vi.fn(async () => {})
    }
    gatewayMock.activeGateway.mockReturnValue(pagedGateway)
    gatewayMock.ensureActiveGatewayOpen.mockResolvedValue(pagedGateway)

    $sidebarShowAllSessions.set(true)
    $pinnedSessionIds.set(['pin-old'])

    await refreshProjectTree()
    expect(calls[0]).toEqual({
      method: 'projects.tree',
      params: { per_project_limit: 25, pinned_ids: ['pin-old'], profile: 'default' }
    })

    await fetchProjectSessions('p_big')
    expect(calls[1]).toEqual({
      method: 'projects.project_sessions',
      params: { limit: 25, pinned_ids: ['pin-old'], profile: 'default', project_id: 'p_big' }
    })
  })

  it('keeps legacy unpaged params when gateway does not advertise projectSessionsPaging', async () => {
    const calls: Array<{ method: string; params: Record<string, unknown> }> = []
    const legacyGateway = {
      projectSessionsPaging: false,
      request: vi.fn(async (method: string, params: Record<string, unknown>) => {
        calls.push({ method, params })
        if (method === 'projects.tree') {
          return { active_id: null, projects: [makePagedTreeNode(3, 80)], scoped_session_ids: [] }
        }
        return { project: makePagedTreeNode(80, 80) }
      })
    }
    gatewayMock.activeGateway.mockReturnValue(legacyGateway)
    gatewayMock.ensureActiveGatewayOpen.mockResolvedValue(legacyGateway)

    await refreshProjectTree()
    expect(calls[0]).toEqual({ method: 'projects.tree', params: { preview_limit: 3, profile: 'default' } })

    await fetchProjectSessions('p_big')
    expect(calls[1]).toEqual({ method: 'projects.project_sessions', params: { profile: 'default', project_id: 'p_big' } })
  })

  it('preserves exact sessionCount across excludeProjectSessions, overlayLiveLanes, and renameProjectSessions on paged trees', () => {
    const paged = {
      ...makePagedTreeNode(25, 80),
      hasMore: true,
      nextCursor: 'cur-1'
    } as SidebarProjectTree

    const afterExclude = excludeProjectSessions(paged, s => s.id === 's-80')
    expect(afterExclude.sessionCount).toBe(79)
    expect(afterExclude.repos[0].sessionCount).toBe(79)

    const brandNew = makeSession('s-81', 1_700_005_000)
    const overlaid = overlayLiveLanes(paged, [brandNew])
    expect(overlaid.sessionCount).toBe(81)
    expect(overlaid.repos[0].sessionCount).toBe(81)

    $projectTree.set([paged])
    applyRenamedSessionTitle('s-80', 'Renamed 80')
    expect($projectTree.get()[0].sessionCount).toBe(80)
  })

  it('resolves explicit session.project_id in liveSessionProjectId even when the session is outside the first 25', () => {
    const explicitProject = {
      archived: false,
      board_slug: null,
      color: null,
      created_at: 1,
      description: null,
      folders: [],
      icon: null,
      id: 'p_big',
      name: 'Big Project',
      primary_path: null,
      slug: 'big'
    }
    const oldSession = makeSession('s-01', 1_700_000_010, { cwd: null, project_id: 'p_big' })
    expect(liveSessionProjectId(oldSession, [explicitProject], new Map())).toBe('p_big')
  })

  it('merges older cursor pages and fresh page-1 heads without duplicates or collapsing loaded depth', () => {
    const page1 = {
      ...makePagedTreeNode(25, 60),
      hasMore: true,
      nextCursor: 'cur-1'
    }
    const page2Rows = Array.from({ length: 25 }, (_, idx) => makeSession(`s-${35 - idx}`, 1_700_000_000 + (35 - idx) * 10))
    const page2: SidebarProjectTree = {
      ...page1,
      hasMore: true,
      nextCursor: 'cur-2',
      repos: [{ ...page1.repos[0], groups: [{ ...page1.repos[0].groups[0], sessions: page2Rows }] }],
      sessionIds: page2Rows.map(r => r.id)
    }

    const merged = mergePagedProjectTreePage(page1, page2)
    expect(merged.repos[0].groups[0].sessions.length).toBe(50)
    expect(merged.nextCursor).toBe('cur-2')
    expect(merged.hasMore).toBe(true)

    // New chat arrives -> fresh page 1 has 25 rows including s-61, total 61.
    const freshRows = Array.from({ length: 25 }, (_, idx) => makeSession(`s-${61 - idx}`, 1_700_000_000 + (61 - idx) * 10))
    const freshHead: SidebarProjectTree = {
      ...page1,
      hasMore: true,
      nextCursor: 'cur-fresh',
      repos: [{ ...page1.repos[0], groups: [{ ...page1.repos[0].groups[0], sessions: freshRows }], sessionCount: 61 }],
      sessionCount: 61,
      sessionIds: freshRows.map(r => r.id)
    }

    const afterHead = mergePagedProjectHead(merged, freshHead)
    expect(afterHead.repos[0].groups[0].sessions.length).toBe(51)
    expect(afterHead.repos[0].groups[0].sessions[0].id).toBe('s-61')
    expect(afterHead.nextCursor).toBe('cur-2')
    expect(afterHead.hasMore).toBe(true)
  })
})

describe('store/portal-projects S4 paged count and shelf preservation', () => {
  const owner = { connectionId: 'local', profile: 'default' }
  const project: PortalProject = {
    archived: false,
    backend: true,
    createdAt: 1,
    id: 'p_big',
    name: 'Big',
    path: '/repo'
  }

  beforeEach(() => {
    $portalProjectSessions.set({})
    $portalAgentProjects.set({
      [agentSidebarKey(owner)]: { projects: [project], sessionProject: {} }
    })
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

  it('syncPortalAgentProjects + loadMorePortalProjectSessions walks pages without duplicates even when a new chat arrives mid-scroll', async () => {
    vi.clearAllMocks()
    $connection.set({ mode: 'local' } as never)
    $pinnedSessionIds.set(['pin-portal-old'])
    gatewayMock.gatewayRouteState.mockReturnValue({
      gateway: { projectSessionsPaging: true, waitForCapabilities: async () => {} },
      open: true
    })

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

  it('clips older $sessions rows behind the 25-row page tail in both Portal and Workspace overlays without double-counting', () => {
    const owner = { connectionId: 'local', profile: 'default' }
    const project: PortalProject = { backend: true, createdAt: 1, id: 'p_clip', name: 'Clip', path: '/repo' }
    $portalAgentProjects.set({ [agentSidebarKey(owner)]: { projects: [project], sessionProject: {} } })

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
      project,
      removedIds: new Set(),
      searching: false
    })

    // Only brandNew + 25 page1 + runningOld appear (olderFromFlatList stays behind "Load older")
    // and badge is 85 + 1 brandNew = 86 (NOT 85 + 26!).
    expect(portalView.sessions.map(s => s.id)).toContain('s-86')
    expect(portalView.sessions.map(s => s.id)).toContain('s-61')
    expect(portalView.sessions.map(s => s.id)).toContain('s-05')
    expect(portalView.sessions.map(s => s.id)).not.toContain('s-60')
    expect(portalView.sessions).toHaveLength(27)
    expect(portalView.count).toBe(86)

    // Same invariant for Classic/Workspace overlayLiveLanes.
    const workspaceTree: SidebarProjectTree = {
      hasMore: true,
      id: 'p_clip',
      isAuto: false,
      label: 'Clip',
      nextCursor: 'cur-1',
      path: '/repo',
      repos: [
        {
          groups: [{ id: '/repo::branch::main', isMain: true, label: 'main', path: '/repo', sessions: page1 }],
          id: '/repo',
          label: 'repo',
          path: '/repo',
          sessionCount: 85
        }
      ],
      sessionCount: 85,
      sessionIds: [...page1.map(s => s.id), runningOld.id],
      shelfSessions: [runningOld]
    }
    const overlaid = overlayLiveLanes(workspaceTree, flat50)
    const laneIds = overlaid.repos[0].groups[0].sessions.map(s => s.id)
    expect(laneIds).toContain('s-86')
    expect(laneIds).toContain('s-61')
    expect(laneIds).toContain('s-05')
    expect(laneIds).not.toContain('s-60')
    expect(laneIds).toHaveLength(27)
    expect(overlaid.sessionCount).toBe(86)
  })

  it('drops removed older-page chats across tree refreshes even after tombstones clear, and drops stale tails on external shrinkage', () => {
    const owner = { connectionId: 'local', profile: 'default' }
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

    // Delete a page-2 chat (`s-20`), then simulate applyProjectTreePayload clearing the tombstone
    // before the next projects.tree refresh arrives.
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

    // Now simulate an EXTERNAL deletion (no local tombstone): sessionCount drops 59 -> 58.
    // Because we cannot tell which older page row vanished, stale tail is dropped and cursor resets to page 1.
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

  it('resets to fresh page 1 + fresh cursor when >=25 new chats arrive with zero overlap (no permanent gap)', () => {
    const owner = { connectionId: 'local', profile: 'default' }
    const oldPage1 = Array.from({ length: 25 }, (_, i) => makeSession(`s-${50 - i}`, 1_700_000_000 + (50 - i) * 10))
    const oldPage2 = Array.from({ length: 25 }, (_, i) => makeSession(`s-${25 - i}`, 1_700_000_000 + (25 - i) * 10))
    // 26 brand-new chats (#76..#51) arrive -> fresh page 1 holds #76..#52 (#51 is NOT in freshPage1 or oldPage1!).
    const burstPage1 = Array.from({ length: 25 }, (_, i) => makeSession(`s-${76 - i}`, 1_700_000_000 + (76 - i) * 10))

    // Portal path: both applyBackendProjectTreeCounts and setPortalProjectSessionsLoaded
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

    // Same check on setPortalProjectSessionsLoaded path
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

    // Workspace path: mergePagedProjectHead must also reset instead of stitching a gapped tail
    const existingTree: SidebarProjectTree = {
      hasMore: true,
      id: 'p_gap',
      isAuto: false,
      label: 'Gap',
      nextCursor: 'cur-old-2',
      path: '/repo',
      repos: [
        {
          groups: [{ id: '/repo::branch::main', isMain: true, label: 'main', path: '/repo', sessions: [...oldPage1, ...oldPage2] }],
          id: '/repo',
          label: 'repo',
          path: '/repo',
          sessionCount: 60
        }
      ],
      sessionCount: 60,
      sessionIds: [...oldPage1, ...oldPage2].map(r => r.id)
    }
    const burstTree: SidebarProjectTree = {
      hasMore: true,
      id: 'p_gap',
      isAuto: false,
      label: 'Gap',
      nextCursor: 'cur-burst-1',
      path: '/repo',
      repos: [
        {
          groups: [{ id: '/repo::branch::main', isMain: true, label: 'main', path: '/repo', sessions: burstPage1 }],
          id: '/repo',
          label: 'repo',
          path: '/repo',
          sessionCount: 86
        }
      ],
      sessionCount: 86,
      sessionIds: burstPage1.map(r => r.id)
    }
    const merged = mergePagedProjectHead(existingTree, burstTree)
    expect(merged.repos[0].groups[0].sessions).toHaveLength(25)
    expect(merged.nextCursor).toBe('cur-burst-1')
    expect(merged.hasMore).toBe(true)
  })

  it('deduplicates a moved chat across worktree/branch lanes during paged merges (no duplicate across groups)', () => {
    const movedInMain = makeSession('s-moved', 1_700_000_500, { cwd: '/repo', git_branch: 'main' })
    const movedInWt = makeSession('s-moved', 1_700_000_600, { cwd: '/repo/.worktrees/feat', git_branch: 'feat' })
    const stayMain = makeSession('s-stay', 1_700_000_400, { cwd: '/repo', git_branch: 'main' })
    const olderMain = makeSession('s-older', 1_700_000_100, { cwd: '/repo', git_branch: 'main' })

    const existing: SidebarProjectTree = {
      hasMore: true,
      id: 'p_wt',
      isAuto: false,
      label: 'WT',
      nextCursor: 'cur-2',
      path: '/repo',
      repos: [
        {
          groups: [
            {
              id: '/repo::branch::main',
              isMain: true,
              label: 'main',
              path: '/repo',
              sessions: [movedInMain, stayMain, olderMain]
            }
          ],
          id: '/repo',
          label: 'repo',
          path: '/repo',
          sessionCount: 4
        }
      ],
      sessionCount: 4,
      sessionIds: ['s-moved', 's-stay', 's-older']
    }

    // Fresh head moves `s-moved` into worktree `feat`, keeping `s-stay` in `main` (overlap with existing).
    const freshHead: SidebarProjectTree = {
      hasMore: true,
      id: 'p_wt',
      isAuto: false,
      label: 'WT',
      nextCursor: 'cur-1',
      path: '/repo',
      repos: [
        {
          groups: [
            {
              id: '/repo::branch::main',
              isMain: true,
              label: 'main',
              path: '/repo',
              sessions: [stayMain]
            },
            {
              id: '/repo/.worktrees/feat',
              isMain: false,
              label: 'feat',
              path: '/repo/.worktrees/feat',
              sessions: [movedInWt]
            }
          ],
          id: '/repo',
          label: 'repo',
          path: '/repo',
          sessionCount: 4
        }
      ],
      sessionCount: 4,
      sessionIds: ['s-moved', 's-stay']
    }

    const merged = mergePagedProjectHead(existing, freshHead)
    const mainGroup = merged.repos[0].groups.find(g => g.id === '/repo::branch::main')!
    const featGroup = merged.repos[0].groups.find(g => g.id === '/repo/.worktrees/feat')!
    expect(featGroup.sessions.map(s => s.id)).toEqual(['s-moved'])
    expect(mainGroup.sessions.map(s => s.id)).toEqual(['s-stay', 's-older'])
  })

  it('keeps matching older live rows behind page-1 tail when a status filter is active', () => {
    const project: PortalProject = {
      archived: false,
      backend: true,
      createdAt: 1,
      id: 'p_filter',
      name: 'Filter',
      path: '/repo'
    }
    const page1 = Array.from({ length: 25 }, (_, i) => makeSession(`s-${60 - i}`, 1_700_000_000 + (60 - i) * 10))
    const olderMatch = makeSession('s-20', 1_700_000_000 + 20 * 10)
    const owner = { connectionId: 'local', profile: 'default' }
    const key = portalProjectCacheKey(owner, 'p_filter')

    setPortalProjectSessionsLoaded(owner, 'p_filter', page1, page1.map(r => r.id), 60, {
      hasMore: true,
      nextCursor: 'cur-1',
      shelfSessions: []
    })

    // Status filter matches only older chat `s-20` (already in the flat live window, behind page 1 tail).
    const view = mergePortalProjectView({
      agentProjects: { projects: [project], sessionProject: {} },
      allAgentSessionsById: new Map([...page1, olderMatch].map(r => [r.id, r])),
      archivedIds: new Set(),
      backendEntry: $portalProjectSessions.get()[key],
      filtering: true,
      filterSession: row => row.id === 's-20',
      isPinned: () => false,
      loadedProjectSessions: [olderMatch],
      owner,
      project,
      removedIds: new Set(),
      searching: false
    })

    expect(view.sessions.map(r => r.id)).toEqual(['s-20'])
    expect(view.hasMore).toBe(true)
  })

  it('ignores stale Load older replies when nextCursor rotated during a concurrent head refresh (A2)', () => {
    const owner = { connectionId: 'local', profile: 'default' }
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

    // Head refresh arrives mid-flight and rotates cursor to cur-61-37 (chat #36 is now off page 1).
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

    // Late reply for old cur-60-36 must be rejected so chat #36 is not skipped.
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

  it('uses project-wide pre-shelf (ts, id) pageTail across repos and equal-timestamp rows (A3)', () => {
    const tailRow = makeSession('s-m', 1_700_001_000, { cwd: '/repo-a' })
    const newerRow = makeSession('s-z', 1_700_002_000, { cwd: '/repo-a' })
    const deepRunning = makeSession('s-deep-run', 1_700_000_100, { cwd: '/repo-a', is_active: true })
    const sameTsOlder = makeSession('s-a', 1_700_001_000, { cwd: '/repo-a' })
    const repoBOlder = makeSession('s-b-old', 1_700_000_500, { cwd: '/repo-b' })

    const project: SidebarProjectTree = {
      hasMore: true,
      id: 'p_multi',
      isAuto: false,
      label: 'Multi',
      nextCursor: 'cur-1',
      path: '/repo-a',
      repos: [
        {
          groups: [{ id: '/repo-a::branch::main', isMain: true, label: 'main', path: '/repo-a', sessions: [newerRow, tailRow] }],
          id: '/repo-a',
          label: 'repo-a',
          path: '/repo-a',
          sessionCount: 40
        },
        {
          groups: [],
          id: '/repo-b',
          label: 'repo-b',
          path: '/repo-b',
          sessionCount: 10
        }
      ],
      sessionCount: 50,
      sessionIds: [newerRow.id, tailRow.id, deepRunning.id],
      shelfSessions: [deepRunning]
    }

    const overlaid = overlayLiveLanes(project, [sameTsOlder, repoBOlder])
    const repoAIds = overlaid.repos[0].groups.flatMap(g => g.sessions.map(s => s.id))
    const repoBIds = overlaid.repos[1].groups.flatMap(g => g.sessions.map(s => s.id))

    expect(repoAIds).toContain('s-deep-run')
    expect(repoAIds).not.toContain('s-a')
    expect(repoBIds).toEqual([])
    expect(overlaid.pageTail).toEqual({ id: 's-m', ts: 1_700_001_000 })

    // Overview node (empty lanes while drill-in is pending) derives pageTail from previewSessions.
    const overviewNode: SidebarProjectTree = {
      hasMore: true,
      id: 'p_overview',
      isAuto: false,
      label: 'Overview',
      nextCursor: 'cur-1',
      path: '/repo-a',
      previewSessions: [newerRow, tailRow],
      repos: [{ groups: [], id: '/repo-a', label: 'repo-a', path: '/repo-a', sessionCount: 40 }],
      sessionCount: 40,
      sessionIds: [newerRow.id, tailRow.id]
    }
    expect(computeProjectPageTail(overviewNode)).toEqual({ id: 's-m', ts: 1_700_001_000 })
    const overviewOverlaid = overlayLiveLanes(overviewNode, [sameTsOlder])
    expect(overviewOverlaid.repos[0].groups.flatMap(g => g.sessions.map(s => s.id))).not.toContain('s-a')
  })

  it('retains authoritative backend total minus exclusions on the final paged response without double-counting mid-scroll live rows (A4)', () => {
    const project: PortalProject = {
      archived: false,
      backend: true,
      createdAt: 1,
      id: 'p_final',
      name: 'Final',
      path: '/repo'
    }
    const owner = { connectionId: 'local', profile: 'default' }
    const walked85 = Array.from({ length: 85 }, (_, i) => makeSession(`s-${85 - i}`, 1_700_000_000 + (85 - i) * 10))
    const midScroll1 = makeSession('s-86', 1_700_000_000 + 86 * 10)
    const midScroll2 = makeSession('s-87', 1_700_000_000 + 87 * 10)
    const key = portalProjectCacheKey(owner, 'p_final')

    // Walked 85 rows; final cursor read rebuilt snapshot reporting 87 total (including midScroll1 & midScroll2)
    // and 1 chat (`s-1`) is pinned. Even with midScroll1 & midScroll2 present in loadedProjectSessions,
    // count must be 86 (87 - 1), NOT 88.
    setPortalProjectSessionsLoaded(owner, 'p_final', walked85, walked85.map(r => r.id), 87, {
      hasMore: false,
      nextCursor: null,
      shelfSessions: []
    })

    const allLive = [midScroll2, midScroll1, ...walked85]
    const view = mergePortalProjectView({
      agentProjects: { projects: [project], sessionProject: {} },
      allAgentSessionsById: new Map(allLive.map(r => [r.id, r])),
      archivedIds: new Set(),
      backendEntry: $portalProjectSessions.get()[key],
      isPinned: id => id === 's-1',
      loadedProjectSessions: allLive.filter(r => r.id !== 's-1'),
      owner,
      project,
      removedIds: new Set(),
      searching: false
    })

    expect(view.hasMore).toBe(false)
    expect(view.count).toBe(86)
  })

  it('retains Home/auto-project shelf rows for Portal Working filter, cleans them on profile rename/delete, and blocks pin-hint bleed across mismatched scopes (A5, A6, A9)', async () => {
    gatewayMock.requestGatewayForAgent.mockReset()
    gatewayMock.activeGatewayConnectionId.mockReturnValue('local')
    gatewayMock.gatewayRouteState.mockReturnValue({
      gateway: { projectSessionsPaging: true, waitForCapabilities: async () => undefined },
      open: true
    })
    $connection.set({ mode: 'local' } as never)
    $pinnedSessionIds.set(['local-pin-secret'])
    $portalNonExplicitShelfSessions.set({})

    const remoteOwner = { connectionId: 'remote-b', profile: 'default' }
    const homeRunning = makeSession('home-run-1', 1_700_000_010, { is_active: true })
    const autoRunning = makeSession('auto-run-1', 1_700_000_020, { is_active: true })

    gatewayMock.requestGatewayForAgent.mockImplementation(async (_conn: unknown, _prof: unknown, method: string) => {
      if (method === 'projects.list') {
        return { projects: [{ folders: ['/repo'], id: 'p_exp', name: 'Explicit' }] }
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
            },
            {
              hasMore: true,
              id: 'p_exp',
              isAuto: false,
              label: 'Explicit',
              nextCursor: 'c-e',
              previewSessions: [],
              repos: [],
              sessionCount: 30,
              sessionIds: [],
              shelfSessions: []
            }
          ]
        }
      }

      if (method === 'projects.project_sessions') {
        return {
          project: {
            hasMore: false,
            id: 'p_exp',
            isAuto: false,
            label: 'Explicit',
            nextCursor: null,
            repos: [],
            sessionCount: 0,
            sessionIds: [],
            shelfSessions: []
          }
        }
      }

      return {}
    })

    await syncPortalAgentProjects(remoteOwner)
    await fetchPortalProjectSessions(remoteOwner, 'p_exp', { force: true })

    // A5: Home + auto-project shelf rows are retained, tagged, AND match the Working status filter
    // even when dotStates has no local entry for those deep leased chats.
    const extraShelf = Object.values($portalNonExplicitShelfSessions.get()).flat()
    expect(extraShelf.map(r => r.id).sort()).toEqual(['auto-run-1', 'home-run-1'])
    expect(extraShelf.every(r => r.connection_id === 'remote-b')).toBe(true)
    const filteredWorking = filterPortalSessions(extraShelf, ['working'], {})
    expect(filteredWorking.map(r => r.id).sort()).toEqual(['auto-run-1', 'home-run-1'])

    // A6: Non-foreground connection 'remote-b' never received local foreground pinned_ids.
    const treeCall = gatewayMock.requestGatewayForAgent.mock.calls.find(
      call => call[0] === 'remote-b' && call[2] === 'projects.tree'
    )
    const drillCall = gatewayMock.requestGatewayForAgent.mock.calls.find(
      call => call[0] === 'remote-b' && call[2] === 'projects.project_sessions'
    )
    expect(treeCall?.[3]).not.toHaveProperty('pinned_ids')
    expect(drillCall?.[3]).not.toHaveProperty('pinned_ids')

    // Null descriptor (e.g. reconnect retaining prior pin storage scope) must omit pinned_ids on both paths.
    $connection.set(null)
    gatewayMock.requestGatewayForAgent.mockClear()
    await syncPortalAgentProjects({ connectionId: 'local', profile: 'default' })
    const nullPortalTreeCall = gatewayMock.requestGatewayForAgent.mock.calls.find(call => call[2] === 'projects.tree')
    expect(nullPortalTreeCall?.[3]).not.toHaveProperty('pinned_ids')

    const localGw = {
      projectSessionsPaging: true,
      request: vi.fn().mockResolvedValue({ active_id: null, projects: [], scoped_session_ids: [] }),
      waitForCapabilities: async () => undefined
    }
    gatewayMock.activeGateway.mockReturnValue(localGw)
    gatewayMock.ensureActiveGatewayOpen.mockResolvedValue(localGw)
    await refreshProjectTree()
    const nullWorkspaceTreeCall = localGw.request.mock.calls.find(call => call[0] === 'projects.tree')
    expect(nullWorkspaceTreeCall?.[1]).not.toHaveProperty('pinned_ids')

    // Retained-primary socket mismatch: $connection says remote-a while activeSocket is local -> omit hints.
    $connection.set({ baseUrl: 'https://remote-a', connectionId: 'remote-a', mode: 'remote' } as never)
    gatewayMock.requestGatewayForAgent.mockClear()
    await syncPortalAgentProjects({ connectionId: 'local', profile: 'default' })
    const mismatchedCall = gatewayMock.requestGatewayForAgent.mock.calls.find(call => call[2] === 'projects.tree')
    expect(mismatchedCall?.[3]).not.toHaveProperty('pinned_ids')

    // Aligned local foreground descriptor + socket sends local pin hints.
    $connection.set({ mode: 'local' } as never)
    gatewayMock.requestGatewayForAgent.mockClear()
    await syncPortalAgentProjects({ connectionId: 'local', profile: 'default' })
    const localTreeCall = gatewayMock.requestGatewayForAgent.mock.calls.find(
      call => call[0] === 'local' && call[2] === 'projects.tree'
    )
    expect(localTreeCall?.[3]).toMatchObject({ pinned_ids: ['local-pin-secret'] })

    // A9: Deleting or renaming a profile with ONLY non-explicit shelf rows (no explicit projects) drops its cache.
    const orphanOwner = { connectionId: 'local', profile: 'ephemeral' }
    setPortalNonExplicitShelfSessions(orphanOwner, [homeRunning])
    expect($portalNonExplicitShelfSessions.get()[agentSidebarKey(orphanOwner)]).toHaveLength(1)
    dropPortalAgentProjects(orphanOwner)
    expect($portalNonExplicitShelfSessions.get()[agentSidebarKey(orphanOwner)]).toBeUndefined()

    const renamedFrom = { connectionId: 'local', profile: 'old-name' }
    const renamedTo = { connectionId: 'local', profile: 'new-name' }
    setPortalNonExplicitShelfSessions(renamedFrom, [autoRunning])
    rekeyPortalAgentProjects(renamedFrom, renamedTo)
    expect($portalNonExplicitShelfSessions.get()[agentSidebarKey(renamedFrom)]).toBeUndefined()
    $connection.set(null)
  })
})
