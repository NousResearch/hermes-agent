// @vitest-environment jsdom
import { JsonRpcRequestChannel, type JsonRpcTransport } from '@hermes/shared/json-rpc-channel'
import { atom } from 'nanostores'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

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
import { $removedSessionIds } from '@/store/session-removal'
import type { SessionInfo } from '@/types/hermes'

const gatewayMock = vi.hoisted(() => ({
  activeGateway: vi.fn(),
  activeGatewayConnectionId: vi.fn<() => null | string>(() => 'local'),
  ensureActiveGatewayOpen: vi.fn(),
  isActivePrimary: vi.fn(() => true)
}))

vi.mock('@/store/gateway', () => ({
  $gateway: atom({}),
  activeGateway: gatewayMock.activeGateway,
  activeGatewayConnectionId: gatewayMock.activeGatewayConnectionId,
  ensureActiveGatewayOpen: gatewayMock.ensureActiveGatewayOpen,
  isActivePrimary: gatewayMock.isActivePrimary
}))

vi.mock('@/store/profile', async importOriginal => {
  const actual = await importOriginal<Record<string, unknown>>()
  return {
    ...actual,
    $activeGatewayProfile: atom('default'),
    $profileScope: atom('default')
  }
})

import { $projectTree, applyRenamedSessionTitle, fetchProjectSessions, refreshProjectTree } from '@/store/projects'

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

function makePagedTreeNode(
  count: number,
  total: number,
  overrides: Partial<SidebarProjectTree> = {}
): SidebarProjectTree {
  const rows = Array.from({ length: count }, (_, idx) =>
    makeSession(`s-${total - idx}`, 1_700_000_000 + (total - idx) * 10)
  )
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

describe('store/projects S4 capability gate and workspace paging', () => {
  beforeEach(() => {
    $connection.set({ mode: 'local' } as never)
    $projectTree.set([])
    $sessions.set([])
    $pinnedSessionIds.set([])
    $removedSessionIds.set(new Set())
    $sidebarShowAllSessions.set(false)
    vi.clearAllMocks()
    gatewayMock.activeGatewayConnectionId.mockReturnValue('local')
  })

  afterEach(() => {
    $sidebarShowAllSessions.set(false)
    $connection.set(null)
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
    expect(calls[1]).toEqual({
      method: 'projects.project_sessions',
      params: { profile: 'default', project_id: 'p_big' }
    })
  })

  it('omits pinned_ids on workspace requests when $connection is null or disagrees with active socket', async () => {
    const localGw = {
      projectSessionsPaging: true,
      request: vi.fn().mockResolvedValue({ active_id: null, projects: [], scoped_session_ids: [] }),
      waitForCapabilities: async () => undefined
    }
    gatewayMock.activeGateway.mockReturnValue(localGw)
    gatewayMock.ensureActiveGatewayOpen.mockResolvedValue(localGw)
    $pinnedSessionIds.set(['local-pin-secret'])

    $connection.set(null)
    await refreshProjectTree()
    expect(localGw.request.mock.calls.at(-1)?.[1]).not.toHaveProperty('pinned_ids')

    $connection.set({ baseUrl: 'https://remote-a', connectionId: 'remote-a', mode: 'remote' } as never)
    await refreshProjectTree()
    expect(localGw.request.mock.calls.at(-1)?.[1]).not.toHaveProperty('pinned_ids')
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
    const page2Rows = Array.from({ length: 25 }, (_, idx) =>
      makeSession(`s-${35 - idx}`, 1_700_000_000 + (35 - idx) * 10)
    )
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
    const freshRows = Array.from({ length: 25 }, (_, idx) =>
      makeSession(`s-${61 - idx}`, 1_700_000_000 + (61 - idx) * 10)
    )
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

  it('clips older $sessions rows behind the 25-row page tail in Workspace overlayLiveLanes without double-counting', () => {
    const page1 = Array.from({ length: 25 }, (_, i) =>
      makeSession(`s-${85 - i}`, 1_700_000_000 + (85 - i) * 10, { project_id: 'p_clip' })
    )
    const olderFromFlatList = Array.from({ length: 25 }, (_, i) =>
      makeSession(`s-${60 - i}`, 1_700_000_000 + (60 - i) * 10, { project_id: 'p_clip' })
    )
    const brandNew = makeSession('s-86', 1_700_000_000 + 860, { project_id: 'p_clip' })
    const runningOld = makeSession('s-05', 1_700_000_050, { is_active: true, project_id: 'p_clip' })
    const flat50 = [brandNew, ...page1, ...olderFromFlatList]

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

  it('resets mergePagedProjectHead to fresh page 1 + fresh cursor when >=25 new chats arrive with zero overlap', () => {
    const oldPage1 = Array.from({ length: 25 }, (_, i) => makeSession(`s-${50 - i}`, 1_700_000_000 + (50 - i) * 10))
    const oldPage2 = Array.from({ length: 25 }, (_, i) => makeSession(`s-${25 - i}`, 1_700_000_000 + (25 - i) * 10))
    const burstPage1 = Array.from({ length: 25 }, (_, i) => makeSession(`s-${76 - i}`, 1_700_000_000 + (76 - i) * 10))

    const existingTree: SidebarProjectTree = {
      hasMore: true,
      id: 'p_gap',
      isAuto: false,
      label: 'Gap',
      nextCursor: 'cur-old-2',
      path: '/repo',
      repos: [
        {
          groups: [
            {
              id: '/repo::branch::main',
              isMain: true,
              label: 'main',
              path: '/repo',
              sessions: [...oldPage1, ...oldPage2]
            }
          ],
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

  it.each([
    ['takes the page cursor where an unpaged list ended short', 3, 'cur-1'],
    ['offers nothing more below a whole unpaged list', 4, null]
  ])('%s', (_case, listed, nextCursor) => {
    const rows = [4, 3, 2, 1].map(at => makeSession(`s-${at}`, 1_700_000_000 + at, { cwd: '/repo' }))
    const tree = (count: number): SidebarProjectTree => ({
      id: 'p_short',
      isAuto: false,
      label: 'Short',
      path: '/repo',
      repos: [
        {
          groups: [{ id: 'main', isMain: true, label: 'main', path: '/repo', sessions: rows.slice(0, count) }],
          id: '/repo',
          label: 'repo',
          path: '/repo',
          sessionCount: count
        }
      ],
      sessionCount: count
    })

    const merged = mergePagedProjectHead(tree(listed), {
      ...tree(2),
      hasMore: true,
      nextCursor: 'cur-1',
      sessionCount: 4
    })
    expect(merged.repos[0].groups[0].sessions).toHaveLength(listed)
    expect(merged).toMatchObject({ hasMore: nextCursor !== null, nextCursor })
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
          groups: [
            { id: '/repo-a::branch::main', isMain: true, label: 'main', path: '/repo-a', sessions: [newerRow, tailRow] }
          ],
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

  it('does not treat 300s is_active rows as running shelf or unclipped live rows (#175950)', () => {
    const tailRow = makeSession('s-m', 1_700_001_000, { cwd: '/repo-a' })
    const newerRow = makeSession('s-z', 1_700_002_000, { cwd: '/repo-a' })
    const pinnedNotRunning = makeSession('s-pin-idle', 1_700_000_100, {
      cwd: '/repo-a',
      is_active: true,
      is_running: false,
      pinned: true
    })
    const olderFinishedActive = makeSession('s-old-finished', 1_700_000_500, {
      cwd: '/repo-a',
      is_active: true
    })

    const project: SidebarProjectTree = {
      hasMore: true,
      id: 'p_idle',
      isAuto: false,
      label: 'IdleShelf',
      nextCursor: 'cur-1',
      path: '/repo-a',
      repos: [
        {
          groups: [
            { id: '/repo-a::branch::main', isMain: true, label: 'main', path: '/repo-a', sessions: [newerRow, tailRow] }
          ],
          id: '/repo-a',
          label: 'repo-a',
          path: '/repo-a',
          sessionCount: 40
        }
      ],
      sessionCount: 40,
      sessionIds: [newerRow.id, tailRow.id, pinnedNotRunning.id],
      shelfSessions: [pinnedNotRunning]
    }

    const overlaid = overlayLiveLanes(project, [olderFinishedActive])
    const ids = overlaid.repos[0].groups.flatMap(g => g.sessions.map(s => s.id))
    expect(ids).toEqual(['s-z', 's-m'])
  })
})
