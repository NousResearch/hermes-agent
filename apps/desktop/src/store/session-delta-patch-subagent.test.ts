import { beforeEach, describe, expect, it, vi } from 'vitest'

import type * as HermesApi from '@/hermes'
import type { SessionInfo } from '@/hermes'
import { $projectTree } from '@/store/projects'
import {
  $sessionProfilesUsage,
  $sessions,
  setCronSessions,
  setMessagingSessions,
  setSessionProfilesUsage,
  setSessions
} from '@/store/session'
import { $removedSessionIds } from '@/store/session-removal'
import { $archivedSessions } from '@/store/sidebar-archive'

const getSessionMock = vi.fn<(...args: [string, object?]) => Promise<SessionInfo & { show_subagents?: boolean }>>()

vi.mock('@/hermes', async importOriginal => {
  const actual = await importOriginal<typeof HermesApi>()

  return {
    ...actual,
    getSession: (...args: [string, object?]) => getSessionMock(...args)
  }
})
import { applySessionsChangeDelta, clearHiddenSubagentDeltaCache } from './session-delta-patch'

function makeSession(overrides: Partial<SessionInfo> & { id: string }): SessionInfo {
  return {
    archived: false,
    ended_at: null,
    input_tokens: 0,
    is_active: true,
    last_active: 1000,
    message_count: 2,
    model: 'claude',
    output_tokens: 0,
    pinned: false,
    preview: 'Initial preview',
    profile: 'default',
    source: 'desktop',
    started_at: 1000,
    title: 'Initial title',
    tool_call_count: 0,
    ...overrides
  }
}

describe('applySessionsChangeDelta subagent delegation', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    getSessionMock.mockReset()
    clearHiddenSubagentDeltaCache()
    setSessions([])
    setMessagingSessions([])
    setCronSessions([])
    $projectTree.set([])
    $removedSessionIds.set(new Set())
    $archivedSessions.set([])
  })

  it('skips full refresh for subagent deltas with parent_session_id, updates in place when show_subagents is on, and keeps full refresh for real child chats', async () => {
    // Default (show_subagents off): subagent delta with parent_session_id never triggers full refresh.
    getSessionMock.mockResolvedValueOnce(
      makeSession({
        id: 'sub-hidden',
        last_active: 2100,
        message_count: 3,
        parent_session_id: 'parent-1',
        source: 'subagent',
        title: 'Background worker'
      })
    )
    const hiddenResult = await applySessionsChangeDelta(
      [
        {
          connectionId: null,
          deletedIds: new Set(),
          fullRefresh: false,
          profile: 'default',
          sessionIds: new Set(['sub-hidden']),
          treeChanged: false
        }
      ],
      'local'
    )
    expect(hiddenResult).toEqual({
      fallbackToFullRefresh: false,
      needsProjectTreeRefresh: false,
      stalePortalProjects: [],
      touchedArchived: false
    })
    expect($sessions.get()).toEqual([])

    // show_subagents on: subagent delta upserts into $sessions in place without full refresh.
    getSessionMock.mockResolvedValueOnce({
      ...makeSession({
        id: 'sub-visible',
        last_active: 2200,
        message_count: 4,
        parent_session_id: 'parent-1',
        source: 'subagent',
        title: 'Visible worker'
      }),
      show_subagents: true
    })
    const visibleResult = await applySessionsChangeDelta(
      [
        {
          connectionId: null,
          deletedIds: new Set(),
          fullRefresh: false,
          profile: 'default',
          sessionIds: new Set(['sub-visible']),
          treeChanged: false
        }
      ],
      'local'
    )
    expect(visibleResult.fallbackToFullRefresh).toBe(false)
    expect($sessions.get().map(r => r.id)).toEqual(['sub-visible'])

    // Conversational child (non-worker source with parent_session_id) still triggers full refresh.
    getSessionMock.mockResolvedValueOnce(
      makeSession({
        id: 'child-chat',
        last_active: 2300,
        message_count: 2,
        parent_session_id: 'parent-1',
        source: 'desktop',
        title: 'Rotated chat'
      })
    )
    const childResult = await applySessionsChangeDelta(
      [
        {
          connectionId: null,
          deletedIds: new Set(),
          fullRefresh: false,
          profile: 'default',
          sessionIds: new Set(['child-chat']),
          treeChanged: false
        }
      ],
      'local'
    )
    expect(childResult.fallbackToFullRefresh).toBe(true)
  })

  it('honors explicit show_subagents: false even when a stale subagent row exists in $sessions, and skips project caches for visible subagents', async () => {
    setSessions([
      makeSession({ id: 'stale-sub', last_active: 1000, message_count: 1, parent_session_id: 'p1', source: 'subagent' })
    ])
    $projectTree.set([
      {
        id: 'proj-trunc',
        label: 'Truncated',
        lastActive: 1000,
        path: '/repo',
        previewSessions: [makeSession({ id: 's-other' })],
        repos: [],
        sessionCount: 50
      }
    ])

    // Explicit false must win over stale-sub already sitting in $sessions.
    getSessionMock.mockResolvedValueOnce({
      ...makeSession({ id: 'sub-off', last_active: 2000, message_count: 2, parent_session_id: 'p1', source: 'subagent' }),
      show_subagents: false
    })
    const offResult = await applySessionsChangeDelta(
      [{ connectionId: null, deletedIds: new Set(), fullRefresh: false, profile: 'default', sessionIds: new Set(['sub-off']), treeChanged: false }],
      'local'
    )
    expect(offResult.fallbackToFullRefresh).toBe(false)
    expect($sessions.get().map(r => r.id)).toEqual(['stale-sub'])

    // Explicit true upserts into $sessions without triggering truncated project-tree refresh.
    getSessionMock.mockResolvedValueOnce({
      ...makeSession({ cwd: '/repo', id: 'sub-on', last_active: 2500, message_count: 3, parent_session_id: 'p1', source: 'subagent' }),
      show_subagents: true
    })
    const onResult = await applySessionsChangeDelta(
      [{ connectionId: null, deletedIds: new Set(), fullRefresh: false, profile: 'default', sessionIds: new Set(['sub-on']), treeChanged: false }],
      'local'
    )
    expect(onResult).toEqual({
      fallbackToFullRefresh: false,
      needsProjectTreeRefresh: false,
      stalePortalProjects: [],
      touchedArchived: false
    })
    expect($sessions.get().map(r => r.id)).toEqual(['sub-on', 'stale-sub'])
  })

  it('skips repeat getSession fetches for recently observed hidden internal subagents until cleared or deleted', async () => {
    getSessionMock.mockResolvedValueOnce({
      ...makeSession({
        id: 'sub-burst-1',
        is_internal_child: true,
        last_active: 3000,
        parent_session_id: 'p1',
        source: 'subagent'
      }),
      show_subagents: false
    })
    const batch = [
      {
        connectionId: null,
        deletedIds: new Set<string>(),
        fullRefresh: false,
        profile: 'default',
        sessionIds: new Set(['sub-burst-1']),
        treeChanged: false
      }
    ]

    await applySessionsChangeDelta(batch, 'local')
    expect(getSessionMock).toHaveBeenCalledTimes(1)

    // Repeat delta for the same hidden subagent within TTL must not re-fetch GET /api/sessions/:id.
    const second = await applySessionsChangeDelta(batch, 'local')
    expect(getSessionMock).toHaveBeenCalledTimes(1)
    expect(second.fallbackToFullRefresh).toBe(false)

    // Deletion or explicit cache clear evicts the entry.
    await applySessionsChangeDelta(
      [{ ...batch[0], deletedIds: new Set(['sub-burst-1']), sessionIds: new Set() }],
      'local'
    )
    getSessionMock.mockResolvedValueOnce({
      ...makeSession({ id: 'sub-burst-1', is_internal_child: true, parent_session_id: 'p1', source: 'subagent' }),
      show_subagents: false
    })
    await applySessionsChangeDelta(batch, 'local')
    expect(getSessionMock).toHaveBeenCalledTimes(2)
  })

  it('updates $sessionProfilesUsage when a primary-connection delta changes root session tokens or cost', async () => {
    setSessions([
      makeSession({
        actual_cost_usd: 0.25,
        connection_id: 'local',
        id: 'billed-1',
        input_tokens: 100,
        message_count: 2,
        output_tokens: 50,
        profile: 'default'
      })
    ])
    setSessionProfilesUsage({ default: { cost_usd: 1.0, sessions: 5, tokens: 1000 } })
    getSessionMock.mockResolvedValueOnce(
      makeSession({
        actual_cost_usd: 0.75,
        connection_id: 'local',
        id: 'billed-1',
        input_tokens: 300,
        message_count: 4,
        output_tokens: 150,
        profile: 'default'
      })
    )

    await applySessionsChangeDelta(
      [
        {
          connectionId: 'local',
          deletedIds: new Set(),
          fullRefresh: false,
          profile: 'default',
          sessionIds: new Set(['billed-1']),
          treeChanged: false
        }
      ],
      'local'
    )

    expect($sessionProfilesUsage.get().default).toEqual({ cost_usd: 1.5, sessions: 5, tokens: 1300 })
  })

  it('invalidates cached projects.tree coalescer entries when a deletion arrives without bumping projectsChangeTick', async () => {
    const { coalescedProjectsRpc, invalidateProjectsRpcCoalesce, projectsRpcOwnerKey } = await import(
      '@/store/project-rpc-coalesce'
    )
    const gw = {}
    invalidateProjectsRpcCoalesce()
    let calls = 0
    const run = async () => ({ call: ++calls })
    const owner = projectsRpcOwnerKey('local', 'default')
    const allOwner = projectsRpcOwnerKey('local', 'all')

    await coalescedProjectsRpc(owner, 'projects.tree', { profile: 'default' }, run, 0, gw)
    await coalescedProjectsRpc(allOwner, 'projects.tree', { profile: 'all' }, run, 0, gw)
    expect(calls).toBe(2)

    await applySessionsChangeDelta(
      [
        {
          connectionId: 'local',
          deletedIds: new Set(['deleted-chat']),
          fullRefresh: false,
          profile: 'default',
          sessionIds: new Set(),
          treeChanged: true
        }
      ],
      'local'
    )

    expect(await coalescedProjectsRpc(owner, 'projects.tree', { profile: 'default' }, run, 1_500, gw)).toEqual({
      call: 3
    })
    expect(await coalescedProjectsRpc(allOwner, 'projects.tree', { profile: 'all' }, run, 1_500, gw)).toEqual({
      call: 4
    })
  })

  it('re-fetches a cached hidden subagent when treeChanged is true (e.g. filed into a project)', async () => {
    getSessionMock.mockResolvedValueOnce({
      ...makeSession({ id: 'sub-filed-1', is_internal_child: true, parent_session_id: 'p1', source: 'subagent' }),
      show_subagents: false
    })
    await applySessionsChangeDelta(
      [{ connectionId: 'local', deletedIds: new Set(), fullRefresh: false, profile: 'default', sessionIds: new Set(['sub-filed-1']), treeChanged: false }],
      'local'
    )
    expect(getSessionMock).toHaveBeenCalledTimes(1)

    getSessionMock.mockResolvedValueOnce({
      ...makeSession({ id: 'sub-filed-1', is_internal_child: true, parent_session_id: 'p1', project_id: 'proj-1', source: 'subagent' }),
      show_subagents: false
    })
    await applySessionsChangeDelta(
      [{ connectionId: 'local', deletedIds: new Set(), fullRefresh: false, profile: 'default', sessionIds: new Set(['sub-filed-1']), treeChanged: true }],
      'local'
    )
    expect(getSessionMock).toHaveBeenCalledTimes(2)
  })
})
