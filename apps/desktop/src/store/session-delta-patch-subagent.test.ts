import { beforeEach, describe, expect, it, vi } from 'vitest'

import type * as HermesApi from '@/hermes'
import type { SessionInfo } from '@/hermes'
import { $projectTree } from '@/store/projects'
import { $sessions, setCronSessions, setMessagingSessions, setSessions } from '@/store/session'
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
})
