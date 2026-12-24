import { beforeEach, describe, expect, it, vi } from 'vitest'

import type * as HermesApi from '@/hermes'
import type { SessionInfo } from '@/hermes'
import { nextDeltaFenceTick, recordDeltaRefreshCommit } from '@/store/delta-refresh-watermarks'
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
import { applySessionsChangeDelta } from './session-delta-patch'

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

  it('keeps profile totals from a newer sidebar refresh when a delta arrives late', async () => {
    const row = makeSession({ actual_cost_usd: 0, id: 'late', input_tokens: 100 })
    setSessions([row])
    getSessionMock.mockResolvedValueOnce(row)
    const pending = applySessionsChangeDelta(
      [
        {
          connectionId: 'local',
          deletedIds: new Set<string>(),
          fullRefresh: false,
          profile: 'default',
          sessionIds: new Set([row.id]),
          treeChanged: false
        }
      ],
      'local'
    )
    setSessions([{ ...row, actual_cost_usd: 0.5, input_tokens: 300 }])
    setSessionProfilesUsage({ default: { cost_usd: 1, sessions: 1, tokens: 1000 } })
    recordDeltaRefreshCommit({
      connectionId: null,
      kind: 'owner',
      profile: 'default',
      startedAt: nextDeltaFenceTick(),
      target: 'recents'
    })
    await pending
    expect($sessions.get()[0]?.input_tokens).toBe(300)
    expect($sessionProfilesUsage.get().default).toEqual({ cost_usd: 1, sessions: 1, tokens: 1000 })
  })

  it('does not count an already-counted hidden root again on repeated delta notifications', async () => {
    const row = { ...makeSession({ actual_cost_usd: 0.25, id: 'bot', input_tokens: 100 }), hidden: true }
    setSessionProfilesUsage({ default: { cost_usd: 1, sessions: 1, tokens: 1000 } })
    getSessionMock.mockResolvedValue(row)
    const entries = [
      {
        connectionId: 'local',
        deletedIds: new Set<string>(),
        fullRefresh: false,
        profile: 'default',
        sessionIds: new Set([row.id]),
        treeChanged: false
      }
    ]
    await applySessionsChangeDelta(entries, 'local')
    await applySessionsChangeDelta(entries, 'local')
    expect($sessions.get()).toEqual([])
    expect($sessionProfilesUsage.get().default).toEqual({ cost_usd: 1, sessions: 1, tokens: 1000 })
  })
})
