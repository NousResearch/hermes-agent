import { beforeEach, describe, expect, it, vi } from 'vitest'

import type { SessionInfo } from '@/hermes'
import { createClientSessionState } from '@/lib/chat-runtime'
import { agentSidebarKey } from '@/store/agent-sidebar-preferences'
import { nextDeltaFenceTick, recordDeltaRefreshCommit } from '@/store/delta-refresh-watermarks'
import { resetLiveSync } from '@/store/live-sync'
import {
  $portalAgentProjects,
  $portalNonExplicitShelfSessions,
  $portalProjectSessions,
  portalProjectCacheKey,
  resolvePortalProjectForSession
} from '@/store/portal-projects'
import { $portalNoProjectPreviewSessions, setPortalNoProjectPreviewSessions } from '@/store/portal-projects-carried'
import { $projectTree } from '@/store/projects'

type SidebarProjectTree = ReturnType<typeof $projectTree.get>[number]
import { $cronSessions, $messagingSessions, $sessions, setCronSessions, setMessagingSessions, setSessions } from '@/store/session'
import { $removedSessionIds, tombstoneSessions, untombstoneSessions } from '@/store/session-removal'
import { clearAllSessionStates, publishSessionState } from '@/store/session-states'
import { $archivedSessions } from '@/store/sidebar-archive'

const getSessionMock = vi.fn()

vi.mock('@/hermes', async importOriginal => {
  const actual = await importOriginal<Record<string, unknown>>()

  return {
    ...actual,
    getSession: (...args: unknown[]) => getSessionMock(...args)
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

describe('applySessionsChangeDelta (HADESK-357)', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    getSessionMock.mockReset()
    setSessions([])
    setMessagingSessions([])
    setCronSessions([])
    $portalProjectSessions.set({})
    $portalNonExplicitShelfSessions.set({})
    $portalAgentProjects.set({})
    $projectTree.set([])
    $removedSessionIds.set(new Set())
    $archivedSessions.set([])
  })

  it('patches only the named session in $sessions, $portalProjectSessions, and $projectTree while preserving untouched references', async () => {
    const s1 = makeSession({ id: 's1', last_active: 1000, preview: 'Keep my preview', title: 'Old S1' })
    const s2 = makeSession({ id: 's2', last_active: 1100, title: 'Untouched S2' })
    setSessions([s2, s1])

    const owner = { connectionId: null, profile: 'default' }
    const portalKey = portalProjectCacheKey(owner, 'proj-1')
    $portalProjectSessions.set({
      [portalKey]: {
        failed: false,
        loading: false,
        sessionCount: 2,
        sessionIds: ['s2', 's1'],
        sessions: [s2, s1]
      }
    })

    const untouchedProject: SidebarProjectTree = {
      id: 'proj-other',
      label: 'Other',
      lastActive: 500,
      path: null,
      repos: [],
      sessionCount: 0
    }
    const touchedProject: SidebarProjectTree = {
      id: 'proj-1',
      label: 'Main',
      lastActive: 1100,
      path: null,
      previewSessions: [s2, s1],
      repos: [],
      sessionCount: 2
    }
    $projectTree.set([touchedProject, untouchedProject])

    getSessionMock.mockResolvedValueOnce(
      makeSession({
        id: 's1',
        last_active: 2000,
        message_count: 6,
        preview: null,
        title: 'Renamed S1'
      })
    )

    const result = await applySessionsChangeDelta(
      [
        {
          connectionId: null,
          deletedIds: new Set(),
          fullRefresh: false,
          profile: 'default',
          sessionIds: new Set(['s1']),
          treeChanged: false
        }
      ],
      'local'
    )

    expect(result).toEqual({ fallbackToFullRefresh: false, needsProjectTreeRefresh: false, stalePortalProjects: [], touchedArchived: false })
    expect(getSessionMock).toHaveBeenCalledTimes(1)
    expect(getSessionMock).toHaveBeenCalledWith('s1', { connectionId: 'local', profile: 'default' })

    const updatedList = $sessions.get()
    expect(updatedList.map(r => r.id)).toEqual(['s1', 's2'])
    expect(updatedList[0]?.title).toBe('Renamed S1')
    expect(updatedList[0]?.preview).toBe('Keep my preview')
    expect(updatedList[0]?.message_count).toBe(6)
    expect(updatedList[1]).toBe(s2)

    const portalRows = $portalProjectSessions.get()[portalKey]?.sessions
    expect(portalRows?.find(r => r.id === 's1')?.title).toBe('Renamed S1')
    expect(portalRows?.find(r => r.id === 's2')).toBe(s2)

    const tree = $projectTree.get()
    expect(tree[0]?.previewSessions?.find(r => r.id === 's1')?.title).toBe('Renamed S1')
    expect(tree[1]).toBe(untouchedProject)
  })

  it('keeps a voice-only chat (no message, `_voice_chat`) in the list, and still drops an empty draft', async () => {
    setSessions([])
    const rows: Record<string, SessionInfo> = {
      draft: makeSession({ id: 'draft', message_count: 0, title: 'Named draft' }),
      voice: makeSession({ _voice_chat: true, id: 'voice', message_count: 0, title: 'Tell me about owls' })
    }
    getSessionMock.mockImplementation(async (id: string) => rows[id])

    await applySessionsChangeDelta(
      [{ connectionId: null, deletedIds: new Set(), fullRefresh: false, profile: 'default', sessionIds: new Set(['voice', 'draft']), treeChanged: false }],
      'local'
    )

    expect($sessions.get().map(r => r.id)).toEqual(['voice'])
  })

  it('keeps a first send listed when the row is read before its message is stored', async ({ onTestFinished }) => {
    onTestFinished(clearAllSessionStates)
    const sent = makeSession({ id: 'new-chat', message_count: 0, preview: 'Review my notes', title: null })
    const refresh = async (stored: Partial<SessionInfo>) => {
      getSessionMock.mockResolvedValueOnce({ ...sent, preview: null, ...stored })
      await applySessionsChangeDelta(
        [{ connectionId: null, deletedIds: new Set(), fullRefresh: false, profile: 'default', sessionIds: new Set([sent.id]), treeChanged: false }],
        'local'
      )

      return $sessions.get()
    }

    publishSessionState('runtime', { ...createClientSessionState(sent.id), busy: true })
    expect(await refresh({ title: 'Not listed yet' })).toEqual([])

    setSessions([sent])
    expect(await refresh({})).toEqual([sent])

    publishSessionState('runtime', createClientSessionState(sent.id))
    expect(await refresh({})).toEqual([sent])
    expect(await refresh({ message_count: 1, title: 'Notes' })).toMatchObject([{ message_count: 1, title: 'Notes' }])

    clearAllSessionStates()
    expect(await refresh({})).toEqual([])
  })

  it('removes deletedIds everywhere without calling getSession', async () => {
    const s1 = makeSession({ id: 's1' })
    const s2 = makeSession({ id: 's2' })
    setSessions([s1, s2])

    const result = await applySessionsChangeDelta(
      [
        {
          connectionId: null,
          deletedIds: new Set(['s1']),
          fullRefresh: false,
          profile: 'default',
          sessionIds: new Set(),
          treeChanged: true
        }
      ],
      'local'
    )

    expect(result).toEqual({ fallbackToFullRefresh: false, needsProjectTreeRefresh: false, stalePortalProjects: [], touchedArchived: false })
    expect(getSessionMock).not.toHaveBeenCalled()
    expect($sessions.get().map(r => r.id)).toEqual(['s2'])
  })

  it('routes messaging and cron rows to their dedicated slices, ignores internal children, and flags archived rows', async () => {
    const existing = makeSession({ id: 's-arch' })
    setSessions([existing])

    getSessionMock
      .mockResolvedValueOnce(
        makeSession({
          id: 'tg-1',
          last_active: 1500,
          message_count: 3,
          source: 'telegram',
          started_at: 1500,
          title: 'Telegram chat'
        })
      )
      .mockResolvedValueOnce(
        makeSession({
          id: 'cron-1',
          last_active: 1600,
          message_count: 1,
          source: 'cron',
          started_at: 1600,
          title: 'Nightly job'
        })
      )
      .mockResolvedValueOnce(
        makeSession({
          id: 'sub-1',
          is_internal_child: true,
          last_active: 1650,
          message_count: 2,
          source: 'desktop',
          started_at: 1650,
          title: 'Delegated subagent'
        })
      )
      .mockResolvedValueOnce(
        makeSession({
          archived: true,
          id: 's-arch',
          last_active: 1700,
          message_count: 2,
          title: 'Archived chat'
        })
      )

    const result = await applySessionsChangeDelta(
      [
        {
          connectionId: null,
          deletedIds: new Set(),
          fullRefresh: false,
          profile: 'default',
          sessionIds: new Set(['tg-1', 'cron-1', 'sub-1', 's-arch']),
          treeChanged: false
        }
      ],
      'local'
    )

    expect(result).toEqual({ fallbackToFullRefresh: false, needsProjectTreeRefresh: false, stalePortalProjects: [], touchedArchived: true })
    expect($sessions.get()).toEqual([])
    expect($messagingSessions.get().map(r => r.id)).toEqual(['tg-1'])
    expect($cronSessions.get().map(r => r.id)).toEqual(['cron-1'])
  })

  it('falls back to full refresh on transient fetch error or compression rotation', async () => {
    getSessionMock.mockRejectedValueOnce(new Error('503 backend restarting'))
    const errResult = await applySessionsChangeDelta(
      [
        {
          connectionId: null,
          deletedIds: new Set(),
          fullRefresh: false,
          profile: 'default',
          sessionIds: new Set(['s1']),
          treeChanged: false
        }
      ],
      'local'
    )
    expect(errResult.fallbackToFullRefresh).toBe(true)

    getSessionMock.mockResolvedValueOnce({
      ...makeSession({ id: 's-rot', last_active: 2000, message_count: 10, title: 'Compressed' }),
      end_reason: 'compression'
    })
    const compResult = await applySessionsChangeDelta(
      [
        {
          connectionId: null,
          deletedIds: new Set(),
          fullRefresh: false,
          profile: 'default',
          sessionIds: new Set(['s-rot']),
          treeChanged: false
        }
      ],
      'local'
    )
    expect(compResult.fallbackToFullRefresh).toBe(true)
  })

  it('flips a previously read chat to unread on new replies from both new and legacy detail payloads', async () => {
    const s1 = makeSession({ id: 's-read-1', last_active: 1000, message_count: 2, unread: false })
    const s2 = makeSession({ id: 's-read-2', last_active: 1000, message_count: 2, unread: false })
    setSessions([s1, s2])

    // New backend returns explicit unread: true on GET /api/sessions/{id}.
    getSessionMock.mockResolvedValueOnce(
      makeSession({ id: 's-read-1', last_active: 1200, message_count: 3, unread: true })
    )
    // Legacy backend omits `unread`, returning raw `last_read_at` and bumped `message_count`.
    getSessionMock.mockResolvedValueOnce({
      ...makeSession({ id: 's-read-2', last_active: 1000, message_count: 3 }),
      last_read_at: 1050,
      unread: undefined
    })

    const result = await applySessionsChangeDelta(
      [
        {
          connectionId: null,
          deletedIds: new Set(),
          fullRefresh: false,
          profile: 'default',
          sessionIds: new Set(['s-read-1', 's-read-2']),
          treeChanged: false
        }
      ],
      'local'
    )

    expect(result).toEqual({ fallbackToFullRefresh: false, needsProjectTreeRefresh: false, stalePortalProjects: [], touchedArchived: false })
    expect($sessions.get().find(r => r.id === 's-read-1')?.unread).toBe(true)
    expect($sessions.get().find(r => r.id === 's-read-2')?.unread).toBe(true)
  })

  it('drops stale in-flight delta reads superseded by deletion, a newer read, or an ABA tombstone cycle', async () => {
    setSessions([
      makeSession({ id: 's-del', title: 'Will delete' }),
      makeSession({ id: 's-race', title: 'Initial' }),
      makeSession({ id: 's-aba', title: 'Will tombstone' })
    ])

    let resolveDel!: (row: SessionInfo) => void
    let resolveRaceOld!: (row: SessionInfo) => void
    let resolveAba!: (row: SessionInfo) => void

    getSessionMock
      .mockImplementationOnce(
        () =>
          new Promise<SessionInfo>(resolve => {
            resolveDel = resolve
          })
      )
      .mockImplementationOnce(
        () =>
          new Promise<SessionInfo>(resolve => {
            resolveRaceOld = resolve
          })
      )
      .mockResolvedValueOnce(makeSession({ id: 's-race', last_active: 2000, title: 'Newer title' }))
      .mockImplementationOnce(
        () =>
          new Promise<SessionInfo>(resolve => {
            resolveAba = resolve
          })
      )

    // 1. Start slow read for s-del, then delete s-del in a later batch before slow read settles.
    const slowDelRead = applySessionsChangeDelta(
      [
        {
          connectionId: null,
          deletedIds: new Set(),
          fullRefresh: false,
          profile: 'default',
          sessionIds: new Set(['s-del']),
          treeChanged: false
        }
      ],
      'local'
    )
    await applySessionsChangeDelta(
      [
        {
          connectionId: null,
          deletedIds: new Set(['s-del']),
          fullRefresh: false,
          profile: 'default',
          sessionIds: new Set(),
          treeChanged: true
        }
      ],
      'local'
    )
    resolveDel(makeSession({ id: 's-del', title: 'Resurrected stale' }))
    await slowDelRead
    expect($sessions.get().some(r => r.id === 's-del')).toBe(false)

    // 2. Start slow old read for s-race, then finish a newer read before slow read settles.
    const slowRaceRead = applySessionsChangeDelta(
      [
        {
          connectionId: null,
          deletedIds: new Set(),
          fullRefresh: false,
          profile: 'default',
          sessionIds: new Set(['s-race']),
          treeChanged: false
        }
      ],
      'local'
    )
    await applySessionsChangeDelta(
      [
        {
          connectionId: null,
          deletedIds: new Set(),
          fullRefresh: false,
          profile: 'default',
          sessionIds: new Set(['s-race']),
          treeChanged: false
        }
      ],
      'local'
    )
    resolveRaceOld(makeSession({ id: 's-race', last_active: 1200, title: 'Stale title' }))
    await slowRaceRead
    expect($sessions.get().find(r => r.id === 's-race')?.title).toBe('Newer title')

    // 3. Start slow read for s-aba, run a tombstone -> untombstone ABA cycle mid-flight.
    const slowAbaRead = applySessionsChangeDelta(
      [
        {
          connectionId: null,
          deletedIds: new Set(),
          fullRefresh: false,
          profile: 'default',
          sessionIds: new Set(['s-aba']),
          treeChanged: false
        }
      ],
      'local'
    )
    tombstoneSessions(['s-aba'])
    setSessions($sessions.get().filter(r => r.id !== 's-aba'))
    untombstoneSessions(['s-aba'])
    resolveAba(makeSession({ id: 's-aba', title: 'Resurrected after ABA' }))
    await slowAbaRead
    expect($sessions.get().some(r => r.id === 's-aba')).toBe(false)
  })

  it('evicts deleted and unarchived chats from $archivedSessions and flags touchedArchived', async () => {
    $archivedSessions.set([
      makeSession({ archived: true, id: 's-arch-del', title: 'Archived then deleted' }),
      makeSession({ archived: true, id: 's-arch-unarch', title: 'Archived then restored' }),
      makeSession({ archived: true, id: 's-arch-keep', title: 'Still archived' })
    ])

    getSessionMock.mockResolvedValueOnce(
      makeSession({ archived: false, id: 's-arch-unarch', last_active: 3000, title: 'Restored chat' })
    )

    const result = await applySessionsChangeDelta(
      [
        {
          connectionId: null,
          deletedIds: new Set(['s-arch-del']),
          fullRefresh: false,
          profile: 'default',
          sessionIds: new Set(['s-arch-unarch']),
          treeChanged: true
        }
      ],
      'local'
    )

    expect(result).toEqual({ fallbackToFullRefresh: false, needsProjectTreeRefresh: false, stalePortalProjects: [], touchedArchived: true })
    expect($archivedSessions.get().map(r => r.id)).toEqual(['s-arch-keep'])
    expect($sessions.get().map(r => r.id)).toEqual(['s-arch-unarch'])
  })

  it('pins local secondary notice reads to local and stamps connection_id when primary is remote', async () => {
    getSessionMock.mockResolvedValueOnce(
      makeSession({ id: 's-new-local', last_active: 4000, profile: 'default', title: 'New local chat' })
    )

    const result = await applySessionsChangeDelta(
      [
        {
          connectionId: null,
          deletedIds: new Set(),
          fullRefresh: false,
          profile: 'default',
          sessionIds: new Set(['s-new-local']),
          treeChanged: false
        }
      ],
      'homelab'
    )

    expect(result).toEqual({ fallbackToFullRefresh: false, needsProjectTreeRefresh: false, stalePortalProjects: [], touchedArchived: false })
    expect(getSessionMock).toHaveBeenCalledWith('s-new-local', { connectionId: 'local', profile: 'default' })
    const inserted = $sessions.get().find(r => r.id === 's-new-local')
    expect(inserted?.connection_id).toBe('local')
  })

  it('updates a row when only unread changes (mark-read notice with identical message_count and last_active)', async () => {
    setSessions([
      makeSession({
        id: 's-mark-read',
        last_active: 1000,
        message_count: 4,
        preview: 'Hello',
        title: 'Unread Chat',
        unread: true
      })
    ])

    getSessionMock.mockResolvedValueOnce(
      makeSession({
        id: 's-mark-read',
        last_active: 1000,
        message_count: 4,
        preview: 'Hello',
        title: 'Unread Chat',
        unread: false
      })
    )

    const result = await applySessionsChangeDelta(
      [
        {
          connectionId: null,
          deletedIds: new Set(),
          fullRefresh: false,
          profile: 'default',
          sessionIds: new Set(['s-mark-read']),
          treeChanged: false
        }
      ],
      'local'
    )

    expect(result).toEqual({ fallbackToFullRefresh: false, needsProjectTreeRefresh: false, stalePortalProjects: [], touchedArchived: false })
    expect($sessions.get().find(r => r.id === 's-mark-read')?.unread).toBe(false)
  })

  it('promotes a project member outside the preview window into previewSessions and updates lastActive on unhydrated trees', async () => {
    const top = makeSession({ id: 's-top', last_active: 2000, title: 'Top' })
    const mid = makeSession({ id: 's-mid', last_active: 1500, title: 'Mid' })
    const older = makeSession({ id: 's-older', last_active: 1000, title: 'Older' })
    setSessions([top, mid, older])

    const tree: SidebarProjectTree[] = [
      {
        id: 'proj-unhydrated',
        label: 'Unhydrated Project',
        lastActive: 2000,
        path: '/repo/p',
        previewSessions: [top, mid],
        repos: [],
        sessionCount: 3,
        sessionIds: ['s-top', 's-mid', 's-older']
      }
    ]
    $projectTree.set(tree)

    getSessionMock.mockResolvedValueOnce(
      makeSession({ id: 's-older', last_active: 3500, message_count: 5, title: 'Older chat woke up' })
    )

    const result = await applySessionsChangeDelta(
      [
        {
          connectionId: null,
          deletedIds: new Set(),
          fullRefresh: false,
          profile: 'default',
          sessionIds: new Set(['s-older']),
          treeChanged: false
        }
      ],
      'local'
    )

    expect(result).toEqual({ fallbackToFullRefresh: false, needsProjectTreeRefresh: false, stalePortalProjects: [], touchedArchived: false })
    const updatedProject = $projectTree.get()[0]
    expect(updatedProject?.lastActive).toBe(3500)
    expect(updatedProject?.previewSessions?.map(r => r.id)).toEqual(['s-older', 's-top'])
    expect(updatedProject?.previewSessions?.[0]?.title).toBe('Older chat woke up')
  })

  it('fences projectTree writes after a newer project-tree refresh commits without blocking list-only refreshes', async () => {
    const rowInitial = makeSession({ id: 's-tree-race', last_active: 1000, title: 'Initial' })
    setSessions([rowInitial])
    $projectTree.set([
      {
        id: 'proj-race',
        label: 'Race Project',
        lastActive: 1000,
        path: '/repo/r',
        previewSessions: [rowInitial],
        repos: [],
        sessionCount: 1,
        sessionIds: ['s-tree-race']
      }
    ])

    let resolveStale!: (row: SessionInfo) => void
    getSessionMock.mockImplementationOnce(
      () =>
        new Promise<SessionInfo>(resolve => {
          resolveStale = resolve
        })
    )

    // 1. Start older delta GET.
    const pendingDelta = applySessionsChangeDelta(
      [
        {
          connectionId: null,
          deletedIds: new Set(),
          fullRefresh: false,
          profile: 'default',
          sessionIds: new Set(['s-tree-race']),
          treeChanged: false
        }
      ],
      'local'
    )

    // 2. A newer sequence-gap refresh commits fresh data to BOTH recents and projectTree.
    const treeStartedAt = nextDeltaFenceTick()
    const freshRow = makeSession({ id: 's-tree-race', last_active: 2500, title: 'Fresh from tree refresh' })
    setSessions([freshRow])
    $projectTree.set([
      {
        id: 'proj-race',
        label: 'Race Project',
        lastActive: 2500,
        path: '/repo/r',
        previewSessions: [freshRow],
        repos: [],
        sessionCount: 1,
        sessionIds: ['s-tree-race']
      }
    ])
    recordDeltaRefreshCommit({
      connectionId: null,
      kind: 'owner',
      profile: 'default',
      startedAt: treeStartedAt,
      target: 'recents'
    })
    recordDeltaRefreshCommit({
      connectionId: null,
      kind: 'owner',
      profile: 'default',
      startedAt: treeStartedAt,
      target: 'projectTree'
    })

    // 3. Older delta GET resolves last -> neither $sessions nor $projectTree reverts to stale title.
    resolveStale(makeSession({ id: 's-tree-race', last_active: 1500, title: 'Stale delta title' }))
    await pendingDelta

    expect($sessions.get().find(r => r.id === 's-tree-race')?.title).toBe('Fresh from tree refresh')
    expect($projectTree.get()[0]?.previewSessions?.[0]?.title).toBe('Fresh from tree refresh')
  })

  it('aborts remaining reads and deletions in a batch when resetLiveSync runs mid-batch', async () => {
    setSessions([makeSession({ id: 's-new-conn', last_active: 5000, title: 'New connection chat' })])

    let resolveFirst!: (row: SessionInfo) => void
    getSessionMock
      .mockImplementationOnce(
        () =>
          new Promise<SessionInfo>(resolve => {
            resolveFirst = resolve
          })
      )
      .mockResolvedValueOnce(makeSession({ id: 's-old-2', last_active: 2000, title: 'Outgoing conn row 2' }))

    const pendingBatch = applySessionsChangeDelta(
      [
        {
          connectionId: null,
          deletedIds: new Set(),
          fullRefresh: false,
          profile: 'default',
          sessionIds: new Set(['s-old-1', 's-old-2']),
          treeChanged: false
        },
        {
          connectionId: null,
          deletedIds: new Set(['s-new-conn']),
          fullRefresh: false,
          profile: 'default',
          sessionIds: new Set(),
          treeChanged: false
        }
      ],
      'local'
    )

    // User switches connections while row 1's GET is in flight -> resetLiveSync() bumps boot generation
    // and the sidebar now holds the new connection's chat.
    resetLiveSync()
    setSessions([makeSession({ id: 's-new-conn', last_active: 5000, title: 'New connection chat' })])

    resolveFirst(makeSession({ id: 's-old-1', last_active: 2000, title: 'Outgoing conn row 1' }))
    const result = await pendingBatch

    expect(result).toEqual({ fallbackToFullRefresh: false, needsProjectTreeRefresh: false, stalePortalProjects: [], touchedArchived: false })
    // Neither row 1 nor row 2 from the outgoing connection should be fetched/inserted, and s-new-conn must remain intact.
    expect(getSessionMock).toHaveBeenCalledTimes(1)
    expect($sessions.get().map(r => r.id)).toEqual(['s-new-conn'])
  })

  it('removes stale rows from previous sidebar lists when a session source changes', async () => {
    const cliKeep = makeSession({ id: 's-keep', last_active: 900, source: 'cli', title: 'Stays in CLI' })
    const cliToTg = makeSession({ id: 's-cli-tg', last_active: 1000, source: 'cli', title: 'Started in CLI' })
    const cliToKanban = makeSession({ id: 's-cli-kb', last_active: 1100, source: 'cli', title: 'Legacy worker' })
    const cliToCron = makeSession({ id: 's-cli-cron', last_active: 1200, source: 'cli', title: 'Became cron' })
    const tgToDesktop = makeSession({ id: 's-tg-desk', last_active: 1300, source: 'telegram', title: 'Telegram thread' })

    setSessions([cliKeep, cliToTg, cliToKanban, cliToCron])
    setMessagingSessions([tgToDesktop])
    $projectTree.set([
      {
        id: 'proj-1',
        label: 'Proj',
        path: '/proj',
        previewSessions: [cliKeep, cliToTg, cliToKanban, cliToCron],
        repos: [
          {
            groups: [
              {
                id: 'g1',
                label: 'main',
                path: '/repo',
                sessionCount: 4,
                sessions: [cliKeep, cliToTg, cliToKanban, cliToCron]
              }
            ],
            id: 'r1',
            label: 'repo',
            path: '/repo',
            sessionCount: 4
          }
        ],
        sessionCount: 4,
        sessionIds: ['s-keep', 's-cli-tg', 's-cli-kb', 's-cli-cron'],
        shelfSessions: [cliKeep, cliToTg, cliToKanban]
      }
    ])
    const portalKey = portalProjectCacheKey({ connectionId: 'local', profile: 'default' }, 'proj-1')
    $portalProjectSessions.set({
      [portalKey]: {
        failed: false,
        loading: false,
        sessionCount: 4,
        sessionIds: ['s-keep', 's-cli-tg', 's-cli-kb', 's-cli-cron'],
        sessions: [cliKeep, cliToTg, cliToKanban, cliToCron],
        shelfSessions: [cliKeep, cliToTg, cliToKanban]
      }
    })

    getSessionMock
      .mockResolvedValueOnce(makeSession({ id: 's-cli-tg', last_active: 2000, source: 'telegram', title: 'Resumed on TG' }))
      .mockResolvedValueOnce(makeSession({ id: 's-cli-kb', last_active: 2100, source: 'kanban', title: 'Kanban worker' }))
      .mockResolvedValueOnce(makeSession({ id: 's-cli-cron', last_active: 2200, source: 'cron', title: 'Cron job' }))
      .mockResolvedValueOnce(makeSession({ id: 's-tg-desk', last_active: 2300, source: 'desktop', title: 'Desktop chat' }))

    const result = await applySessionsChangeDelta(
      [
        {
          connectionId: null,
          deletedIds: new Set(),
          fullRefresh: false,
          profile: 'default',
          sessionIds: new Set(['s-cli-tg', 's-cli-kb', 's-cli-cron', 's-tg-desk']),
          treeChanged: false
        }
      ],
      'local'
    )

    expect(result).toEqual({ fallbackToFullRefresh: false, needsProjectTreeRefresh: false, stalePortalProjects: [], touchedArchived: false })
    expect($sessions.get().map(r => r.id)).toEqual(['s-tg-desk', 's-keep'])
    expect($messagingSessions.get().map(r => r.id)).toEqual(['s-cli-tg'])
    expect($cronSessions.get().map(r => r.id)).toEqual(['s-cli-cron'])

    // Every evicted member decrements project, repo, group, and portal sessionCount exactly once
    // (not once per preview/shelf/repo copy).
    const project = $projectTree.get()[0]
    expect(project?.previewSessions?.map(r => r.id)).toEqual(['s-keep'])
    expect(project?.shelfSessions?.map(r => r.id)).toEqual(['s-keep'])
    expect(project?.sessionIds).toEqual(['s-keep'])
    expect(project?.sessionCount).toBe(1)
    expect(project?.repos[0]?.sessionCount).toBe(1)
    expect(project?.repos[0]?.groups[0]?.sessionCount).toBe(1)
    expect(project?.repos[0]?.groups[0]?.sessions.map(r => r.id)).toEqual(['s-keep'])

    const portalEntry = $portalProjectSessions.get()[portalKey]
    expect(portalEntry?.sessions?.map(r => r.id)).toEqual(['s-keep'])
    expect(portalEntry?.shelfSessions?.map(r => r.id)).toEqual(['s-keep'])
    expect(portalEntry?.sessionIds).toEqual(['s-keep'])
    expect(portalEntry?.sessionCount).toBe(1)
  })

  it('preserves and patches top-level ACP chats in project caches while excluding them from flat lists', async () => {
    const acpOld = makeSession({ id: 's-acp', last_active: 1000, source: 'acp', title: 'ACP before' })
    setSessions([acpOld])
    $projectTree.set([
      {
        id: 'proj-acp',
        label: 'ACP Proj',
        path: '/acp',
        previewSessions: [acpOld],
        repos: [
          {
            groups: [{ id: 'g1', label: 'main', path: '/acp', sessionCount: 1, sessions: [acpOld] }],
            id: 'r1',
            label: 'acp-repo',
            path: '/acp',
            sessionCount: 1
          }
        ],
        sessionCount: 1,
        sessionIds: ['s-acp']
      }
    ])
    const portalKey = portalProjectCacheKey({ connectionId: 'local', profile: 'default' }, 'proj-acp')
    $portalProjectSessions.set({
      [portalKey]: {
        failed: false,
        loading: false,
        sessionCount: 1,
        sessionIds: ['s-acp'],
        sessions: [acpOld]
      }
    })

    getSessionMock.mockResolvedValueOnce(
      makeSession({ id: 's-acp', last_active: 2000, source: 'acp', title: 'ACP updated' })
    )

    const result = await applySessionsChangeDelta(
      [
        {
          connectionId: null,
          deletedIds: new Set(),
          fullRefresh: false,
          profile: 'default',
          sessionIds: new Set(['s-acp']),
          treeChanged: false
        }
      ],
      'local'
    )

    expect(result).toEqual({ fallbackToFullRefresh: false, needsProjectTreeRefresh: false, stalePortalProjects: [], touchedArchived: false })
    expect($sessions.get()).toEqual([])
    expect($projectTree.get()[0]?.previewSessions?.[0]?.title).toBe('ACP updated')
    expect($projectTree.get()[0]?.repos[0]?.groups[0]?.sessions[0]?.title).toBe('ACP updated')
    expect($projectTree.get()[0]?.sessionCount).toBe(1)
    expect($portalProjectSessions.get()[portalKey]?.sessions?.[0]?.title).toBe('ACP updated')
    expect($portalProjectSessions.get()[portalKey]?.sessionCount).toBe(1)
  })

  it('respects per-slice refresh watermarks when evicting old slices and non-explicit portal shelf rows', async () => {
    const ownerKey = agentSidebarKey({ connectionId: 'local', profile: 'default' })
    const cliRow = makeSession({ id: 's-guard', last_active: 1000, source: 'cli', title: 'Fresh recents row' })
    const unfencedShelfRow = makeSession({
      id: 's-unfenced',
      last_active: 1000,
      source: 'cli',
      title: 'Unfenced shelf row'
    })
    setSessions([cliRow])
    $portalNonExplicitShelfSessions.set({
      [ownerKey]: [
        makeSession({ id: 's-guard', last_active: 3000, source: 'cli', title: 'Fresh shelf row' }),
        unfencedShelfRow
      ]
    })

    // Control: before any `__no_project__` watermark, a source-change delta DOES evict from the shelf.
    getSessionMock.mockResolvedValueOnce(
      makeSession({ id: 's-unfenced', last_active: 2000, source: 'telegram', title: 'Moved to TG' })
    )
    await applySessionsChangeDelta(
      [
        {
          connectionId: null,
          deletedIds: new Set(),
          fullRefresh: false,
          profile: 'default',
          sessionIds: new Set(['s-unfenced']),
          treeChanged: false
        }
      ],
      'local'
    )
    expect($portalNonExplicitShelfSessions.get()[ownerKey]?.map(r => r.id)).toEqual(['s-guard'])

    let resolveGet!: (row: SessionInfo) => void
    getSessionMock.mockImplementationOnce(
      () =>
        new Promise<SessionInfo>(resolve => {
          resolveGet = resolve
        })
    )

    const pending = applySessionsChangeDelta(
      [
        {
          connectionId: null,
          deletedIds: new Set(),
          fullRefresh: false,
          profile: 'default',
          sessionIds: new Set(['s-guard']),
          treeChanged: false
        }
      ],
      'local'
    )

    // Fresher recents and non-explicit portal shelf refreshes commit while the delta GET is in flight.
    recordDeltaRefreshCommit({
      connectionId: 'local',
      kind: 'owner',
      profile: 'default',
      startedAt: nextDeltaFenceTick(),
      target: 'recents'
    })
    recordDeltaRefreshCommit({
      connectionId: 'local',
      kind: 'owner',
      profile: 'default',
      projectId: '__no_project__',
      startedAt: nextDeltaFenceTick(),
      target: 'portalProjects'
    })

    resolveGet(makeSession({ id: 's-guard', last_active: 2000, source: 'telegram', title: 'Older TG snapshot' }))
    await pending

    // Messaging is unfenced so it accepts the row, while fenced recents and non-explicit shelf stay intact.
    expect($messagingSessions.get().map(r => r.id)).toEqual(['s-guard', 's-unfenced'])
    expect($sessions.get().map(r => r.id)).toEqual(['s-guard'])
    expect($portalNonExplicitShelfSessions.get()[ownerKey]?.[0]?.title).toBe('Fresh shelf row')
  })

  it('reconciles unhydrated paged overview counts when group.sessions is empty and flags ambiguous multi-lane trees', async () => {
    const onlyRow = makeSession({ id: 's-only', last_active: 1000, source: 'cli', title: 'Only project chat' })
    const multiA = makeSession({ id: 's-m1', last_active: 1000, source: 'cli', title: 'Multi 1' })
    const multiB = makeSession({ id: 's-m2', last_active: 1100, source: 'cli', title: 'Multi 2' })
    setSessions([onlyRow, multiA, multiB])

    // 1. Single-lane unhydrated paged overview (`group.sessions: []`, `sessionCount: 1`).
    $projectTree.set([
      {
        id: 'proj-single',
        label: 'Single',
        path: '/single',
        previewSessions: [onlyRow],
        repos: [
          {
            groups: [{ id: 'g1', label: 'main', path: '/single', sessionCount: 1, sessions: [] }],
            id: 'r1',
            label: 'single-repo',
            path: '/single',
            sessionCount: 1
          }
        ],
        sessionCount: 1,
        sessionIds: ['s-only']
      }
    ])

    getSessionMock.mockResolvedValueOnce(
      makeSession({ id: 's-only', last_active: 2000, source: 'telegram', title: 'Moved to TG' })
    )
    const singleResult = await applySessionsChangeDelta(
      [
        {
          connectionId: null,
          deletedIds: new Set(),
          fullRefresh: false,
          profile: 'default',
          sessionIds: new Set(['s-only']),
          treeChanged: false
        }
      ],
      'local'
    )

    expect(singleResult).toEqual({ fallbackToFullRefresh: false, needsProjectTreeRefresh: false, stalePortalProjects: [], touchedArchived: false })
    expect($projectTree.get()[0]?.sessionCount).toBe(0)
    expect($projectTree.get()[0]?.repos[0]?.sessionCount).toBe(0)
    expect($projectTree.get()[0]?.repos[0]?.groups[0]?.sessionCount).toBe(0)

    // 2. Multi-repo unhydrated paged overview where membership lane cannot be determined client-side.
    $projectTree.set([
      {
        id: 'proj-multi',
        label: 'Multi',
        path: '/multi',
        previewSessions: [multiA, multiB],
        repos: [
          {
            groups: [{ id: 'ga', label: 'main', path: '/multi/a', sessionCount: 1, sessions: [] }],
            id: 'ra',
            label: 'repo-a',
            path: '/multi/a',
            sessionCount: 1
          },
          {
            groups: [{ id: 'gb', label: 'main', path: '/multi/b', sessionCount: 1, sessions: [] }],
            id: 'rb',
            label: 'repo-b',
            path: '/multi/b',
            sessionCount: 1
          }
        ],
        sessionCount: 2,
        sessionIds: ['s-m1', 's-m2']
      }
    ])

    getSessionMock.mockResolvedValueOnce(
      makeSession({ id: 's-m1', last_active: 2500, source: 'telegram', title: 'Multi 1 moved' })
    )
    const multiResult = await applySessionsChangeDelta(
      [
        {
          connectionId: null,
          deletedIds: new Set(),
          fullRefresh: false,
          profile: 'default',
          sessionIds: new Set(['s-m1']),
          treeChanged: false
        }
      ],
      'local'
    )

    expect(multiResult).toEqual({ fallbackToFullRefresh: false, needsProjectTreeRefresh: true, stalePortalProjects: [], touchedArchived: false })
    expect($projectTree.get()[0]?.sessionCount).toBe(1)
  })

  it('does not double-decrement portal sessionCount when evicting a stale row already dropped from sessionIds', async () => {
    const surviving = makeSession({ id: 's-keep', last_active: 1000, source: 'cli', title: 'Surviving chat' })
    const movedStale = makeSession({ id: 's-moved', last_active: 1100, source: 'cli', title: 'Stale moved row' })
    const portalKey = portalProjectCacheKey({ connectionId: 'local', profile: 'default' }, 'proj-nonpaged')

    // Simulates a non-paged `applyBackendProjectTreeCounts` refresh that already lowered
    // `sessionIds` and `sessionCount` to 1 while retaining stale hydrated rows.
    $portalProjectSessions.set({
      [portalKey]: {
        failed: false,
        loading: false,
        sessionCount: 1,
        sessionIds: ['s-keep'],
        sessions: [surviving, movedStale],
        shelfSessions: [movedStale]
      }
    })

    getSessionMock.mockResolvedValueOnce(
      makeSession({ id: 's-moved', last_active: 2000, source: 'telegram', title: 'Now on Telegram' })
    )

    const result = await applySessionsChangeDelta(
      [
        {
          connectionId: null,
          deletedIds: new Set(),
          fullRefresh: false,
          profile: 'default',
          sessionIds: new Set(['s-moved']),
          treeChanged: false
        }
      ],
      'local'
    )

    expect(result).toEqual({ fallbackToFullRefresh: false, needsProjectTreeRefresh: false, stalePortalProjects: [], touchedArchived: false })
    expect($portalProjectSessions.get()[portalKey]?.sessions?.map(r => r.id)).toEqual(['s-keep'])
    expect($portalProjectSessions.get()[portalKey]?.shelfSessions).toEqual([])
    expect($portalProjectSessions.get()[portalKey]?.sessionIds).toEqual(['s-keep'])
    expect($portalProjectSessions.get()[portalKey]?.sessionCount).toBe(1)
  })

  it('bubbles older page-2+ ACP chats into paged project caches via project_id or flags scoped refresh when unclaimed', async () => {
    const owner = { connectionId: 'local', profile: 'default' }
    const ownerKey = agentSidebarKey(owner)
    const page1Row = makeSession({ id: 's-p1', last_active: 1000, source: 'cli', title: 'Page 1 chat' })

    // 1. Paged $projectTree + explicit project_id -> bubbles straight into previewSessions with 0 RPCs.
    $projectTree.set([
      {
        hasMore: true,
        id: 'proj-paged',
        label: 'Paged Proj',
        lastActive: 1000,
        path: '/paged',
        previewSessions: [page1Row],
        repos: [],
        sessionCount: 30,
        sessionIds: ['s-p1']
      }
    ])
    const portalKey = portalProjectCacheKey(owner, 'proj-paged')
    $portalProjectSessions.set({
      [portalKey]: {
        failed: false,
        hasMore: true,
        loading: false,
        nextCursor: 'cursor-1',
        paged: true,
        sessionCount: 30,
        sessionIds: ['s-p1'],
        sessions: [page1Row]
      }
    })

    getSessionMock.mockResolvedValueOnce(
      makeSession({
        id: 's-acp-old',
        last_active: 5000,
        project_id: 'proj-paged',
        source: 'acp',
        title: 'Older ACP reply'
      })
    )

    const explicitResult = await applySessionsChangeDelta(
      [
        {
          connectionId: null,
          deletedIds: new Set(),
          fullRefresh: false,
          profile: 'default',
          sessionIds: new Set(['s-acp-old']),
          treeChanged: false
        }
      ],
      'local'
    )

    expect(explicitResult.fallbackToFullRefresh).toBe(false)
    expect(explicitResult.needsProjectTreeRefresh).toBe(false)
    expect(explicitResult.stalePortalProjects).toEqual([])
    // Cursor-backed page-1 preview retains the existing page-1 row right before `nextCursor` (A2).
    expect($projectTree.get()[0]?.previewSessions?.map(r => r.id)).toEqual(['s-acp-old', 's-p1'])
    expect($projectTree.get()[0]?.lastActive).toBe(5000)
    expect($projectTree.get()[0]?.sessionCount).toBe(30)
    expect($portalProjectSessions.get()[portalKey]?.sessions?.map(r => r.id)).toEqual(['s-acp-old', 's-p1'])
    expect($portalProjectSessions.get()[portalKey]?.sessionCount).toBe(30)
    expect($portalProjectSessions.get()[portalKey]?.nextCursor).toBe('cursor-1')

    // 2. Paged $projectTree & folder-backed Portal project + unclaimed older ACP chat (no project_id)
    //    under a remote primary -> pins refresh target explicitly to 'local' (A1) and skips folderless projects.
    const folderlessKey = portalProjectCacheKey(owner, 'proj-folderless')
    $portalAgentProjects.set({
      [ownerKey]: {
        projects: [
          { backend: true, createdAt: 1, id: 'proj-paged', name: 'Paged Proj', path: '/paged' },
          { backend: true, createdAt: 2, id: 'proj-folderless', name: 'Notes', path: null }
        ],
        sessionProject: {}
      }
    })
    $portalProjectSessions.set({
      [portalKey]: {
        failed: false,
        hasMore: true,
        loading: false,
        nextCursor: 'cursor-1',
        paged: true,
        sessionCount: 30,
        sessionIds: ['s-p1'],
        sessions: [page1Row]
      },
      [folderlessKey]: {
        failed: false,
        hasMore: true,
        loading: false,
        nextCursor: 'cursor-2',
        paged: true,
        sessionCount: 30,
        sessionIds: ['s-p1'],
        sessions: [page1Row]
      }
    })

    getSessionMock.mockResolvedValueOnce(
      makeSession({
        cwd: '/paged/worktree',
        id: 's-acp-inferred',
        last_active: 6000,
        project_id: null,
        source: 'acp',
        title: 'Inferred older ACP chat'
      })
    )

    const inferredResult = await applySessionsChangeDelta(
      [
        {
          connectionId: null,
          deletedIds: new Set(),
          fullRefresh: false,
          profile: 'default',
          sessionIds: new Set(['s-acp-inferred']),
          treeChanged: false
        }
      ],
      'homelab'
    )

    expect(inferredResult.fallbackToFullRefresh).toBe(false)
    expect(inferredResult.needsProjectTreeRefresh).toBe(true)
    expect(inferredResult.stalePortalProjects).toEqual([
      { connectionId: 'local', profile: 'default', projectId: 'proj-paged' }
    ])
  })

  it('patches project caches for untitled off-page local chats and continues processing subsequent ACP IDs after a flat-list fallback', async () => {
    const owner = { connectionId: 'local', profile: 'default' }
    const page1Row = makeSession({ id: 's-p1', last_active: 1000, source: 'cli', title: 'Page 1 chat' })

    $projectTree.set([
      {
        hasMore: true,
        id: 'proj-paged',
        label: 'Paged Proj',
        lastActive: 1000,
        nextCursor: 'cursor-1',
        path: '/paged',
        previewSessions: [page1Row],
        repos: [],
        sessionCount: 30,
        sessionIds: ['s-p1']
      }
    ])
    const portalKey = portalProjectCacheKey(owner, 'proj-paged')
    $portalProjectSessions.set({
      [portalKey]: {
        failed: false,
        hasMore: true,
        loading: false,
        nextCursor: 'cursor-1',
        paged: true,
        sessionCount: 30,
        sessionIds: ['s-p1'],
        sessions: [page1Row]
      }
    })

    // First ID is an untitled, preview-less off-page local chat (triggers flat-list fallback, A3),
    // followed in the same batch by a page-2 ACP reply (must still be processed, A4).
    getSessionMock
      .mockResolvedValueOnce(
        makeSession({
          id: 's-untitled-old',
          last_active: 4000,
          preview: '',
          project_id: 'proj-paged',
          source: 'cli',
          title: ''
        })
      )
      .mockResolvedValueOnce(
        makeSession({
          id: 's-acp-after',
          last_active: 5000,
          project_id: 'proj-paged',
          source: 'acp',
          title: 'ACP after fallback'
        })
      )

    const result = await applySessionsChangeDelta(
      [
        {
          connectionId: null,
          deletedIds: new Set(),
          fullRefresh: false,
          profile: 'default',
          sessionIds: new Set(['s-untitled-old', 's-acp-after']),
          treeChanged: false
        }
      ],
      'local'
    )

    expect(result.fallbackToFullRefresh).toBe(true)
    expect(result.needsProjectTreeRefresh).toBe(false)
    expect(result.stalePortalProjects).toEqual([])
    expect($projectTree.get()[0]?.previewSessions?.map(r => r.id)).toEqual(['s-acp-after', 's-untitled-old', 's-p1'])
    expect($portalProjectSessions.get()[portalKey]?.sessions?.map(r => r.id)).toEqual([
      's-acp-after',
      's-untitled-old',
      's-p1'
    ])
  })

  it('preserves cached first-message preview on untitled project-only rows when a preview-less detail row arrives', async () => {
    const owner = { connectionId: 'local', profile: 'default' }
    const ownerKey = agentSidebarKey(owner)
    const cachedRow = makeSession({
      id: 's-proj-untitled',
      last_active: 1000,
      preview: 'Original first prompt preview',
      project_id: 'proj-p',
      source: 'cli',
      title: ''
    })

    // No flat-list entry ($sessions is empty); row exists only in project caches.
    $projectTree.set([
      {
        id: 'proj-p',
        label: 'Proj P',
        lastActive: 1000,
        path: '/p',
        previewSessions: [cachedRow],
        repos: [
          {
            groups: [{ id: 'g1', label: 'main', path: '/p', sessionCount: 1, sessions: [cachedRow] }],
            id: 'r1',
            label: 'repo-p',
            path: '/p',
            sessionCount: 1
          }
        ],
        sessionCount: 1,
        sessionIds: ['s-proj-untitled'],
        shelfSessions: [cachedRow]
      }
    ])
    const portalKey = portalProjectCacheKey(owner, 'proj-p')
    $portalProjectSessions.set({
      [portalKey]: {
        failed: false,
        loading: false,
        sessionCount: 1,
        sessionIds: ['s-proj-untitled'],
        sessions: [cachedRow],
        shelfSessions: [cachedRow]
      }
    })
    $portalNonExplicitShelfSessions.set({ [ownerKey]: [cachedRow] })

    getSessionMock.mockResolvedValueOnce({
      ...makeSession({
        id: 's-proj-untitled',
        last_active: 5000,
        project_id: 'proj-p',
        source: 'cli',
        title: ''
      }),
      preview: null
    } as unknown as SessionInfo)

    const result = await applySessionsChangeDelta(
      [
        {
          connectionId: null,
          deletedIds: new Set(),
          fullRefresh: false,
          profile: 'default',
          sessionIds: new Set(['s-proj-untitled']),
          treeChanged: false
        }
      ],
      'local'
    )

    expect(result.fallbackToFullRefresh).toBe(true)
    expect($projectTree.get()[0]?.previewSessions?.[0]?.preview).toBe('Original first prompt preview')
    expect($projectTree.get()[0]?.previewSessions?.[0]?.last_active).toBe(5000)
    expect($projectTree.get()[0]?.shelfSessions?.[0]?.preview).toBe('Original first prompt preview')
    expect($projectTree.get()[0]?.repos[0]?.groups[0]?.sessions[0]?.preview).toBe('Original first prompt preview')
    expect($portalProjectSessions.get()[portalKey]?.sessions?.[0]?.preview).toBe('Original first prompt preview')
    expect($portalProjectSessions.get()[portalKey]?.shelfSessions?.[0]?.preview).toBe('Original first prompt preview')
    expect($portalNonExplicitShelfSessions.get()[ownerKey]?.[0]?.preview).toBe('Original first prompt preview')
  })

  it('scopes stale Portal project refreshes to the folder/repo owner and skips loose or unrelated projects', async () => {
    const owner = { connectionId: 'local', profile: 'default' }
    const ownerKey = agentSidebarKey(owner)
    const page1Row = makeSession({ id: 's-p1', last_active: 1000, source: 'cli', title: 'Page 1 chat' })
    const keyPaged = portalProjectCacheKey(owner, 'proj-paged')
    const keyOther = portalProjectCacheKey(owner, 'proj-other')
    const keyParent = portalProjectCacheKey(owner, 'proj-parent')
    const keyFolderless = portalProjectCacheKey(owner, 'proj-folderless')
    const keyWt = portalProjectCacheKey(owner, 'proj-wt')
    const keyCanon = portalProjectCacheKey(owner, 'proj-canon')
    const keyCafe = portalProjectCacheKey(owner, 'proj-cafe')
    const keyDriveRoot = portalProjectCacheKey(owner, 'proj-drive-root')
    const keyStrasse = portalProjectCacheKey(owner, 'proj-strasse')
    const keyDotlessI = portalProjectCacheKey(owner, 'proj-dotless-i')
    const keyUncatalogued = portalProjectCacheKey(owner, 'proj-uncatalogued')

    $portalAgentProjects.set({
      [ownerKey]: {
        projects: [
          { backend: true, createdAt: 1, id: 'proj-paged', name: 'Paged', path: '/work/paged' },
          { backend: true, createdAt: 2, id: 'proj-other', name: 'Other', path: '/work/other' },
          { backend: true, createdAt: 3, id: 'proj-parent', name: 'Parent', path: '/mono' },
          { backend: true, createdAt: 4, id: 'proj-nested', name: 'Nested', path: '/mono/sub' },
          { backend: true, createdAt: 5, id: 'proj-collapsed', name: 'Collapsed', path: '/collapsed' },
          { archived: true, backend: true, createdAt: 6, id: 'proj-archived', name: 'Old', path: '/old' },
          { backend: true, createdAt: 7, id: 'proj-folderless', name: 'Notes', path: null },
          { backend: true, createdAt: 8, id: 'proj-wt', name: 'Short WT', path: '/wt/x' },
          { backend: true, createdAt: 9, id: 'proj-canon', name: 'Canonical', path: '/canonical/repository' },
          { backend: true, createdAt: 10, id: 'proj-cafe', name: 'Café', path: '/caf\u00e9' },
          { backend: true, createdAt: 11, id: 'proj-drive-root', name: 'Drive C', path: 'C:\\' },
          { backend: true, createdAt: 12, id: 'proj-strasse', name: 'Straße', path: 'C:\\Stra\u00dfe' },
          { backend: true, createdAt: 13, id: 'proj-dotless-i', name: 'Dotless I', path: 'C:\\\u0131' }
        ],
        sessionProject: {}
      }
    })
    const truncatedEntry = {
      failed: false,
      hasMore: true,
      loading: false,
      nextCursor: 'cursor-1',
      paged: true,
      sessionCount: 30,
      sessionIds: ['s-p1'],
      sessions: [page1Row]
    }
    $portalProjectSessions.set({
      [keyCafe]: truncatedEntry,
      [keyCanon]: truncatedEntry,
      [keyDotlessI]: truncatedEntry,
      [keyDriveRoot]: truncatedEntry,
      [keyFolderless]: truncatedEntry,
      [keyOther]: truncatedEntry,
      [keyPaged]: truncatedEntry,
      [keyParent]: truncatedEntry,
      [keyStrasse]: truncatedEntry,
      [keyUncatalogued]: truncatedEntry,
      [keyWt]: truncatedEntry
    })

    const runDelta = (row: SessionInfo) => {
      getSessionMock.mockResolvedValueOnce(row)

      return applySessionsChangeDelta(
        [
          {
            connectionId: null,
            deletedIds: new Set(),
            fullRefresh: false,
            profile: 'default',
            sessionIds: new Set([row.id]),
            treeChanged: false
          }
        ],
        'local'
      )
    }

    // 1. Loose chat outside every project folder -> refreshes zero Portal projects.
    const loose = await runDelta(
      makeSession({ cwd: '/tmp/scratch', id: 's-loose', last_active: 2000, project_id: null, title: 'Loose' })
    )
    expect(loose.stalePortalProjects).toEqual([])

    // 2. Folder-inferred chat under /work/paged -> refreshes ONLY proj-paged (never proj-other / proj-parent / proj-folderless).
    const underPaged = await runDelta(
      makeSession({ cwd: '/work/paged/src', id: 's-paged-sub', last_active: 3000, project_id: null, title: 'Paged sub' })
    )
    expect(underPaged.stalePortalProjects).toEqual([
      { connectionId: 'local', profile: 'default', projectId: 'proj-paged' }
    ])

    // 3. External git worktree whose cwd sits outside /work/paged but git_repo_root points at /work/paged -> refreshes ONLY proj-paged.
    const worktree = await runDelta(
      makeSession({
        cwd: '/worktrees/paged-feat',
        git_repo_root: '/work/paged',
        id: 's-wt',
        last_active: 4000,
        project_id: null,
        title: 'Worktree'
      })
    )
    expect(worktree.stalePortalProjects).toEqual([
      { connectionId: 'local', profile: 'default', projectId: 'proj-paged' }
    ])

    // 4. Nested sub-project beats parent git_repo_root (longest folder wins) -> proj-nested is collapsed so proj-parent is NOT refreshed.
    const nested = await runDelta(
      makeSession({
        cwd: '/mono/sub/pkg',
        git_repo_root: '/mono',
        id: 's-nested',
        last_active: 5000,
        project_id: null,
        title: 'Nested'
      })
    )
    expect(nested.stalePortalProjects).toEqual([])

    // 5. Explicitly detached chat (`project_id: ''`) inside a project folder -> refreshes zero Portal projects.
    const detached = await runDelta(
      makeSession({ cwd: '/work/paged/src', id: 's-detached', last_active: 6000, project_id: '', title: 'Detached' })
    )
    expect(detached.stalePortalProjects).toEqual([])

    // 6. Explicit active project_id pointing at a collapsed project -> does NOT fall back to folder owner proj-paged.
    const explicitCollapsed = await runDelta(
      makeSession({
        cwd: '/work/paged/src',
        id: 's-explicit-other',
        last_active: 7000,
        project_id: 'proj-collapsed',
        title: 'Collapsed owner'
      })
    )
    expect(explicitCollapsed.stalePortalProjects).toEqual([])

    // 7. Archived project_id falls through to active folder prefix -> refreshes ONLY proj-paged.
    const archivedFallback = await runDelta(
      makeSession({
        cwd: '/work/paged/src',
        id: 's-archived-proj',
        last_active: 8000,
        project_id: 'proj-archived',
        title: 'Archived owner fallback'
      })
    )
    expect(archivedFallback.stalePortalProjects).toEqual([
      { connectionId: 'local', profile: 'default', projectId: 'proj-paged' }
    ])

    // 8. Equal segment-depth tie between cwd (`/wt/x`, 2 segs) and git_repo_root (`/canonical/repository`, 2 segs)
    //    keeps `cwd` regardless of character length (A1, parity with backend `_project_for_session`).
    const equalDepthTie = await runDelta(
      makeSession({
        cwd: '/wt/x/chat',
        git_repo_root: '/canonical/repository',
        id: 's-tie',
        last_active: 9000,
        project_id: null,
        title: 'Equal depth tie'
      })
    )
    expect(equalDepthTie.stalePortalProjects).toEqual([
      { connectionId: 'local', profile: 'default', projectId: 'proj-wt' }
    ])

    // 9. Mixed Unicode normalization: NFC project folder (`/caf\u00e9`) matches NFD cwd (`/cafe\u0301/notes`) (A3).
    const unicodeNormalized = await runDelta(
      makeSession({
        cwd: '/cafe\u0301/notes',
        id: 's-nfd',
        last_active: 10000,
        project_id: null,
        title: 'NFD cwd'
      })
    )
    expect(unicodeNormalized.stalePortalProjects).toEqual([
      { connectionId: 'local', profile: 'default', projectId: 'proj-cafe' }
    ])

    // 10. Windows drive root (`C:\`) matches `C:\work` (A4: detect Windows path before stripping separators).
    const driveRoot = await runDelta(
      makeSession({
        cwd: 'C:\\work',
        id: 's-drive-root',
        last_active: 10500,
        project_id: null,
        title: 'Drive root'
      })
    )
    expect(driveRoot.stalePortalProjects).toEqual([
      { connectionId: 'local', profile: 'default', projectId: 'proj-drive-root' }
    ])

    // 11. Windows Unicode case folding: `C:\Straße` matches `C:\STRASSE\chat` and `C:\STRAẞE\chat`,
    //     while ASCII `C:\i\chat` stays distinct from dotless `C:\ı` (falls back to `C:\` drive root, never `proj-dotless-i`) (A6).
    const unicodeFold = await runDelta(
      makeSession({
        cwd: 'C:\\STRASSE\\chat',
        id: 's-strasse',
        last_active: 10800,
        project_id: null,
        title: 'Straße'
      })
    )
    expect(unicodeFold.stalePortalProjects).toEqual([
      { connectionId: 'local', profile: 'default', projectId: 'proj-strasse' }
    ])
    const capitalSharpS = await runDelta(
      makeSession({
        cwd: 'C:\\STRA\u1e9eE\\chat',
        id: 's-capital-sharp-s',
        last_active: 10850,
        project_id: null,
        title: 'Capital Sharp S'
      })
    )
    expect(capitalSharpS.stalePortalProjects).toEqual([
      { connectionId: 'local', profile: 'default', projectId: 'proj-strasse' }
    ])
    const dotlessNonMatch = await runDelta(
      makeSession({
        cwd: 'C:\\i\\chat',
        id: 's-ascii-i',
        last_active: 10900,
        project_id: null,
        title: 'ASCII i'
      })
    )
    expect(dotlessNonMatch.stalePortalProjects).toEqual([
      { connectionId: 'local', profile: 'default', projectId: 'proj-drive-root' }
    ])

    // 12. Shared resolver agrees with delta routing on external worktrees (A5).
    expect(
      resolvePortalProjectForSession($portalAgentProjects.get()[ownerKey], {
        cwd: '/worktrees/paged-feat',
        git_repo_root: '/work/paged',
        id: 's-wt',
        project_id: null
      })
    ).toBe('proj-paged')

    // 13. Empty catalog does not fan out to truncated cached entries on a loose chat (A2).
    $portalAgentProjects.set({})
    const emptyCatalogLoose = await runDelta(
      makeSession({ cwd: '/tmp/scratch', id: 's-loose-empty', last_active: 11000, project_id: null, title: 'Loose 2' })
    )
    expect(emptyCatalogLoose.stalePortalProjects).toEqual([])
  })

  it('updates project totalTokens and totalCostUsd on steady-state replies and subtracts them on deletion', async () => {
    const row1 = makeSession({
      actual_cost_usd: 0.12,
      id: 's-tot-1',
      input_tokens: 100,
      last_active: 1000,
      output_tokens: 50,
      project_id: 'proj-tot',
      title: 'Chat 1'
    })
    const row2 = makeSession({
      estimated_cost_usd: 0.05,
      id: 's-tot-2',
      input_tokens: 200,
      last_active: 900,
      output_tokens: 50,
      project_id: 'proj-tot',
      title: 'Chat 2'
    })
    $sessions.set([row1, row2])
    $projectTree.set([
      {
        id: 'proj-tot',
        label: 'Totals Proj',
        lastActive: 1000,
        path: '/tot',
        previewSessions: [row1, row2],
        repos: [
          {
            groups: [{ id: 'g1', label: 'main', path: '/tot', sessionCount: 2, sessions: [row1, row2] }],
            id: 'r1',
            label: 'repo-tot',
            path: '/tot',
            sessionCount: 2
          }
        ],
        sessionCount: 2,
        sessionIds: ['s-tot-1', 's-tot-2'],
        totalCostUsd: 0.17,
        totalTokens: 400
      }
    ])

    // Reply adds +300 tokens and +$0.08 cost to s-tot-1.
    getSessionMock.mockResolvedValueOnce(
      makeSession({
        actual_cost_usd: 0.2,
        id: 's-tot-1',
        input_tokens: 300,
        last_active: 2000,
        output_tokens: 150,
        project_id: 'proj-tot',
        title: 'Chat 1'
      })
    )
    await applySessionsChangeDelta(
      [
        {
          connectionId: null,
          deletedIds: new Set(),
          fullRefresh: false,
          profile: 'default',
          sessionIds: new Set(['s-tot-1']),
          treeChanged: false
        }
      ],
      'local'
    )
    expect($projectTree.get()[0]?.totalTokens).toBe(700)
    expect($projectTree.get()[0]?.totalCostUsd).toBeCloseTo(0.25, 6)

    // Deleting s-tot-1 subtracts its 450 tokens and $0.20, leaving row2's 250 tokens and $0.05.
    await applySessionsChangeDelta(
      [
        {
          connectionId: null,
          deletedIds: new Set(['s-tot-1']),
          fullRefresh: false,
          profile: 'default',
          sessionIds: new Set(),
          treeChanged: false
        }
      ],
      'local'
    )
    expect($projectTree.get()[0]?.totalTokens).toBe(250)
    expect($projectTree.get()[0]?.totalCostUsd).toBeCloseTo(0.05, 6)
  })

  it('requests a project-tree refresh when totals cannot be delta-adjusted for an uncached sessionIds-only row, while keeping zero-count fast path', async () => {
    $projectTree.set([
      {
        id: 'proj-uncached',
        label: 'Uncached Totals',
        lastActive: 1000,
        path: '/u',
        previewSessions: [],
        repos: [
          {
            groups: [{ id: 'g1', label: 'main', path: '/u', sessionCount: 2, sessions: [] }],
            id: 'r1',
            label: 'repo-u',
            path: '/u',
            sessionCount: 2
          }
        ],
        sessionCount: 2,
        sessionIds: ['s-uncached-1', 's-uncached-2'],
        totalCostUsd: 0.4,
        totalTokens: 1000
      }
    ])

    // Reply for an uncached row listed in sessionIds -> cannot compute old-vs-new totals locally -> requests tree refresh.
    getSessionMock.mockResolvedValueOnce(
      makeSession({
        actual_cost_usd: 0.25,
        id: 's-uncached-1',
        input_tokens: 400,
        last_active: 2000,
        output_tokens: 200,
        project_id: 'proj-uncached',
        title: 'Uncached reply'
      })
    )
    const replyRes = await applySessionsChangeDelta(
      [
        {
          connectionId: null,
          deletedIds: new Set(),
          fullRefresh: false,
          profile: 'default',
          sessionIds: new Set(['s-uncached-1']),
          treeChanged: false
        }
      ],
      'local'
    )
    expect(replyRes.needsProjectTreeRefresh).toBe(true)

    // Deleting an uncached row from a non-empty single-lane project -> cannot subtract unknown contribution -> requests tree refresh.
    const delOne = await applySessionsChangeDelta(
      [
        {
          connectionId: null,
          deletedIds: new Set(['s-uncached-2']),
          fullRefresh: false,
          profile: 'default',
          sessionIds: new Set(),
          treeChanged: false
        }
      ],
      'local'
    )
    expect(delOne.needsProjectTreeRefresh).toBe(true)

    // Deleting the last remaining row -> count reaches 0 -> zeroes totals cleanly without needing a refresh.
    $projectTree.set([
      {
        id: 'proj-last',
        label: 'Last Row',
        lastActive: 1000,
        path: '/last',
        previewSessions: [],
        repos: [
          {
            groups: [{ id: 'g1', label: 'main', path: '/last', sessionCount: 1, sessions: [] }],
            id: 'r1',
            label: 'repo-last',
            path: '/last',
            sessionCount: 1
          }
        ],
        sessionCount: 1,
        sessionIds: ['s-only'],
        totalCostUsd: 0.3,
        totalTokens: 500
      }
    ])
    const delLast = await applySessionsChangeDelta(
      [
        {
          connectionId: null,
          deletedIds: new Set(['s-only']),
          fullRefresh: false,
          profile: 'default',
          sessionIds: new Set(),
          treeChanged: false
        }
      ],
      'local'
    )
    expect(delLast.needsProjectTreeRefresh).toBe(false)
    expect($projectTree.get()[0]?.totalTokens).toBe(0)
    expect($projectTree.get()[0]?.totalCostUsd).toBe(0)
  })

  it('keeps a reaped session at its real last activity instead of jumping it to ended_at', async () => {
    const active = makeSession({ id: 's-live', last_active: 5000, title: 'Live chat' })
    const idle = makeSession({ id: 's-idle', last_active: 1000, title: 'Idle chat', unread: false })
    setSessions([active, idle])

    // A background close (orphan reap / idle timeout) stamps ended_at = now
    // without touching last_activity_at or any message timestamp.
    getSessionMock.mockResolvedValueOnce(
      makeSession({ ended_at: 9000, id: 's-idle', is_active: false, last_active: 1000, title: 'Idle chat', unread: false })
    )

    const result = await applySessionsChangeDelta(
      [
        {
          connectionId: null,
          deletedIds: new Set(),
          fullRefresh: false,
          profile: 'default',
          sessionIds: new Set(['s-idle']),
          treeChanged: false
        }
      ],
      'local'
    )

    expect(result).toEqual({ fallbackToFullRefresh: false, needsProjectTreeRefresh: false, stalePortalProjects: [], touchedArchived: false })
    const patched = $sessions.get().find(r => r.id === 's-idle')
    expect(patched?.ended_at).toBe(9000)
    expect(patched?.last_active).toBe(1000)
    expect($sessions.get().map(r => r.id)).toEqual(['s-live', 's-idle'])
  })

  it('does not flip a read session back to unread when only ended_at moves past last_read_at', async () => {
    const idle = makeSession({ id: 's-idle-read', last_active: 1000, message_count: 2, unread: false })
    setSessions([idle])

    // Legacy detail payload: no explicit `unread`, raw `last_read_at`, unchanged message_count.
    getSessionMock.mockResolvedValueOnce({
      ...makeSession({ ended_at: 9000, id: 's-idle-read', is_active: false, last_active: 1000, message_count: 2 }),
      last_read_at: 1050,
      unread: undefined
    })

    await applySessionsChangeDelta(
      [
        {
          connectionId: null,
          deletedIds: new Set(),
          fullRefresh: false,
          profile: 'default',
          sessionIds: new Set(['s-idle-read']),
          treeChanged: false
        }
      ],
      'local'
    )

    const patched = $sessions.get().find(r => r.id === 's-idle-read')
    expect(patched?.unread).toBe(false)
    expect(patched?.last_active).toBe(1000)
  })

  it('does not bubble a reaped session ended_at into its project lastActive', async () => {
    const top = makeSession({ id: 's-proj-top', last_active: 2000, title: 'Top' })
    const idle = makeSession({ id: 's-proj-idle', last_active: 1000, title: 'Idle' })
    setSessions([top, idle])
    $projectTree.set([
      {
        id: 'proj-reap',
        label: 'Reap Project',
        lastActive: 2000,
        path: '/repo/reap',
        previewSessions: [top, idle],
        repos: [],
        sessionCount: 2,
        sessionIds: ['s-proj-top', 's-proj-idle']
      }
    ])

    getSessionMock.mockResolvedValueOnce(
      makeSession({ ended_at: 9000, id: 's-proj-idle', is_active: false, last_active: 1000, title: 'Idle' })
    )

    await applySessionsChangeDelta(
      [
        {
          connectionId: null,
          deletedIds: new Set(),
          fullRefresh: false,
          profile: 'default',
          sessionIds: new Set(['s-proj-idle']),
          treeChanged: false
        }
      ],
      'local'
    )

    const project = $projectTree.get()[0]
    expect(project?.lastActive).toBe(2000)
    expect(project?.previewSessions?.map(r => r.id)).toEqual(['s-proj-top', 's-proj-idle'])
  })

  it('does not flag needsProjectTreeRefresh for an unpinned session outside all truncated folder-backed projects', async () => {
    const page1Row = makeSession({ id: 's-p1', last_active: 1000, source: 'cli', title: 'Page 1' })
    const delta = (id: string) =>
      applySessionsChangeDelta(
        [{ connectionId: null, deletedIds: new Set(), fullRefresh: false, profile: 'default', sessionIds: new Set([id]), treeChanged: false }],
        'local'
      )

    $projectTree.set([
      { hasMore: true, id: 'proj-alpha', label: 'Alpha', lastActive: 1000, path: '/srv/workspaces/alpha', previewSessions: [page1Row], repos: [], sessionCount: 30, sessionIds: ['s-p1'] }
    ])

    // Unpinned session in /srv/workspaces/home (outside alpha) -> no tree reload.
    getSessionMock.mockResolvedValueOnce(makeSession({ cwd: '/srv/workspaces/home', id: 's-home', last_active: 2000, project_id: null, source: 'cli' }))
    expect((await delta('s-home')).needsProjectTreeRefresh).toBe(false)

    // Unpinned session inside /srv/workspaces/alpha/sub -> still flags tree reload.
    getSessionMock.mockResolvedValueOnce(makeSession({ cwd: '/srv/workspaces/alpha/sub', id: 's-alpha-old', last_active: 3000, project_id: null, source: 'cli' }))
    expect((await delta('s-alpha-old')).needsProjectTreeRefresh).toBe(true)

    // With a truncated isNoProject ("Home") bucket, an outside session still flags tree reload.
    $projectTree.set([
      ...$projectTree.get(),
      { hasMore: true, id: 'home-bucket', isNoProject: true, label: 'Home', lastActive: 1000, path: null, previewSessions: [page1Row], repos: [], sessionCount: 50, sessionIds: ['s-p1'] }
    ])
    getSessionMock.mockResolvedValueOnce(makeSession({ cwd: '/srv/workspaces/home', id: 's-home-2', last_active: 4000, project_id: null, source: 'cli' }))
    expect((await delta('s-home-2')).needsProjectTreeRefresh).toBe(true)
  })

  it('preserves is_running across mid-turn deltas and clears it when the backend reports is_running=false (#175950)', async () => {
    const owner = { connectionId: null, profile: 'default' }
    const ownerKey = agentSidebarKey(owner)
    const homeRunning = makeSession({ id: 'cli-run', is_active: true, is_running: true, last_active: 1000 })
    setSessions([makeSession({ id: 'cli-run', is_active: true, last_active: 1000 })])
    setPortalNoProjectPreviewSessions(owner, [homeRunning])
    $projectTree.set([
      {
        id: '__no_project__',
        isNoProject: true,
        label: 'Home',
        lastActive: 1000,
        path: '',
        previewSessions: [homeRunning],
        repos: [],
        sessionCount: 1,
        sessionIds: ['cli-run']
      }
    ])

    const notice = {
      connectionId: null,
      deletedIds: new Set<string>(),
      fullRefresh: false,
      profile: 'default',
      sessionIds: new Set(['cli-run']),
      treeChanged: false
    }

    // Older backend delta (omits is_running) during a live turn must not clear cached is_running=true.
    getSessionMock.mockResolvedValueOnce(makeSession({ id: 'cli-run', is_active: true, last_active: 1010, message_count: 3 }))
    await applySessionsChangeDelta([notice], 'local')
    expect($portalNoProjectPreviewSessions.get()[ownerKey]?.[0]?.is_running).toBe(true)
    expect($projectTree.get()[0]?.previewSessions?.[0]?.is_running).toBe(true)

    // New backend end-of-turn delta (is_running=false, 300s is_active still true) clears is_running immediately.
    getSessionMock.mockResolvedValueOnce(
      makeSession({ id: 'cli-run', is_active: true, is_running: false, last_active: 1020, message_count: 4 })
    )
    await applySessionsChangeDelta([notice], 'local')
    expect($sessions.get().find(r => r.id === 'cli-run')?.is_running).toBe(false)
    expect($portalNoProjectPreviewSessions.get()[ownerKey]?.[0]?.is_running).toBe(false)
    expect($projectTree.get()[0]?.previewSessions?.[0]?.is_running).toBe(false)
  })
})
