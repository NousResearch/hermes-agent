// @vitest-environment jsdom
import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import {
  createPortalProjectSyncQueue,
  recordProjectsNoticeForPortalSync,
  recordSessionsNoticeForPortalSync,
  selectPortalOwnersForSyncQueue
} from '@/app/chat/sidebar/portal/use-sync-portal-backend-projects'
import { handleLifecycleEvent } from '@/app/session/hooks/use-message-stream/gateway-event/lifecycle'
import type { GatewayEventContext } from '@/app/session/hooks/use-message-stream/gateway-event/types'
import type { SessionInfo } from '@/hermes'
import { nextDeltaFenceTick, recordDeltaRefreshCommit } from '@/store/delta-refresh-watermarks'
import {
  $changeEventsAvailable,
  $projectsChangeTick,
  $sessionsChangeTick,
  notifyProjectsChanged,
  notifySessionsChanged,
  projectsChangeNoticeForTick,
  resetLiveSync,
  sessionsChangeNoticeForTick
} from '@/store/live-sync'
import { $portalProjectSessions, portalProjectCacheKey } from '@/store/portal-projects'
import { $activeGatewayProfile, setShowAllProfiles } from '@/store/profile'
import { $sessions, setSessions } from '@/store/session'
import { $sessionTiles } from '@/store/session-states'
import { $shellChoice } from '@/store/shell-variant'

const mockState = vi.hoisted(() => ({
  getLatestSessionMessages: vi.fn(),
  getSession: vi.fn(),
  refreshProjects: vi.fn(),
  refreshProjectTree: vi.fn(),
  sharedPrimaryRoute: vi.fn()
}))

vi.mock('@/hermes', async importOriginal => {
  const actual = await importOriginal<Record<string, unknown>>()

  return {
    ...actual,
    getLatestSessionMessages: (...args: unknown[]) => mockState.getLatestSessionMessages(...args),
    getSession: (...args: unknown[]) => mockState.getSession(...args)
  }
})

vi.mock('@/store/gateway-shared-route', async importOriginal => {
  const actual = await importOriginal<Record<string, unknown>>()

  return {
    ...actual,
    sharedPrimaryRoute: (...args: unknown[]) => mockState.sharedPrimaryRoute(...args)
  }
})

vi.mock('@/store/projects', async importOriginal => {
  const actual = await importOriginal<Record<string, unknown>>()

  return {
    ...actual,
    refreshProjects: (...args: unknown[]) => mockState.refreshProjects(...args),
    refreshProjectTree: (...args: unknown[]) => mockState.refreshProjectTree(...args)
  }
})

import { resetLiveRuntimeTracking, useBackgroundSync } from './use-background-sync'

const noop = () => undefined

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
    preview: 'Hello',
    profile: 'default',
    source: 'desktop',
    started_at: 1000,
    title: 'Chat',
    tool_call_count: 0,
    ...overrides
  }
}

function makeLifecycleCtx(
  event: Record<string, unknown>,
  fromActiveSource: boolean
): GatewayEventContext {
  return {
    deps: {
      activeSessionIdRef: { current: null },
      activeStoredSessionIdRef: { current: null },
      requestActiveTranscriptRefresh: vi.fn(),
      setActiveSessionState: vi.fn(),
      setSessions: vi.fn(),
      updateSessionState: vi.fn()
    },
    event: event as unknown as GatewayEventContext['event'],
    fromActiveSource: () => fromActiveSource,
    payload: event.payload,
    sessionId: null,
    updateSession: vi.fn()
  } as unknown as GatewayEventContext
}

describe('HADESK-357 scoped change-notice routing in Desktop', () => {
  beforeEach(() => {
    vi.useFakeTimers()
    vi.clearAllMocks()
    mockState.getSession.mockReset()
    resetLiveSync()
    resetLiveRuntimeTracking()
    $sessionsChangeTick.set(0)
    $projectsChangeTick.set(0)
    $changeEventsAvailable.set(true)
    $activeGatewayProfile.set('default')
    setShowAllProfiles(false)
    $shellChoice.set(false)
    $sessionTiles.set([])
    setSessions([
      makeSession({ id: 's-def-1', last_active: 1000, preview: 'Hello', title: 'Default chat 1' }),
      makeSession({ id: 's-def-2', last_active: 900, preview: 'World', title: 'Default chat 2' })
    ])
    mockState.sharedPrimaryRoute.mockResolvedValue(false)
    mockState.refreshProjects.mockResolvedValue(undefined)
    mockState.refreshProjectTree.mockResolvedValue(undefined)
    mockState.getLatestSessionMessages.mockResolvedValue({ messages: [] })
  })

  afterEach(() => {
    cleanup()
    vi.useRealTimers()
  })

  it('ignores sessions.changed for an untouched profile and remote connection (0 RPCs)', async () => {
    const refreshSessions = vi.fn().mockResolvedValue(undefined)
    const refreshMessagingSessions = vi.fn().mockResolvedValue(undefined)
    const refreshActiveTranscript = vi.fn()
    const requestGateway = vi.fn().mockResolvedValue({ sessions: [] })

    const { unmount } = renderHook(() =>
      useBackgroundSync({
        activeConnectionId: 'local',
        activeGatewayProfile: 'default',
        activeIsMessaging: false,
        activeSessionId: 'rt-1',
        activeStoredSessionId: 's-def-1',
        freshDraftReady: false,
        gatewayState: 'open',
        refreshActiveTranscript,
        refreshCronJobs: noop,
        refreshCurrentModel: noop,
        refreshHermesConfig: noop,
        refreshMessagingSessions,
        refreshSessions,
        requestGateway,
        updateSessionState: vi.fn()
      })
    )

    await act(async () => {
      await Promise.resolve()
    })
    refreshSessions.mockClear()
    refreshMessagingSessions.mockClear()
    refreshActiveTranscript.mockClear()
    mockState.refreshProjectTree.mockClear()
    requestGateway.mockClear()

    // Unrelated profile on local gateway.
    act(() => {
      notifySessionsChanged(
        {
          broadcast_id: 'other-prof-1',
          changes: [{ profile: 'coder', seq: 1, session_ids: ['s-coder-1'], tree_changed: false }],
          profiles: ['coder']
        },
        { connectionId: 'local', replayEpoch: 'ep-1' }
      )
      vi.advanceTimersByTime(6_000)
    })

    // Unrelated remote connection even for profile='default'.
    act(() => {
      notifySessionsChanged(
        {
          broadcast_id: 'remote-1',
          changes: [{ profile: 'default', seq: 1, session_ids: ['s-home-1'], tree_changed: true }],
          profiles: ['default']
        },
        { connectionId: 'homelab', replayEpoch: 'ep-home' }
      )
      vi.advanceTimersByTime(6_000)
    })

    expect(refreshSessions).not.toHaveBeenCalled()
    expect(refreshMessagingSessions).not.toHaveBeenCalled()
    expect(mockState.refreshProjectTree).not.toHaveBeenCalled()
    expect(mockState.getSession).not.toHaveBeenCalled()
    expect(requestGateway).not.toHaveBeenCalled()
    expect(refreshActiveTranscript).not.toHaveBeenCalled()

    // In Portal multi-agent mode ($portalPreferred=true), coder's steady-state
    // update patches ONLY the named row via getSession without full list/tree/live-status RPCs.
    $shellChoice.set(true)
    mockState.getSession.mockResolvedValueOnce(
      makeSession({
        id: 's-coder-2',
        last_active: 2500,
        message_count: 3,
        profile: 'coder',
        title: 'Coder chat 2'
      })
    )
    await act(async () => {
      notifySessionsChanged(
        {
          broadcast_id: 'portal-coder-2',
          changes: [{ profile: 'coder', seq: 2, session_ids: ['s-coder-2'], tree_changed: false }],
          profiles: ['coder']
        },
        { connectionId: 'local', replayEpoch: 'ep-1' }
      )
      await Promise.resolve()
      await Promise.resolve()
    })

    expect(mockState.getSession).toHaveBeenCalledTimes(1)
    expect(mockState.getSession).toHaveBeenCalledWith('s-coder-2', { connectionId: 'local', profile: 'coder' })
    expect(refreshSessions).not.toHaveBeenCalled()
    expect(mockState.refreshProjectTree).not.toHaveBeenCalled()
    expect(requestGateway).not.toHaveBeenCalled()
    expect(refreshActiveTranscript).not.toHaveBeenCalled()

    // In Portal mode with a visible remote connection row ('homelab'), a steady-state
    // notice from 'homelab' patches that remote row via getSession without touching local status/tree.
    setSessions([
      ...$sessions.get(),
      makeSession({
        connection_id: 'homelab',
        id: 's-home-1',
        last_active: 1200,
        profile: 'default',
        title: 'Homelab old'
      })
    ])
    mockState.getSession.mockClear()
    mockState.getSession.mockResolvedValueOnce(
      makeSession({
        connection_id: 'homelab',
        id: 's-home-1',
        last_active: 3000,
        message_count: 5,
        profile: 'default',
        title: 'Homelab updated'
      })
    )
    await act(async () => {
      vi.advanceTimersByTime(10_100)
      notifySessionsChanged(
        {
          broadcast_id: 'portal-home-2',
          changes: [{ profile: 'default', seq: 2, session_ids: ['s-home-1'], tree_changed: false }],
          profiles: ['default']
        },
        { connectionId: 'homelab', replayEpoch: 'ep-home' }
      )
      await Promise.resolve()
      await Promise.resolve()
    })

    expect(mockState.getSession).toHaveBeenCalledTimes(1)
    expect(mockState.getSession).toHaveBeenCalledWith('s-home-1', { connectionId: 'homelab', profile: 'default' })
    expect($sessions.get().find(r => r.id === 's-home-1')?.title).toBe('Homelab updated')
    expect(refreshSessions).not.toHaveBeenCalled()
    expect(mockState.refreshProjectTree).not.toHaveBeenCalled()
    expect(requestGateway).not.toHaveBeenCalled()

    unmount()
  })

  it('patches only the changed chat row via getSession without full list/tree/transcript refreshes when tree_changed is false', async () => {
    const refreshSessions = vi.fn().mockResolvedValue(undefined)
    const refreshMessagingSessions = vi.fn().mockResolvedValue(undefined)
    const refreshActiveTranscript = vi.fn()
    const requestGateway = vi.fn().mockResolvedValue({ sessions: [] })

    mockState.getSession.mockResolvedValueOnce(
      makeSession({
        id: 's-def-2',
        last_active: 2000,
        message_count: 4,
        preview: null,
        started_at: 900,
        title: 'Updated chat 2'
      })
    )

    const { unmount } = renderHook(() =>
      useBackgroundSync({
        activeConnectionId: 'local',
        activeGatewayProfile: 'default',
        activeIsMessaging: false,
        activeSessionId: 'rt-1',
        activeStoredSessionId: 's-def-1', // viewing s-def-1, NOT s-def-2!
        freshDraftReady: false,
        gatewayState: 'open',
        refreshActiveTranscript,
        refreshCronJobs: noop,
        refreshCurrentModel: noop,
        refreshHermesConfig: noop,
        refreshMessagingSessions,
        refreshSessions,
        requestGateway,
        updateSessionState: vi.fn()
      })
    )

    await act(async () => {
      await Promise.resolve()
    })
    refreshSessions.mockClear()
    refreshMessagingSessions.mockClear()
    refreshActiveTranscript.mockClear()
    mockState.refreshProjectTree.mockClear()
    requestGateway.mockClear()

    await act(async () => {
      notifySessionsChanged(
        {
          broadcast_id: 'delta-1',
          changes: [{ profile: 'default', seq: 1, session_ids: ['s-def-2'], tree_changed: false }],
          profiles: ['default']
        },
        { connectionId: 'local', replayEpoch: 'ep-1' }
      )
      await Promise.resolve()
      await Promise.resolve()
    })

    expect(mockState.getSession).toHaveBeenCalledTimes(1)
    expect(mockState.getSession).toHaveBeenCalledWith('s-def-2', { connectionId: 'local', profile: 'default' })
    expect($sessions.get().find(r => r.id === 's-def-2')?.title).toBe('Updated chat 2')
    expect(refreshSessions).not.toHaveBeenCalled()
    expect(refreshMessagingSessions).not.toHaveBeenCalled()
    expect(mockState.refreshProjectTree).not.toHaveBeenCalled()
    expect(refreshActiveTranscript).not.toHaveBeenCalled()
    expect(requestGateway).toHaveBeenCalledWith('session.active_list', {})

    // Now update the ACTIVE transcript s-def-1 with tree_changed: true -> transcript + tree refresh, still no full list!
    mockState.getSession.mockResolvedValueOnce(
      makeSession({
        id: 's-def-1',
        last_active: 3000,
        message_count: 5,
        preview: null,
        started_at: 1000,
        title: 'Updated chat 1'
      })
    )

    await act(async () => {
      vi.advanceTimersByTime(10_100)
      notifySessionsChanged(
        {
          broadcast_id: 'delta-2',
          changes: [{ profile: 'default', seq: 2, session_ids: ['s-def-1'], tree_changed: true }],
          profiles: ['default']
        },
        { connectionId: 'local', replayEpoch: 'ep-1' }
      )
      await Promise.resolve()
      await Promise.resolve()
    })

    expect(refreshSessions).not.toHaveBeenCalled()
    expect(mockState.refreshProjectTree).toHaveBeenCalledTimes(1)
    expect(refreshActiveTranscript).toHaveBeenCalledTimes(1)

    unmount()
  })

  it('falls back to full list + tree refresh on sequence gap or legacy empty payload', async () => {
    const refreshSessions = vi.fn().mockResolvedValue(undefined)
    const refreshMessagingSessions = vi.fn().mockResolvedValue(undefined)
    const refreshActiveTranscript = vi.fn()
    const requestGateway = vi.fn().mockResolvedValue({ sessions: [] })

    mockState.getSession.mockResolvedValue(
      makeSession({
        id: 's-def-1',
        last_active: 2000,
        message_count: 3,
        title: 'Default chat 1'
      })
    )

    const { unmount } = renderHook(() =>
      useBackgroundSync({
        activeConnectionId: 'local',
        activeGatewayProfile: 'default',
        activeIsMessaging: false,
        activeSessionId: 'rt-1',
        activeStoredSessionId: 's-def-1',
        freshDraftReady: false,
        gatewayState: 'open',
        refreshActiveTranscript,
        refreshCronJobs: noop,
        refreshCurrentModel: noop,
        refreshHermesConfig: noop,
        refreshMessagingSessions,
        refreshSessions,
        requestGateway,
        updateSessionState: vi.fn()
      })
    )

    await act(async () => {
      await Promise.resolve()
    })
    refreshSessions.mockClear()
    refreshMessagingSessions.mockClear()
    mockState.refreshProjectTree.mockClear()
    requestGateway.mockClear()

    // Seed seq=1.
    await act(async () => {
      notifySessionsChanged(
        {
          broadcast_id: 'gap-1',
          changes: [{ profile: 'default', seq: 1, session_ids: ['s-def-1'], tree_changed: false }],
          profiles: ['default']
        },
        { connectionId: 'local', replayEpoch: 'ep-1' }
      )
      await Promise.resolve()
    })
    expect(refreshSessions).not.toHaveBeenCalled()

    // Skip seq=2 -> arrive at seq=3: must fall back to full refresh!
    await act(async () => {
      vi.advanceTimersByTime(10_100)
      notifySessionsChanged(
        {
          broadcast_id: 'gap-3',
          changes: [{ profile: 'default', seq: 3, session_ids: ['s-def-2'], tree_changed: false }],
          profiles: ['default']
        },
        { connectionId: 'local', replayEpoch: 'ep-1' }
      )
      await Promise.resolve()
    })

    expect(refreshSessions).toHaveBeenCalledTimes(1)
    expect(refreshMessagingSessions).not.toHaveBeenCalled()
    expect(mockState.refreshProjectTree).toHaveBeenCalledTimes(1)
    // Legacy empty `{}` payload also falls back to full refresh.
    await act(async () => {
      vi.advanceTimersByTime(10_100)
      notifySessionsChanged({})
      await Promise.resolve()
    })

    expect(refreshSessions).toHaveBeenCalledTimes(2)
    expect(mockState.refreshProjectTree).toHaveBeenCalledTimes(2)

    unmount()
  })

  it('scopes projects.changed by active profile and ALL_PROFILES tree view', () => {
    const requestGateway = vi.fn().mockResolvedValue({ sessions: [] })

    const { unmount } = renderHook(() =>
      useBackgroundSync({
        activeConnectionId: 'local',
        activeGatewayProfile: 'default',
        activeIsMessaging: false,
        activeSessionId: null,
        activeStoredSessionId: null,
        freshDraftReady: false,
        gatewayState: 'open',
        refreshActiveTranscript: noop,
        refreshCronJobs: noop,
        refreshCurrentModel: noop,
        refreshHermesConfig: noop,
        refreshMessagingSessions: noop,
        refreshSessions: noop,
        requestGateway,
        updateSessionState: vi.fn()
      })
    )

    // Single-profile view on 'default': 'coder' projects.changed does 0 refreshes.
    act(() => {
      notifyProjectsChanged(
        { broadcast_id: 'p-1', profile_seqs: { coder: 1 }, profiles: ['coder'] },
        { connectionId: 'local', replayEpoch: 'ep-1' }
      )
    })
    expect(mockState.refreshProjects).not.toHaveBeenCalled()
    expect(mockState.refreshProjectTree).not.toHaveBeenCalled()

    // Switch tree view to ALL_PROFILES: 'coder' projects.changed refreshes tree only, not active 'default' projects list.
    setShowAllProfiles(true)
    act(() => {
      notifyProjectsChanged(
        { broadcast_id: 'p-2', profile_seqs: { coder: 2 }, profiles: ['coder'] },
        { connectionId: 'local', replayEpoch: 'ep-1' }
      )
    })
    expect(mockState.refreshProjects).not.toHaveBeenCalled()
    expect(mockState.refreshProjectTree).toHaveBeenCalledTimes(1)

    // Active profile 'default': refreshes both.
    act(() => {
      notifyProjectsChanged(
        { broadcast_id: 'p-3', profile_seqs: { default: 1 }, profiles: ['default'] },
        { connectionId: 'local', replayEpoch: 'ep-1' }
      )
    })
    expect(mockState.refreshProjects).toHaveBeenCalledTimes(1)
    expect(mockState.refreshProjectTree).toHaveBeenCalledTimes(2)

    unmount()
  })

  it('deduplicates cross-socket sessions.changed via lifecycle and scopes Portal sidebar syncs to affected owners only', () => {
    const agents = [
      { connectionId: null, profile: 'default' },
      { connectionId: null, profile: 'coder' },
      { connectionId: 'homelab', profile: 'default' }
    ]

    const frame = {
      payload: {
        broadcast_id: 'dup-frame-1',
        changes: [{ profile: 'coder', seq: 1, session_ids: ['s-c1'], tree_changed: false }],
        profiles: ['coder']
      },
      replayEpoch: 'ep-1',
      type: 'sessions.changed'
    }

    handleLifecycleEvent(makeLifecycleCtx(frame, true))
    handleLifecycleEvent(makeLifecycleCtx({ ...frame, connectionId: 'local' }, false))
    expect($sessionsChangeTick.get()).toBe(1)

    // Steady-state tree_changed: false -> Portal sync queue retains NOTHING (zero owners/row IDs).
    const steadyQueue = createPortalProjectSyncQueue()
    expect(recordSessionsNoticeForPortalSync(steadyQueue, sessionsChangeNoticeForTick($sessionsChangeTick.get()))).toBe(
      false
    )
    expect(steadyQueue.owners.size).toBe(0)
    expect(steadyQueue.unscoped).toBe(false)
    expect(steadyQueue.unscopedConnections.size).toBe(0)
    expect(selectPortalOwnersForSyncQueue(agents, steadyQueue)).toEqual([])

    // Structural tree_changed: true on coder -> Portal sidebar selects ONLY (null, 'coder').
    handleLifecycleEvent(
      makeLifecycleCtx(
        {
          payload: {
            broadcast_id: 'tree-coder-2',
            changes: [{ profile: 'coder', seq: 2, session_ids: ['s-c2'], tree_changed: true }],
            profiles: ['coder']
          },
          replayEpoch: 'ep-1',
          type: 'sessions.changed'
        },
        true
      )
    )
    const structQueue = createPortalProjectSyncQueue()
    expect(recordSessionsNoticeForPortalSync(structQueue, sessionsChangeNoticeForTick($sessionsChangeTick.get()))).toBe(
      true
    )
    expect(selectPortalOwnersForSyncQueue(agents, structQueue)).toEqual([{ connectionId: null, profile: 'coder' }])

    // Remote homelab projects.changed -> Portal sidebar selects ONLY ('homelab', 'default').
    handleLifecycleEvent(
      makeLifecycleCtx(
        {
          connectionId: 'homelab',
          payload: {
            broadcast_id: 'home-proj-1',
            profile_seqs: { default: 1 },
            profiles: ['default']
          },
          replayEpoch: 'ep-home',
          type: 'projects.changed'
        },
        false
      )
    )
    const projQueue = createPortalProjectSyncQueue()
    expect(recordProjectsNoticeForPortalSync(projQueue, projectsChangeNoticeForTick($projectsChangeTick.get()))).toBe(
      true
    )
    expect(selectPortalOwnersForSyncQueue(agents, projQueue)).toEqual([{ connectionId: 'homelab', profile: 'default' }])
  })

  it('does not let a scoped tile refresh cancel another tile whose transcript fetch is still in flight', async () => {
    $sessionTiles.set([
      { runtimeId: 'rt-tile-a', storedSessionId: 's-tile-a' },
      { runtimeId: 'rt-tile-b', storedSessionId: 's-tile-b' }
    ])

    let resolveTileA!: (payload: { messages: Array<{ content: string; role: string; timestamp: number }> }) => void
    mockState.getLatestSessionMessages.mockReset()
    mockState.getLatestSessionMessages.mockImplementation((sid: string) => {
      if (sid === 's-tile-a') {
        return new Promise(resolve => {
          resolveTileA = resolve
        })
      }

      return Promise.resolve({
        messages: [{ content: 'Reply for B', role: 'assistant', timestamp: 2000 }]
      })
    })
    mockState.getSession.mockResolvedValue(
      makeSession({ id: 's-tile-a', last_active: 2000, message_count: 3, title: 'Tile A' })
    )

    const updateSessionState = vi.fn()
    const { unmount } = renderHook(() =>
      useBackgroundSync({
        activeConnectionId: 'local',
        activeGatewayProfile: 'default',
        activeIsMessaging: false,
        activeSessionId: 'rt-main',
        activeStoredSessionId: 's-def-1',
        freshDraftReady: false,
        gatewayState: 'open',
        refreshActiveTranscript: noop,
        refreshCronJobs: noop,
        refreshCurrentModel: noop,
        refreshHermesConfig: noop,
        refreshMessagingSessions: noop,
        refreshSessions: noop,
        requestGateway: vi.fn().mockResolvedValue({ sessions: [] }),
        updateSessionState
      })
    )

    await act(async () => {
      await Promise.resolve()
    })
    updateSessionState.mockClear()

    // 1. Trigger scoped refresh for tile A; its transcript fetch stays pending.
    await act(async () => {
      notifySessionsChanged(
        {
          broadcast_id: 'tile-a-1',
          changes: [{ profile: 'default', seq: 1, session_ids: ['s-tile-a'], tree_changed: false }],
          profiles: ['default']
        },
        { connectionId: 'local', replayEpoch: 'ep-1' }
      )
      await Promise.resolve()
      await Promise.resolve()
    })

    // 2. While tile A is still awaiting its transcript, trigger scoped refresh for tile B.
    mockState.getSession.mockResolvedValue(
      makeSession({ id: 's-tile-b', last_active: 2100, message_count: 3, title: 'Tile B' })
    )
    await act(async () => {
      vi.advanceTimersByTime(10_100)
      notifySessionsChanged(
        {
          broadcast_id: 'tile-b-2',
          changes: [{ profile: 'default', seq: 2, session_ids: ['s-tile-b'], tree_changed: false }],
          profiles: ['default']
        },
        { connectionId: 'local', replayEpoch: 'ep-1' }
      )
      await Promise.resolve()
      await Promise.resolve()
    })

    // 3. Now tile A's original fetch resolves — it must NOT be discarded by tile B's batch.
    await act(async () => {
      resolveTileA({
        messages: [{ content: 'Reply for A', role: 'assistant', timestamp: 2050 }]
      })
      await Promise.resolve()
      await Promise.resolve()
    })

    const updatedIds = updateSessionState.mock.calls.map(call => call[0])
    expect(updatedIds).toContain('rt-tile-b')
    expect(updatedIds).toContain('rt-tile-a')

    unmount()
  })

  it('preserves a throttled pending change batch across active chat switches', async () => {
    setSessions([
      makeSession({ id: 's-def-1', last_active: 1000, title: 'Chat 1' }),
      makeSession({ id: 's-def-2', last_active: 1000, title: 'Chat 2 v0' })
    ])
    mockState.getSession
      .mockResolvedValueOnce(makeSession({ id: 's-def-2', last_active: 1500, title: 'Chat 2 v1' }))
      .mockResolvedValueOnce(makeSession({ id: 's-def-2', last_active: 2500, title: 'Survived Chat Switch' }))

    const { rerender, unmount } = renderHook(
      ({ activeSessionId, activeStoredSessionId }) =>
        useBackgroundSync({
          activeConnectionId: 'local',
          activeGatewayProfile: 'default',
          activeIsMessaging: false,
          activeSessionId,
          activeStoredSessionId,
          freshDraftReady: false,
          gatewayState: 'open',
          refreshActiveTranscript: noop,
          refreshCronJobs: noop,
          refreshCurrentModel: noop,
          refreshHermesConfig: noop,
          refreshMessagingSessions: noop,
          refreshSessions: noop,
          requestGateway: vi.fn().mockResolvedValue({ sessions: [] }),
          updateSessionState: vi.fn()
        }),
      { initialProps: { activeSessionId: 'rt-1', activeStoredSessionId: 's-def-1' } }
    )

    await act(async () => {
      await Promise.resolve()
    })

    // First notice executes immediately and arms the 10s trailing gap.
    await act(async () => {
      notifySessionsChanged(
        {
          broadcast_id: 'switch-1',
          changes: [{ profile: 'default', seq: 1, session_ids: ['s-def-2'], tree_changed: false }],
          profiles: ['default']
        },
        { connectionId: 'local', replayEpoch: 'ep-1' }
      )
      await Promise.resolve()
      await Promise.resolve()
    })
    expect($sessions.get().find(r => r.id === 's-def-2')?.title).toBe('Chat 2 v1')

    // Second notice arrives inside the throttle window and queues into pendingBatch.
    await act(async () => {
      vi.advanceTimersByTime(1000)
      notifySessionsChanged(
        {
          broadcast_id: 'switch-2',
          changes: [{ profile: 'default', seq: 2, session_ids: ['s-def-2'], tree_changed: false }],
          profiles: ['default']
        },
        { connectionId: 'local', replayEpoch: 'ep-1' }
      )
    })

    // Switch active chats while the trailing timer is still armed.
    rerender({ activeSessionId: 'rt-2', activeStoredSessionId: 's-def-2' })

    // When the throttle window elapses, the queued batch must still flush.
    await act(async () => {
      vi.advanceTimersByTime(10_000)
      await Promise.resolve()
      await Promise.resolve()
    })

    expect($sessions.get().find(r => r.id === 's-def-2')?.title).toBe('Survived Chat Switch')

    unmount()
  })

  it('invalidates an in-flight delta GET when a later sequence gap starts a full refresh', async () => {
    setSessions([
      makeSession({ id: 's-def-1', last_active: 1000, title: 'Chat 1' }),
      makeSession({ id: 's-def-2', last_active: 1000, title: 'Deleted later' })
    ])

    let resolveStaleGet!: (row: SessionInfo) => void
    mockState.getSession.mockImplementationOnce(
      () =>
        new Promise<SessionInfo>(resolve => {
          resolveStaleGet = resolve
        })
    )

    const refreshSessions = vi.fn(() => {
      const startedAt = nextDeltaFenceTick()
      // Full refresh observes that s-def-2 was deleted and commits its recents watermark.
      setSessions([makeSession({ id: 's-def-1', last_active: 1000, title: 'Chat 1' })])
      recordDeltaRefreshCommit({
        connectionId: 'local',
        kind: 'owner',
        profile: 'default',
        startedAt,
        target: 'recents'
      })
    })

    const { unmount } = renderHook(() =>
      useBackgroundSync({
        activeConnectionId: 'local',
        activeGatewayProfile: 'default',
        activeIsMessaging: false,
        activeSessionId: 'rt-1',
        activeStoredSessionId: 's-def-1',
        freshDraftReady: false,
        gatewayState: 'open',
        refreshActiveTranscript: noop,
        refreshCronJobs: noop,
        refreshCurrentModel: noop,
        refreshHermesConfig: noop,
        refreshMessagingSessions: noop,
        refreshSessions,
        requestGateway: vi.fn().mockResolvedValue({ sessions: [] }),
        updateSessionState: vi.fn()
      })
    )

    await act(async () => {
      await Promise.resolve()
    })
    refreshSessions.mockClear()

    // 1. seq=1 starts a slow single-row delta GET for s-def-2.
    await act(async () => {
      notifySessionsChanged(
        {
          broadcast_id: 'gap-race-1',
          changes: [{ profile: 'default', seq: 1, session_ids: ['s-def-2'], tree_changed: false }],
          profiles: ['default']
        },
        { connectionId: 'local', replayEpoch: 'ep-1' }
      )
      await Promise.resolve()
    })
    expect(mockState.getSession).toHaveBeenCalledTimes(1)

    // 2. seq=5 creates a sequence gap, forcing a full refresh that drops s-def-2.
    await act(async () => {
      vi.advanceTimersByTime(10_100)
      notifySessionsChanged(
        {
          broadcast_id: 'gap-race-5',
          changes: [{ profile: 'default', seq: 5, session_ids: ['s-def-1'], tree_changed: false }],
          profiles: ['default']
        },
        { connectionId: 'local', replayEpoch: 'ep-1' }
      )
      await Promise.resolve()
    })
    expect(refreshSessions).toHaveBeenCalledTimes(1)
    expect($sessions.get().some(r => r.id === 's-def-2')).toBe(false)

    // 3. The older delta GET resolves last — it must NOT resurrect s-def-2.
    await act(async () => {
      resolveStaleGet(makeSession({ id: 's-def-2', last_active: 1500, title: 'Zombie row' }))
      await Promise.resolve()
      await Promise.resolve()
    })

    expect($sessions.get().some(r => r.id === 's-def-2')).toBe(false)

    unmount()
  })

  it('discards an in-flight scoped tile transcript read if the tile closes before it resolves', async () => {
    $sessionTiles.set([{ runtimeId: 'rt-tile-close', storedSessionId: 's-tile-close' }])

    let resolveTile!: (payload: { messages: Array<{ content: string; role: string; timestamp: number }> }) => void
    mockState.getLatestSessionMessages.mockReset()
    mockState.getLatestSessionMessages.mockImplementationOnce(
      () =>
        new Promise(resolve => {
          resolveTile = resolve
        })
    )
    mockState.getSession.mockResolvedValueOnce(
      makeSession({ id: 's-tile-close', last_active: 2000, message_count: 3, title: 'Closing Tile' })
    )

    const updateSessionState = vi.fn()
    const { unmount } = renderHook(() =>
      useBackgroundSync({
        activeConnectionId: 'local',
        activeGatewayProfile: 'default',
        activeIsMessaging: false,
        activeSessionId: 'rt-main',
        activeStoredSessionId: 's-def-1',
        freshDraftReady: false,
        gatewayState: 'open',
        refreshActiveTranscript: noop,
        refreshCronJobs: noop,
        refreshCurrentModel: noop,
        refreshHermesConfig: noop,
        refreshMessagingSessions: noop,
        refreshSessions: noop,
        requestGateway: vi.fn().mockResolvedValue({ sessions: [] }),
        updateSessionState
      })
    )

    await act(async () => {
      await Promise.resolve()
    })
    updateSessionState.mockClear()

    await act(async () => {
      notifySessionsChanged(
        {
          broadcast_id: 'tile-close-1',
          changes: [{ profile: 'default', seq: 1, session_ids: ['s-tile-close'], tree_changed: false }],
          profiles: ['default']
        },
        { connectionId: 'local', replayEpoch: 'ep-1' }
      )
      await Promise.resolve()
      await Promise.resolve()
    })

    // Close the tile while its scoped transcript fetch is still in flight.
    $sessionTiles.set([])

    await act(async () => {
      resolveTile({
        messages: [{ content: 'Late reply after close', role: 'assistant', timestamp: 2500 }]
      })
      await Promise.resolve()
      await Promise.resolve()
    })

    expect(updateSessionState).not.toHaveBeenCalled()

    unmount()
  })

  it('does not let a primary sequence-gap full refresh invalidate an in-flight secondary Portal delta GET', async () => {
    $shellChoice.set(true)
    const homelabRow = makeSession({
      connection_id: 'homelab',
      id: 's-home-proj',
      last_active: 1000,
      profile: 'default',
      project_id: 'p-home',
      title: 'Homelab before'
    })
    const cacheKey = portalProjectCacheKey({ connectionId: 'homelab', profile: 'default' }, 'p-home')
    setSessions([makeSession({ id: 's-def-1', last_active: 1000, title: 'Local chat' }), homelabRow])
    $portalProjectSessions.set({
      [cacheKey]: {
        failed: false,
        loading: false,
        sessionCount: 1,
        sessionIds: ['s-home-proj'],
        sessions: [homelabRow]
      }
    })

    let resolveSecondary!: (row: SessionInfo) => void
    mockState.getSession.mockImplementationOnce(
      () =>
        new Promise<SessionInfo>(resolve => {
          resolveSecondary = resolve
        })
    )

    const refreshSessions = vi.fn()
    const { unmount } = renderHook(() =>
      useBackgroundSync({
        activeConnectionId: 'local',
        activeGatewayProfile: 'default',
        activeIsMessaging: false,
        activeSessionId: 'rt-1',
        activeStoredSessionId: 's-def-1',
        freshDraftReady: false,
        gatewayState: 'open',
        refreshActiveTranscript: noop,
        refreshCronJobs: noop,
        refreshCurrentModel: noop,
        refreshHermesConfig: noop,
        refreshMessagingSessions: noop,
        refreshSessions,
        requestGateway: vi.fn().mockResolvedValue({ sessions: [] }),
        updateSessionState: vi.fn()
      })
    )

    await act(async () => {
      await Promise.resolve()
    })
    refreshSessions.mockClear()

    // 1. Secondary 'homelab' starts a slow steady-state delta rename.
    await act(async () => {
      notifySessionsChanged(
        {
          broadcast_id: 'sec-rename-1',
          changes: [{ profile: 'default', seq: 1, session_ids: ['s-home-proj'], tree_changed: false }],
          profiles: ['default']
        },
        { connectionId: 'homelab', replayEpoch: 'ep-home' }
      )
      await Promise.resolve()
    })
    expect(mockState.getSession).toHaveBeenCalledWith('s-home-proj', { connectionId: 'homelab', profile: 'default' })

    // 2. Primary 'local' suffers a sequence gap and runs a scoped full refresh.
    await act(async () => {
      vi.advanceTimersByTime(10_100)
      notifySessionsChanged(
        {
          broadcast_id: 'pri-gap-5',
          changes: [{ profile: 'default', seq: 5, session_ids: ['s-def-1'], tree_changed: false }],
          profiles: ['default']
        },
        { connectionId: 'local', replayEpoch: 'ep-local' }
      )
      await Promise.resolve()
    })
    expect(refreshSessions).toHaveBeenCalledTimes(1)

    // 3. Secondary 'homelab' delta GET resolves afterward — must still update both $sessions and $portalProjectSessions.
    await act(async () => {
      resolveSecondary(
        makeSession({
          connection_id: 'homelab',
          id: 's-home-proj',
          last_active: 3000,
          profile: 'default',
          project_id: 'p-home',
          title: 'Homelab after rename'
        })
      )
      await Promise.resolve()
      await Promise.resolve()
    })

    expect($sessions.get().find(r => r.id === 's-home-proj')?.title).toBe('Homelab after rename')
    expect($portalProjectSessions.get()?.[cacheKey]?.sessions?.[0]?.title).toBe('Homelab after rename')

    unmount()
  })

  it('retains a scoped delta on another connection when coalesced with a legacy empty notice in the same throttle window', async () => {
    $shellChoice.set(true)
    setSessions([
      makeSession({ id: 's-local-1', last_active: 1000, profile: 'default', title: 'Local v0' }),
      makeSession({ id: 's-local-2', last_active: 1000, profile: 'default', title: 'Local 2 old' }),
      makeSession({ connection_id: 'homelab', id: 's-home-1', last_active: 1000, profile: 'default', title: 'Home 1' })
    ])

    mockState.getSession
      .mockResolvedValueOnce(makeSession({ id: 's-local-1', last_active: 1500, profile: 'default', title: 'Local v1' }))
      .mockResolvedValueOnce(
        makeSession({ id: 's-local-2', last_active: 2500, profile: 'default', title: 'Local 2 renamed' })
      )

    const refreshSessions = vi.fn()
    const { unmount } = renderHook(() =>
      useBackgroundSync({
        activeConnectionId: 'local',
        activeGatewayProfile: 'default',
        activeIsMessaging: false,
        activeSessionId: 'rt-1',
        activeStoredSessionId: 's-local-1',
        freshDraftReady: false,
        gatewayState: 'open',
        refreshActiveTranscript: noop,
        refreshCronJobs: noop,
        refreshCurrentModel: noop,
        refreshHermesConfig: noop,
        refreshMessagingSessions: noop,
        refreshSessions,
        requestGateway: vi.fn().mockResolvedValue({ sessions: [] }),
        updateSessionState: vi.fn()
      })
    )

    await act(async () => {
      await Promise.resolve()
    })
    refreshSessions.mockClear()

    // 1. Arm the 10s throttle window with an immediate scoped notice.
    await act(async () => {
      notifySessionsChanged(
        {
          broadcast_id: 'coal-arm-1',
          changes: [{ profile: 'default', seq: 1, session_ids: ['s-local-1'], tree_changed: false }],
          profiles: ['default']
        },
        { connectionId: 'local', replayEpoch: 'ep-local' }
      )
      await Promise.resolve()
      await Promise.resolve()
    })

    // 2. Inside the same throttle window: remote 'homelab' sends a legacy empty {} notice,
    //    AND local sends a scoped rename for s-local-2.
    await act(async () => {
      vi.advanceTimersByTime(1000)
      notifySessionsChanged({}, { connectionId: 'homelab' })
      notifySessionsChanged(
        {
          broadcast_id: 'coal-local-2',
          changes: [{ profile: 'default', seq: 2, session_ids: ['s-local-2'], tree_changed: false }],
          profiles: ['default']
        },
        { connectionId: 'local', replayEpoch: 'ep-local' }
      )
    })

    // 3. Throttle flushes: full refresh runs for unscoped 'homelab', AND local's scoped delta STILL patches s-local-2!
    await act(async () => {
      vi.advanceTimersByTime(10_000)
      await Promise.resolve()
      await Promise.resolve()
    })

    expect(refreshSessions).toHaveBeenCalledTimes(1)
    expect($sessions.get().find(r => r.id === 's-local-2')?.title).toBe('Local 2 renamed')

    unmount()
  })

  it('does not discard an uncovered secondary delta when a legacy unscoped notice triggers a partial full refresh', async () => {
    $shellChoice.set(true)
    setSessions([
      makeSession({ id: 's-local-1', last_active: 1000, profile: 'default', title: 'Local 1' }),
      makeSession({
        connection_id: 'homelab',
        id: 's-sec-1',
        last_active: 1000,
        profile: 'default',
        title: 'Homelab before'
      })
    ])

    let resolveSecDelta!: (row: SessionInfo) => void
    mockState.getSession.mockReset()
    mockState.getSession.mockImplementationOnce(
      () =>
        new Promise<SessionInfo>(resolve => {
          resolveSecDelta = resolve
        })
    )

    const refreshSessions = vi.fn(() => {
      const startedAt = nextDeltaFenceTick()
      // Simulated unified list refresh that covers local but leaves homelab uncovered.
      recordDeltaRefreshCommit({
        connectionId: 'local',
        excludedConnections: ['homelab'],
        kind: 'all',
        startedAt,
        target: 'recents'
      })
    })

    const { unmount } = renderHook(() =>
      useBackgroundSync({
        activeConnectionId: 'local',
        activeGatewayProfile: 'default',
        activeIsMessaging: false,
        activeSessionId: 'rt-1',
        activeStoredSessionId: 's-local-1',
        freshDraftReady: false,
        gatewayState: 'open',
        refreshActiveTranscript: noop,
        refreshCronJobs: noop,
        refreshCurrentModel: noop,
        refreshHermesConfig: noop,
        refreshMessagingSessions: noop,
        refreshSessions,
        requestGateway: vi.fn().mockResolvedValue({ sessions: [] }),
        updateSessionState: vi.fn()
      })
    )

    await act(async () => {
      await Promise.resolve()
    })
    refreshSessions.mockClear()

    // 1. Homelab starts a steady-state delta GET for s-sec-1.
    await act(async () => {
      notifySessionsChanged(
        {
          broadcast_id: 'sec-uncov-1',
          changes: [{ profile: 'default', seq: 1, session_ids: ['s-sec-1'], tree_changed: false }],
          profiles: ['default']
        },
        { connectionId: 'homelab', replayEpoch: 'ep-homelab' }
      )
      await Promise.resolve()
    })
    expect(mockState.getSession).toHaveBeenCalledTimes(1)

    // 2. A legacy unscoped {} notice arrives; refreshSessions covers local only (homelab uncovered).
    await act(async () => {
      vi.advanceTimersByTime(10_100)
      notifySessionsChanged({})
      await Promise.resolve()
    })
    expect(refreshSessions).toHaveBeenCalledTimes(1)

    // 3. Homelab's delta GET resolves: because homelab was uncovered, its rename must still land.
    await act(async () => {
      resolveSecDelta(
        makeSession({
          connection_id: 'homelab',
          id: 's-sec-1',
          last_active: 2500,
          profile: 'default',
          title: 'Homelab renamed while uncovered'
        })
      )
      await Promise.resolve()
      await Promise.resolve()
    })

    expect($sessions.get().find(r => r.id === 's-sec-1')?.title).toBe('Homelab renamed while uncovered')

    unmount()
  })

  it('uses a 5 min session.active_list backstop while idle and coalesces 2s sessions.changed bursts (leading + trailing)', async () => {
    vi.setSystemTime(100_000)
    vi.spyOn(window.document, 'visibilityState', 'get').mockReturnValue('visible')
    const focused = vi.spyOn(window.document, 'hasFocus').mockReturnValue(true)
    $changeEventsAvailable.set(true)
    const noop = vi.fn(async () => undefined)
    const requestGateway = vi.fn(
      async (_method: string, _params?: Record<string, unknown>) => ({ sessions: [] }) as never
    )
    mockState.getSession.mockResolvedValue(makeSession({ id: 's-def-1', last_active: 1000, started_at: 1000 }))

    const activeListCalls = () => requestGateway.mock.calls.filter(([m]) => m === 'session.active_list').length

    const { unmount } = renderHook(() =>
      useBackgroundSync({
        activeConnectionId: 'local',
        activeGatewayProfile: 'default',
        activeIsMessaging: false,
        activeSessionId: 'rt-1',
        activeStoredSessionId: 's-def-1',
        freshDraftReady: false,
        gatewayState: 'open',
        refreshActiveTranscript: noop,
        refreshCronJobs: noop,
        refreshCurrentModel: noop,
        refreshHermesConfig: noop,
        refreshMessagingSessions: noop,
        refreshSessions: noop,
        requestGateway,
        updateSessionState: vi.fn()
      })
    )

    await act(async () => {
      await vi.advanceTimersByTimeAsync(0)
    })
    requestGateway.mockClear()

    // 5 idle minutes -> 1 backstop call (was 10 at 30s).
    await act(async () => {
      await vi.advanceTimersByTimeAsync(5 * 60_000)
    })
    expect(activeListCalls()).toBe(1)

    // 30 sessions.changed ticks (1 every 2s for 60s): first runs immediately, rest coalesce to 5s gap (~12-13, not 30).
    requestGateway.mockClear()
    for (let i = 1; i <= 30; i++) {
      await act(async () => {
        notifySessionsChanged(
          {
            broadcast_id: `burst-${i}`,
            changes: [{ profile: 'default', seq: i, session_ids: ['s-def-1'], tree_changed: false }],
            profiles: ['default']
          },
          { connectionId: 'local', replayEpoch: 'ep-burst' }
        )
        await vi.advanceTimersByTimeAsync(2_000)
      })
    }
    expect(activeListCalls()).toBeGreaterThanOrEqual(11)
    expect(activeListCalls()).toBeLessThanOrEqual(14)

    // A return just before a backstop deadline must not fetch twice.
    requestGateway.mockClear()
    focused.mockReturnValue(false)
    act(() => { window.dispatchEvent(new Event('blur')) })
    await act(async () => { await vi.advanceTimersByTimeAsync(239_000) })
    focused.mockReturnValue(true)
    await act(async () => {
      window.dispatchEvent(new Event('focus'))
      await vi.advanceTimersByTimeAsync(1000)
    })
    expect(activeListCalls()).toBe(1)
    await act(async () => { await vi.advanceTimersByTimeAsync(299_000) })
    expect(activeListCalls()).toBe(2)

    unmount()
  })

  it('refreshes session.active_list, sessions, cron, projects, and active transcript on power resume', async () => {
    vi.setSystemTime(100_000)
    vi.spyOn(window.document, 'visibilityState', 'get').mockReturnValue('visible')
    vi.spyOn(window.document, 'hasFocus').mockReturnValue(true)
    $changeEventsAvailable.set(true)
    const wakes = new Set<() => void>()
    const prevDesktop = window.hermesDesktop
    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      value: {
        onPowerResume: (cb: () => void) => {
          wakes.add(cb)

          return () => wakes.delete(cb)
        }
      }
    })
    const refreshActiveTranscript = vi.fn(async () => undefined)
    const refreshCronJobs = vi.fn(async () => undefined)
    const refreshCurrentModel = vi.fn(async () => undefined)
    const refreshSessions = vi.fn(async () => undefined)
    const noop = vi.fn(async () => undefined)
    const requestGateway = vi.fn(
      async (_method: string, _params?: Record<string, unknown>) => ({ sessions: [] }) as never
    )

    try {
      const { unmount } = renderHook(() =>
        useBackgroundSync({
          activeConnectionId: 'local',
          activeGatewayProfile: 'default',
          activeIsMessaging: false,
          activeSessionId: 'rt-1',
          activeStoredSessionId: 's-def-1',
          freshDraftReady: false,
          gatewayState: 'open',
          refreshActiveTranscript,
          refreshCronJobs,
          refreshCurrentModel,
          refreshHermesConfig: noop,
          refreshMessagingSessions: noop,
          refreshSessions,
          requestGateway,
          updateSessionState: vi.fn()
        })
      )
      await act(async () => {
        await vi.advanceTimersByTimeAsync(0)
      })
      requestGateway.mockClear()
      refreshActiveTranscript.mockClear()
      refreshCronJobs.mockClear()
      refreshCurrentModel.mockClear()
      refreshSessions.mockClear()
      mockState.refreshProjects.mockClear()
      mockState.refreshProjectTree.mockClear()

      expect(wakes.size).toBeGreaterThanOrEqual(4)
      act(() => {
        for (const cb of wakes) {
          cb()
        }
      })
      await act(async () => {
        await vi.advanceTimersByTimeAsync(0)
      })

      expect(requestGateway.mock.calls.some(([m]) => m === 'session.active_list')).toBe(true)
      expect(refreshCronJobs).toHaveBeenCalledTimes(1)
      expect(refreshSessions).toHaveBeenCalledTimes(1)
      expect(refreshCurrentModel).toHaveBeenCalledTimes(1)
      expect(refreshActiveTranscript).toHaveBeenCalledTimes(1)
      expect(mockState.refreshProjects).toHaveBeenCalledTimes(1)
      expect(mockState.refreshProjectTree).toHaveBeenCalledTimes(1)
      unmount()
    } finally {
      Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: prevDesktop })
    }
  })
})
