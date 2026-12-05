import { act, render, renderHook, waitFor } from '@testing-library/react'
import { Suspense } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { HermesConnection } from '@/global'
import { type SessionInfo, setApiRequestConnection, type SidebarSessionsResponse } from '@/hermes'
import { createClientSessionState } from '@/lib/chat-runtime'
import { $queuedPromptsBySession, enqueueQueuedPrompt, getQueuedPrompts } from '@/store/composer-queue'
import { $cronJobs, setCronJobs } from '@/store/cron'
import {
  $gatewaySwitching,
  beginGatewaySwitch,
  endGatewaySwitch,
  isCurrentGatewaySwitch,
  recoverActiveSourceAfterFailedGatewaySwitch,
  registerGatewaySwitchLifecycle
} from '@/store/gateway-switch'
import { $portalProjectSessions, portalProjectCacheKey } from '@/store/portal-projects'
import { ALL_PROFILES } from '@/store/profile'
import {
  $cronSessions,
  $messagingPlatformTotals,
  $messagingSessions,
  $messagingTruncated,
  $sessionProfilesFailed,
  $sessionProfilesTruncated,
  $sessionProfilesUsage,
  $sessions,
  $sessionsLoadError,
  $sessionsLoading,
  MESSAGING_SECTION_LIMIT,
  setConnection,
  setCronSessions,
  setMessagingPlatformTotals,
  setMessagingSessions,
  setMessagingTruncated,
  setSessionProfilesFailed,
  setSessionProfilesTruncated,
  setSessionProfilesUsage,
  setSessions,
  setSessionsLoadError,
  setSessionsLoading
} from '@/store/session'
import { applySessionsChangeDelta } from '@/store/session-delta-patch'
import {
  $sessionTiles,
  $workingSessionIds,
  clearAllSessionStates,
  publishSessionState,
  recordSessionEventScope
} from '@/store/session-states'
import { $archivedSessions } from '@/store/sidebar-archive'

import { deferred } from '../../../test/deferred'

import { useBackgroundQueueDrain } from './use-background-queue-drain'
import { useSessionListActions } from './use-session-list-actions'

// Sidebar refresh hygiene: a content-identical refresh (turn complete,
// cross-window broadcast, reconnect) must not replace $sessions' array
// identity — that identity is the dependency for every sidebar memo — and
// must not flicker the loading flag over an already-populated list.

const row = (id: string, over: Partial<SessionInfo> = {}): SessionInfo =>
  ({
    ended_at: null,
    id,
    input_tokens: 0,
    is_active: false,
    last_active: 1000,
    message_count: 3,
    model: 'm',
    output_tokens: 0,
    preview: 'hey',
    profile: 'default',
    source: 'desktop',
    started_at: 900,
    title: `Chat ${id}`,
    ...over
  }) as SessionInfo

// Batched sidebar response builder. `refreshSessions` now makes ONE
// listSidebarSessions call that returns all three slices, replacing the three
// separate listAllProfileSessions calls (each of which reopened every profile
// DB) — #66377-adjacent perf work from the desktop audit canvas.
const sidebar = (
  recents: {
    errors?: Array<{ error: string; profile: string }>
    profiles_truncated?: Record<string, boolean>
    sessions: SessionInfo[]
  },
  cron: SessionInfo[] = [],
  messaging: SessionInfo[] = []
): SidebarSessionsResponse => ({
  recents: { errors: recents.errors, profiles_truncated: recents.profiles_truncated, sessions: recents.sessions },
  cron: { sessions: cron },
  messaging: { sessions: messaging }
})

const listSidebarSessions = vi.fn()
const listAllProfileSessions = vi.fn()
const getCronJobs = vi.fn()
const getSession = vi.fn()
const gatewayScope = vi.hoisted(() => ({ epoch: 0 }))

interface Deferred<T> {
  promise: Promise<T>
  resolve: (value: T) => void
}

/** Create a promise whose completion order the stale-response tests control. */

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  getCronJobs: (...args: unknown[]) => getCronJobs(...args),
  getSession: (...args: unknown[]) => getSession(...args),
  listAllProfileSessions: (...args: unknown[]) => listAllProfileSessions(...args),
  listSidebarSessions: (...args: unknown[]) => listSidebarSessions(...args)
}))

vi.mock('@/store/gateway', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  gatewayActivationEpoch: () => gatewayScope.epoch
}))

// The refresh only reads the optimistic tombstone set; stub it so we don't pull
// the whole projects store (gateway / fs / git) into this hook's test.
const removed = vi.hoisted(() => ({ ids: new Set<string>() }))

vi.mock('@/store/session-removal', async importActual => ({
  ...(await importActual<Record<string, unknown>>()),
  $removedSessionIds: { get: () => removed.ids }
}))

// The settle-grace keep set must be mocked at MODULE scope: the hook imports
// getRecentlySettledSessionIds as a live ESM binding, so patching a
// dynamically-imported copy (or a temporary object) never reaches it.
const settled = vi.hoisted(() => ({ ids: [] as string[] }))

vi.mock('@/store/session-states', async importActual => ({
  ...(await importActual<Record<string, unknown>>()),
  getRecentlySettledSessionIds: () => settled.ids
}))

beforeEach(() => {
  gatewayScope.epoch = 0
  settled.ids = []
  getCronJobs.mockReset()
  getCronJobs.mockResolvedValue([])
  listSidebarSessions.mockReset()
  listAllProfileSessions.mockReset()
  removed.ids = new Set()
  setCronJobs([])
  setSessions([])
  setCronSessions([])
  setMessagingSessions([])
  setMessagingPlatformTotals({})
  setMessagingTruncated(false)
  setSessionProfilesTruncated({})
  setSessionProfilesUsage({})
  setSessionProfilesFailed([])
  setSessionsLoading(false)
  setSessionsLoadError(false)
})

afterEach(() => {
  setCronJobs([])
  setSessions([])
  setCronSessions([])
  setMessagingSessions([])
  setMessagingPlatformTotals({})
  setMessagingTruncated(false)
  setSessionProfilesTruncated({})
  setSessionProfilesUsage({})
  setSessionsLoading(false)
  setSessionsLoadError(false)
})

describe('workspace-only sidebar refresh', () => {
  it.each(['cwd', 'git_repo_root', 'git_branch'] as const)(
    'publishes %s changes to all slices without another message or a session click',
    async field => {
      const previous = row('moved', { cwd: '/old', git_repo_root: '/old', git_branch: 'old' })
      const incoming = { ...previous, [field]: '/new' }
      setSessions([previous])
      setCronSessions([{ ...previous, source: 'cron' }])
      setMessagingSessions([{ ...previous, source: 'telegram' }])
      listSidebarSessions.mockResolvedValue(
        sidebar({ sessions: [incoming] }, [{ ...incoming, source: 'cron' }], [{ ...incoming, source: 'telegram' }])
      )
      const { result } = renderHook(() => useSessionListActions({ profileScope: 'default' }))

      await act(async () => {
        await result.current.refreshSessions()
      })

      for (const store of [$sessions, $cronSessions, $messagingSessions]) {
        expect(store.get()[0]?.[field]).toBe('/new')
      }

      const snapshots = [$sessions.get(), $cronSessions.get(), $messagingSessions.get()]
      await act(async () => {
        await result.current.refreshSessions()
      })
      ;[$sessions, $cronSessions, $messagingSessions].forEach((store, i) => {
        expect(store.get()).toBe(snapshots[i])
      })
    }
  )
})

// #67600: a cold-start read that fails must not render as "No sessions yet".
describe('refreshSessions cold-start load error', () => {
  const failedScan = (storage?: Record<string, 'corrupt'>): SidebarSessionsResponse => ({
    ...sidebar({ sessions: [] }),
    errors: [{ error: 'boom', profile: 'default' }],
    storage
  })

  it('flags a thrown first read and clears the flag once a retry lands rows', async () => {
    listSidebarSessions.mockRejectedValueOnce(new Error('ECONNREFUSED'))
    const { result } = renderHook(() => useSessionListActions({ profileScope: 'default' }))

    await act(async () => {
      await result.current.refreshSessions().catch(() => undefined)
    })

    expect($sessionsLoadError.get()).toBe(true)
    expect($sessionsLoading.get()).toBe(false)

    listSidebarSessions.mockResolvedValueOnce(sidebar({ sessions: [row('a')] }))
    await act(async () => {
      await result.current.refreshSessions()
    })

    expect($sessionsLoadError.get()).toBe(false)
    expect($sessions.get().map(s => s.id)).toEqual(['a'])
  })

  it('flags a reported scan failure that leaves the list empty', async () => {
    listSidebarSessions.mockResolvedValueOnce(failedScan())
    const { result } = renderHook(() => useSessionListActions({ profileScope: 'default' }))

    await act(async () => {
      await result.current.refreshSessions()
    })

    expect($sessionsLoadError.get()).toBe(true)
  })

  it('flags a failed load that carries retry and omits the session list', async () => {
    listSidebarSessions.mockResolvedValueOnce({
      cron: { errors: [{ error: 'schema heal exhausted', profile: 'default' }], failed: true, retry: true },
      errors: [{ error: 'schema heal exhausted', profile: 'default' }],
      messaging: { errors: [{ error: 'schema heal exhausted', profile: 'default' }], failed: true, retry: true },
      recents: { errors: [{ error: 'schema heal exhausted', profile: 'default' }], failed: true, retry: true }
    })
    const { result } = renderHook(() => useSessionListActions({ profileScope: 'default' }))

    await act(async () => {
      await result.current.refreshSessions()
    })

    expect($sessionsLoadError.get()).toBe(true)
    expect($sessions.get()).toEqual([])
  })

  it('leaves a corrupt store to its own notice instead of offering retry', async () => {
    listSidebarSessions.mockResolvedValueOnce(failedScan({ default: 'corrupt' }))
    const { result } = renderHook(() => useSessionListActions({ profileScope: 'default' }))

    await act(async () => {
      await result.current.refreshSessions()
    })

    expect($sessionsLoadError.get()).toBe(false)
  })

  it('never flags a failed refresh over rows already on screen', async () => {
    setSessions([row('a')])
    listSidebarSessions.mockRejectedValueOnce(new Error('ECONNREFUSED'))
    const { result } = renderHook(() => useSessionListActions({ profileScope: 'default' }))

    await act(async () => {
      await result.current.refreshSessions().catch(() => undefined)
    })

    expect($sessionsLoadError.get()).toBe(false)
    expect($sessions.get().map(s => s.id)).toEqual(['a'])
  })

  it('names a profile whose scan failed beside rows that loaded, until a scan reads it', async () => {
    listSidebarSessions.mockResolvedValueOnce({
      ...sidebar({ sessions: [row('a')] }),
      errors: [{ error: 'database is locked', profile: 'work' }]
    })
    const { result } = renderHook(() => useSessionListActions({ profileScope: 'all' }))

    await act(async () => {
      await result.current.refreshSessions()
    })

    expect($sessionsLoadError.get()).toBe(false)
    expect($sessionProfilesFailed.get()).toEqual(['work'])

    listSidebarSessions.mockResolvedValueOnce(sidebar({ sessions: [row('a')] }))
    await act(async () => {
      await result.current.refreshSessions()
    })

    expect($sessionProfilesFailed.get()).toEqual([])
  })
})

describe('refreshSessions identity + loading hygiene', () => {
  it('keeps the previous $sessions array when the refresh is content-identical', async () => {
    const rows = [row('a'), row('b')]
    listSidebarSessions.mockResolvedValue(sidebar({ sessions: rows }))

    const { result } = renderHook(() => useSessionListActions({ profileScope: 'default' }))

    await act(async () => {
      await result.current.refreshSessions()
    })

    const first = $sessions.get()
    expect(first.map(s => s.id)).toEqual(['a', 'b'])

    // Second refresh returns fresh (but equal) row objects, as the API does.
    listSidebarSessions.mockResolvedValue(sidebar({ sessions: [row('a'), row('b')] }))

    await act(async () => {
      await result.current.refreshSessions()
    })

    expect($sessions.get()).toBe(first)
  })

  it('swaps the array when rows actually changed', async () => {
    listSidebarSessions.mockResolvedValue(sidebar({ sessions: [row('a')] }))
    const { result } = renderHook(() => useSessionListActions({ profileScope: 'default' }))

    await act(async () => {
      await result.current.refreshSessions()
    })

    const first = $sessions.get()

    listSidebarSessions.mockResolvedValue(sidebar({ sessions: [row('a', { last_active: 2000, title: 'Renamed' })] }))

    await act(async () => {
      await result.current.refreshSessions()
    })

    expect($sessions.get()).not.toBe(first)
    expect($sessions.get()[0].title).toBe('Renamed')
  })

  it('does not flicker the loading flag over a populated list', async () => {
    listSidebarSessions.mockResolvedValue(sidebar({ sessions: [row('a')] }))
    const { result } = renderHook(() => useSessionListActions({ profileScope: 'default' }))

    await act(async () => {
      await result.current.refreshSessions()
    })

    const loadingStates: boolean[] = []
    const off = $sessionsLoading.subscribe(value => loadingStates.push(value))

    await act(async () => {
      await result.current.refreshSessions()
    })

    off()
    // Only the initial subscribe emission — no true/false churn per refresh.
    expect(loadingStates).toEqual([false])
  })

  it('drops rows the user just deleted, even when the backend page still lists them', async () => {
    // A delete RPC is in flight: the row is tombstoned optimistically but the
    // batched refresh still carries it (and a lineage-tip variant). Both must be
    // filtered so the optimistic removal never flashes back.
    removed.ids = new Set(['b', 'root-c'])
    listSidebarSessions.mockResolvedValue(
      sidebar({
        sessions: [row('a'), row('b'), row('c', { _lineage_root_id: 'root-c' } as Partial<SessionInfo>)]
      })
    )

    const { result } = renderHook(() => useSessionListActions({ profileScope: 'default' }))

    await act(async () => {
      await result.current.refreshSessions()
    })

    expect($sessions.get().map(s => s.id)).toEqual(['a'])
  })

  it('never resurrects a just-archived row the keep set still names (#118156)', async () => {
    // The archive race: the RPC landed (so the in-flight pin released and the
    // projects.tree prune dropped the tombstone — hence EMPTY tombstones
    // here), but the row is still inside the 30s settle grace, so
    // sessionsToKeep() names it. A refresh whose `previous` still holds the
    // row must not carry it back through the survivor path. The map from
    // tombstone→epoch keeps the exclusion alive exactly as long as the
    // tombstone stood, so it must reproduce with the tombstone still set.
    removed.ids = new Set(['just-archived'])

    // Seed $sessions with the row still present, as a refresh racing the
    // optimistic drop would see it.
    setSessions([row('just-archived'), row('mine')])
    // And make the settle grace name it: simulate a turn that just ended.
    settled.ids = ['just-archived']

    listSidebarSessions.mockResolvedValue(sidebar({ sessions: [row('mine', { message_count: 3 })] }))

    const { result } = renderHook(() => useSessionListActions({ profileScope: 'default' }))

    await act(async () => {
      await result.current.refreshSessions()
    })

    expect($sessions.get().map(s => s.id)).toEqual(['mine'])
  })

  it('drops a doomed row whose tombstone was pruned while the page was in flight (#123685)', async () => {
    // The observed Windows resurrection: a sidebar refresh STARTS (reads the
    // page pre-archive-commit), the user archives, the RPC lands, the
    // projects.tree refresh prunes the tombstone (its snapshot is right —
    // the id is gone), and THEN the stale page arrives. Membership is empty
    // by then, so dropTombstoned has nothing to say; only the removal
    // generation delta still names the row.
    const pending = deferred<SidebarSessionsResponse>()
    listSidebarSessions.mockReturnValue(pending.promise)

    const { result } = renderHook(() => useSessionListActions({ profileScope: 'default' }))

    const refresh = result.current.refreshSessions()

    // The archive lands mid-flight: tombstone armed, RPC resolves, the tree
    // prune clears membership (the real prune writes the atom directly,
    // which is exactly why the generation guard is needed).
    const removals = await import('@/store/session-removal')
    removals.tombstoneSessions(['doomed'])
    removed.ids = new Set()

    // The keep set still names the doomed row (settle grace), so the
    // survivor path would carry it back if the guard were absent.
    setSessions([row('doomed')])
    settled.ids = ['doomed']

    await act(async () => {
      pending.resolve(sidebar({ sessions: [row('doomed', { message_count: 4 }), row('mine')] }))
      await refresh
    })

    expect($sessions.get().map(s => s.id)).toEqual(['mine'])

    removals.untombstoneSessions(['doomed'])
  })

  it('re-admits a row whose archive rolled back mid-flight (release edge)', async () => {
    // A failed archive untombstones immediately; a page that raced the
    // rollback must still list the row — the guard only vetoes rows whose
    // removal lifecycle moved TOWARD removal.
    const pending = deferred<SidebarSessionsResponse>()
    listSidebarSessions.mockReturnValue(pending.promise)

    const { result } = renderHook(() => useSessionListActions({ profileScope: 'default' }))

    const refresh = result.current.refreshSessions()

    const removals = await import('@/store/session-removal')
    removals.tombstoneSessions(['rollback'])
    removals.untombstoneSessions(['rollback'])
    removed.ids = new Set()

    await act(async () => {
      pending.resolve(sidebar({ sessions: [row('rollback')] }))
      await refresh
    })

    expect($sessions.get().map(s => s.id)).toEqual(['rollback'])
  })

  it('matches a pruned-tombstone row by any lineage segment, and filters the cron slice too (#123685)', async () => {
    // The tombstone was armed on the ROOT id while the page carries the row
    // under a middle lineage segment (post-compression): the match must go
    // through _lineage_ids, not just tip + root. Same race shape as above —
    // the prune has already cleared membership.
    const pending = deferred<SidebarSessionsResponse>()
    listSidebarSessions.mockReturnValue(pending.promise)

    const { result } = renderHook(() => useSessionListActions({ profileScope: 'default' }))

    const refresh = result.current.refreshSessions()

    const removals = await import('@/store/session-removal')
    removals.tombstoneSessions(['root-x'])
    removed.ids = new Set()

    await act(async () => {
      pending.resolve(
        sidebar(
          { sessions: [row('segment', { _lineage_ids: ['root-x', 'segment', 'tip-x'] } as Partial<SessionInfo>)] },
          [row('cron-doomed', { source: 'cron', _lineage_root_id: 'root-x' } as Partial<SessionInfo>)]
        )
      )
      await refresh
    })

    expect($sessions.get().map(s => s.id)).toEqual([])
    expect($cronSessions.get().map(s => s.id)).toEqual([])

    removals.untombstoneSessions(['root-x'])
  })

  it('keeps idle recents when the sidebar returns an empty page plus profile errors', async () => {
    // Backend contract on disk I/O / lock: HTTP 200, recents=[], errors=[{profile}].
    // mergeSessionPage only keeps working/pinned/selected, so Yesterday/This-week
    // idle rows must be carried forward from the previous list — not clobbered.
    const idle = [row('yesterday'), row('week')]
    listSidebarSessions.mockResolvedValue(sidebar({ sessions: idle }))

    const { result } = renderHook(() => useSessionListActions({ profileScope: 'default' }))

    await act(async () => {
      await result.current.refreshSessions()
    })

    expect($sessions.get().map(s => s.id)).toEqual(['yesterday', 'week'])

    setSessionProfilesTruncated({ default: true })
    setSessionProfilesUsage({ default: { cost_usd: 3, tokens: 30 } })
    setMessagingTruncated(true)

    listSidebarSessions.mockResolvedValue({
      ...sidebar({ sessions: [] }),
      errors: [{ error: 'disk I/O error', profile: 'default' }]
    })

    await act(async () => {
      await result.current.refreshSessions()
    })

    expect($sessions.get().map(s => s.id)).toEqual(['yesterday', 'week'])
    expect($sessionProfilesTruncated.get()).toEqual({ default: true })
    expect($sessionProfilesUsage.get()).toEqual({ default: { cost_usd: 3, tokens: 30 } })
    expect($messagingTruncated.get()).toBe(true)
  })

  it('still accepts a genuine empty recents page when the backend reported no errors', async () => {
    listSidebarSessions.mockResolvedValue(sidebar({ sessions: [row('a')] }))
    const { result } = renderHook(() => useSessionListActions({ profileScope: 'default' }))

    await act(async () => {
      await result.current.refreshSessions()
    })

    listSidebarSessions.mockResolvedValue(sidebar({ sessions: [] }))

    await act(async () => {
      await result.current.refreshSessions()
    })

    expect($sessions.get()).toEqual([])
  })

  it('drops tombstoned rows from the messaging slice and per-platform paging too (#50928)', async () => {
    // The same delete race exists on every ingestion point: the batched
    // refresh's messaging slice and the per-platform "load more" pager must
    // both honor the tombstone, or a deleted platform thread resurrects.
    removed.ids = new Set(['tg-2'])
    listSidebarSessions.mockResolvedValue(
      sidebar({ sessions: [] }, [], [row('tg-1', { source: 'telegram' }), row('tg-2', { source: 'telegram' })])
    )

    const { result } = renderHook(() => useSessionListActions({ profileScope: 'default' }))

    await act(async () => {
      await result.current.refreshSessions()
    })

    expect($messagingSessions.get().map(s => s.id)).toEqual(['tg-1'])

    // Per-platform pager: backend page still lists the doomed row.
    listAllProfileSessions.mockResolvedValue({
      sessions: [
        row('tg-1', { source: 'telegram' }),
        row('tg-2', { source: 'telegram' }),
        row('tg-3', { source: 'telegram' })
      ],
      total: 3
    })

    await act(async () => {
      await result.current.loadMoreMessagingForPlatform('telegram')
    })

    expect($messagingSessions.get().map(s => s.id)).toEqual(['tg-1', 'tg-3'])
  })

  it('still shows loading for the initial (empty-list) fetch', async () => {
    listSidebarSessions.mockResolvedValue(sidebar({ sessions: [row('a')] }))
    const { result } = renderHook(() => useSessionListActions({ profileScope: 'default' }))

    const loadingStates: boolean[] = []
    const off = $sessionsLoading.subscribe(value => loadingStates.push(value))

    await act(async () => {
      await result.current.refreshSessions()
    })

    off()
    expect(loadingStates).toEqual([false, true, false])
  })

  it('releases discovery and drains a queued prompt after a populated-list refresh supersedes boot', async () => {
    const pending = deferred<SidebarSessionsResponse>()
    listSidebarSessions.mockReturnValueOnce(pending.promise)
    const submitText = vi.fn(async () => true)
    const runtimeMap = { current: new Map([['queued-session', 'queued-runtime']]) }

    const { result, unmount } = renderHook(() => {
      useBackgroundQueueDrain({
        enabled: true,
        runtimeIdByStoredSessionIdRef: runtimeMap,
        selectedStoredSessionId: 'foreground-session',
        submitText
      })

      return useSessionListActions({ profileScope: 'default' })
    })

    try {
      let boot!: Promise<void>

      act(() => {
        boot = result.current.refreshSessions()
        enqueueQueuedPrompt('queued-session', { attachments: [], text: 'continue' })
        // Another publisher (e.g. new-session creation) fills the cache while
        // boot is pending. The next refresh does not raise its own spinner.
        setSessions([row('queued-session')])
      })

      expect($sessionsLoading.get()).toBe(true)
      expect(submitText).not.toHaveBeenCalled()
      listSidebarSessions.mockResolvedValue(sidebar({ sessions: [row('queued-session')] }))

      await act(async () => {
        await result.current.refreshSessions()
        pending.resolve(sidebar({ sessions: [row('queued-session')] }))
        await boot
      })

      expect($sessionsLoading.get()).toBe(false)
      await waitFor(() => expect(getQueuedPrompts('queued-session')).toHaveLength(0))
      expect(submitText).toHaveBeenCalledExactlyOnceWith('continue', {
        attachments: [],
        fromQueue: true,
        sessionId: 'queued-runtime',
        storedSessionId: 'queued-session',
        submission_id: expect.any(String)
      })
    } finally {
      unmount()
      $queuedPromptsBySession.set({})
    }
  })

  it.each([
    ['populated', 'resolve'],
    ['populated', 'reject'],
    ['empty', 'resolve'],
    ['empty', 'reject']
  ] as const)('keeps a newer switch barrier when an old %s refresh settles via %s', async (cache, outcome) => {
    const pending = deferred<SidebarSessionsResponse>()
    listSidebarSessions.mockReturnValueOnce(pending.promise)
    setSessions(cache === 'populated' ? [row('outgoing')] : [])
    const { result } = renderHook(() => useSessionListActions({ profileScope: 'default' }))
    const refresh = result.current.refreshSessions().catch(() => undefined)

    expect($sessionsLoading.get()).toBe(cache === 'empty')
    const token = beginGatewaySwitch()

    try {
      // Settle before the new dial advances the epoch or starts its refresh:
      // neither request identity nor activation epoch identifies this wipe.
      expect($gatewaySwitching.get()).toBe(true)
      expect($sessionsLoading.get()).toBe(true)
      expect($sessions.get()).toEqual([])

      await act(async () => {
        if (outcome === 'resolve') {
          pending.resolve(sidebar({ sessions: [row('outgoing')] }))
        } else {
          pending.reject(new Error('outgoing gateway disconnected'))
        }

        await refresh
      })

      expect($gatewaySwitching.get()).toBe(true)
      expect($sessionsLoading.get()).toBe(true)
    } finally {
      endGatewaySwitch(token)
    }
  })

  it.each(['empty', 'populated'] as const)(
    'lets the switch-own %s-list refresh release discovery before the switch ends',
    async cache => {
      const pending = deferred<SidebarSessionsResponse>()
      listSidebarSessions.mockReturnValueOnce(pending.promise)
      const { result } = renderHook(() => useSessionListActions({ profileScope: 'default' }))
      const token = beginGatewaySwitch()

      try {
        // Another publisher can fill the wiped list before the switch's read.
        if (cache === 'populated') {
          setSessions([row('incoming')])
        }

        gatewayScope.epoch += 1
        const refresh = result.current.refreshSessions(() => isCurrentGatewaySwitch(token))
        expect($sessionsLoading.get()).toBe(true)

        await act(async () => {
          pending.resolve(sidebar({ sessions: [row('incoming')] }))
          await refresh
        })

        expect($sessions.get().map(session => session.id)).toEqual(['incoming'])
        expect($gatewaySwitching.get()).toBe(true)
        expect($sessionsLoading.get()).toBe(false)
        endGatewaySwitch(token)
        expect($sessionsLoading.get()).toBe(false)
      } finally {
        endGatewaySwitch(token)
      }
    }
  )

  it('does not let a superseded owner publish or release a newer switch loading barrier', async () => {
    const pending = deferred<SidebarSessionsResponse>()
    let ownsRefresh = true

    listSidebarSessions.mockReturnValue(pending.promise)

    const { result } = renderHook(() => useSessionListActions({ profileScope: 'default' }))
    const refresh = result.current.refreshSessions(() => ownsRefresh)

    expect($sessionsLoading.get()).toBe(true)

    ownsRefresh = false
    setSessions([row('winner')])
    setCronSessions([row('winner-cron', { source: 'cron' })])
    setMessagingSessions([row('winner-message', { source: 'signal' })])
    setMessagingTruncated(true)
    setSessionProfilesTruncated({ winner: true })
    setSessionProfilesUsage({ winner: { cost_usd: 2, tokens: 20 } })
    setSessionsLoading(true)

    await act(async () => {
      pending.resolve({
        recents: {
          profiles_truncated: { stale: true },
          profiles_usage: { stale: { cost_usd: 1, tokens: 10 } },
          sessions: [row('stale')]
        },
        cron: { sessions: [row('stale-cron', { source: 'cron' })] },
        messaging: { sessions: [row('stale-message', { source: 'telegram' })] }
      })
      await refresh
    })

    expect($sessions.get().map(session => session.id)).toEqual(['winner'])
    expect($cronSessions.get().map(session => session.id)).toEqual(['winner-cron'])
    expect($messagingSessions.get().map(session => session.id)).toEqual(['winner-message'])
    expect($messagingTruncated.get()).toBe(true)
    expect($sessionProfilesTruncated.get()).toEqual({ winner: true })
    expect($sessionProfilesUsage.get()).toEqual({ winner: { cost_usd: 2, tokens: 20 } })
    expect($sessionsLoading.get()).toBe(true)
    expect(getCronJobs).not.toHaveBeenCalled()
  })

  it('keeps failed-switch recovery from publishing through a newer switch', async () => {
    const pending = deferred<SidebarSessionsResponse>()

    listSidebarSessions.mockReturnValue(pending.promise)

    const { result } = renderHook(() => useSessionListActions({ profileScope: 'default' }))

    const off = registerGatewaySwitchLifecycle({
      beforeConnectionSwitch: () => undefined,
      refreshSessions: result.current.refreshSessions
    })

    let newer: number | undefined

    try {
      const failed = beginGatewaySwitch()

      recoverActiveSourceAfterFailedGatewaySwitch(failed)
      endGatewaySwitch(failed)
      await vi.waitFor(() => expect(listSidebarSessions).toHaveBeenCalledTimes(1))

      // A newer switch owns the freshly wiped lists and loading barrier while
      // the failed switch's real sidebar publisher is still in flight.
      newer = beginGatewaySwitch()

      await act(async () => {
        pending.resolve({
          recents: {
            profiles_truncated: { stale: true },
            profiles_usage: { stale: { cost_usd: 1, tokens: 10 } },
            sessions: [row('stale')]
          },
          cron: { sessions: [row('stale-cron', { source: 'cron' })] },
          messaging: { sessions: [row('stale-message', { source: 'telegram' })] }
        })
        await pending.promise
      })

      expect($sessions.get()).toEqual([])
      expect($cronSessions.get()).toEqual([])
      expect($messagingSessions.get()).toEqual([])
      expect($messagingTruncated.get()).toBe(false)
      expect($sessionProfilesTruncated.get()).toEqual({})
      expect($sessionProfilesUsage.get()).toEqual({})
      expect($sessionsLoading.get()).toBe(true)
      expect($cronJobs.get()).toEqual([])
      expect(getCronJobs).not.toHaveBeenCalled()
    } finally {
      endGatewaySwitch(newer)
      off()
    }
  })

  it('re-reads for the current route after a failed source activation advances the gateway epoch', async () => {
    const pending = deferred<SidebarSessionsResponse>()
    listSidebarSessions
      .mockReturnValueOnce(pending.promise)
      .mockResolvedValueOnce(sidebar({ sessions: [row('current')] }))
    const { result } = renderHook(() => useSessionListActions({ profileScope: 'default' }))

    let refresh!: Promise<void>

    act(() => {
      refresh = result.current.refreshSessions()
    })

    expect($sessionsLoading.get()).toBe(true)

    // A source dial owns a new activation epoch even when it fails and leaves
    // the previous source active. Its in-flight response is stale and must not
    // publish, but nothing else re-requests the list when the route atoms did
    // not move, so the refresh re-reads under the new epoch and releases the
    // initial loading state itself.
    gatewayScope.epoch += 1

    await act(async () => {
      pending.resolve(sidebar({ sessions: [row('stale')] }))
      await refresh
    })

    expect(listSidebarSessions).toHaveBeenCalledTimes(2)
    expect($sessions.get().map(session => session.id)).toEqual(['current'])
    expect($sessionsLoading.get()).toBe(false)
  })

  // #67600 / #88866: re-activating the route the window is already on (a
  // resume or rail click through ensureGatewayAgent('local', 'default'))
  // advances the epoch without changing any route atom, so no effect fires a
  // follow-up refresh. The in-flight 200-with-rows page used to be discarded
  // and the sidebar stayed on "No sessions" until the user re-selected the
  // profile.
  it('fills the sidebar when a same-route re-activation lands mid-refresh', async () => {
    const pending = deferred<SidebarSessionsResponse>()
    const rows = [row('a'), row('b')]
    listSidebarSessions.mockReturnValueOnce(pending.promise).mockResolvedValueOnce(sidebar({ sessions: rows }))
    const { result } = renderHook(() => useSessionListActions({ profileScope: 'default' }))

    let refresh!: Promise<void>

    act(() => {
      refresh = result.current.refreshSessions()
    })

    gatewayScope.epoch += 1

    await act(async () => {
      pending.resolve(sidebar({ sessions: rows }))
      await refresh
    })

    expect($sessions.get().map(session => session.id)).toEqual(['a', 'b'])
  })

  it('does not re-read a refresh a newer one already superseded', async () => {
    const older = deferred<SidebarSessionsResponse>()
    listSidebarSessions.mockReturnValueOnce(older.promise).mockResolvedValueOnce(sidebar({ sessions: [row('newer')] }))
    const { result } = renderHook(() => useSessionListActions({ profileScope: 'default' }))

    const olderRefresh = result.current.refreshSessions()
    gatewayScope.epoch += 1

    await act(async () => {
      await result.current.refreshSessions()
      older.resolve(sidebar({ sessions: [row('older')] }))
      await olderRefresh
    })

    expect(listSidebarSessions).toHaveBeenCalledTimes(2)
    expect($sessions.get().map(session => session.id)).toEqual(['newer'])
  })
})

describe('refreshSessions batches slices into one request', () => {
  it('forwards the active profile scope + section limits to the batched call', async () => {
    listSidebarSessions.mockResolvedValue(sidebar({ sessions: [] }))
    const { result } = renderHook(() => useSessionListActions({ profileScope: 'work' }))

    await act(async () => {
      await result.current.refreshSessions()
    })

    expect(listSidebarSessions).toHaveBeenCalledWith(
      expect.objectContaining({
        recentsProfile: 'work',
        recentsExclude: expect.arrayContaining(['cron']),
        messagingExclude: expect.arrayContaining(['cron'])
      })
    )
  })

  it('does not start a refresh callback captured before a profile switch', async () => {
    listSidebarSessions.mockResolvedValue(sidebar({ sessions: [] }))

    const { rerender, result } = renderHook(({ profileScope }) => useSessionListActions({ profileScope }), {
      initialProps: { profileScope: 'work' }
    })

    const staleRefresh = result.current.refreshSessions

    rerender({ profileScope: 'personal' })

    await act(async () => {
      await staleRefresh()
    })

    expect(listSidebarSessions).not.toHaveBeenCalled()
  })

  it('keeps the committed profile active when a later render is discarded', async () => {
    const never = new Promise<never>(() => undefined)
    let committedRefresh: (() => Promise<void>) | undefined

    /** Expose only callbacks from committed renders; suspended renders are discarded. */
    function Harness({ profileScope, suspend }: { profileScope: string; suspend: boolean }) {
      const actions = useSessionListActions({ profileScope })

      if (suspend) {
        throw never
      }

      committedRefresh = actions.refreshSessions

      return null
    }

    listSidebarSessions.mockResolvedValue(sidebar({ sessions: [] }))

    const view = render(
      <Suspense fallback={null}>
        <Harness profileScope="work" suspend={false} />
      </Suspense>
    )

    const workRefresh = committedRefresh!

    view.rerender(
      <Suspense fallback={null}>
        <Harness profileScope="personal" suspend />
      </Suspense>
    )

    await act(async () => {
      await workRefresh()
    })

    expect(listSidebarSessions).toHaveBeenCalledWith(expect.objectContaining({ recentsProfile: 'work' }))
  })

  it('ignores an in-flight sidebar response after the active profile changes', async () => {
    const work = deferred<SidebarSessionsResponse>()
    const personal = deferred<SidebarSessionsResponse>()

    listSidebarSessions.mockImplementation(({ recentsProfile }) =>
      recentsProfile === 'work' ? work.promise : personal.promise
    )

    const { rerender, result } = renderHook(({ profileScope }) => useSessionListActions({ profileScope }), {
      initialProps: { profileScope: 'work' }
    })

    const workRefresh = result.current.refreshSessions()

    rerender({ profileScope: 'personal' })
    const personalRefresh = result.current.refreshSessions()

    await act(async () => {
      personal.resolve(
        sidebar(
          { sessions: [row('personal-session', { profile: 'personal' })] },
          [row('personal-cron', { profile: 'personal', source: 'cron' })],
          [row('personal-signal', { profile: 'personal', source: 'signal' })]
        )
      )
      await personalRefresh

      work.resolve(
        sidebar(
          { sessions: [row('work-session', { profile: 'work' })] },
          [row('work-cron', { profile: 'work', source: 'cron' })],
          [row('work-telegram', { profile: 'work', source: 'telegram' })]
        )
      )
      await workRefresh
    })

    expect($sessions.get().map(session => session.id)).toEqual(['personal-session'])
    expect($cronSessions.get().map(session => session.id)).toEqual(['personal-cron'])
    expect($messagingSessions.get().map(session => session.id)).toEqual(['personal-signal'])
  })

  it('ignores an in-flight response after the source changes with the same profile', async () => {
    const work = deferred<SidebarSessionsResponse>()
    const personal = deferred<SidebarSessionsResponse>()

    listSidebarSessions.mockReturnValueOnce(work.promise).mockReturnValueOnce(personal.promise)
    const { result } = renderHook(() => useSessionListActions({ profileScope: 'default' }))
    const workRefresh = result.current.refreshSessions()

    gatewayScope.epoch += 1
    const personalRefresh = result.current.refreshSessions()

    await act(async () => {
      personal.resolve(
        sidebar({ sessions: [row('personal-session')] }, [], [row('personal-chat', { source: 'telegram' })])
      )
      await personalRefresh

      work.resolve(sidebar({ sessions: [row('work-session')] }, [], [row('work-chat', { source: 'signal' })]))
      await workRefresh
    })

    expect($sessions.get().map(session => session.id)).toEqual(['personal-session'])
    expect($messagingSessions.get().map(session => session.id)).toEqual(['personal-chat'])
  })

  it('requests cron jobs for the unified scope', async () => {
    const unified = renderHook(() => useSessionListActions({ profileScope: '__all__' }))

    await act(async () => {
      await unified.result.current.refreshCronJobs()
    })

    expect(getCronJobs).toHaveBeenLastCalledWith('all')
  })

  it('ignores an out-of-order cron-jobs response from the previous profile', async () => {
    const work = deferred<Array<{ enabled: boolean; id: string }>>()
    const personal = deferred<Array<{ enabled: boolean; id: string }>>()

    getCronJobs.mockImplementation((profile: string) => (profile === 'work' ? work.promise : personal.promise))

    const { rerender, result } = renderHook(({ profileScope }) => useSessionListActions({ profileScope }), {
      initialProps: { profileScope: 'work' }
    })

    const workRefresh = result.current.refreshCronJobs()

    rerender({ profileScope: 'personal' })
    const personalRefresh = result.current.refreshCronJobs()

    await act(async () => {
      personal.resolve([{ enabled: true, id: 'personal-job' }])
      await personalRefresh

      work.resolve([{ enabled: true, id: 'work-job' }])
      await workRefresh
    })

    expect(getCronJobs.mock.calls.map(call => call[0])).toEqual(['work', 'personal'])
    expect($cronJobs.get().map(job => job.id)).toEqual(['personal-job'])
  })
})

describe('messaging profile scope', () => {
  it('keeps the explicit all-profiles view unified', async () => {
    listAllProfileSessions.mockResolvedValue({ sessions: [], total: 0 })
    const { result } = renderHook(() => useSessionListActions({ profileScope: '__all__' }))

    await act(async () => {
      await result.current.refreshMessagingSessions()
    })

    expect(listAllProfileSessions.mock.calls[0][4]).toBe('all')
  })

  it('keeps per-platform pagination on the active profile', async () => {
    setMessagingSessions([row('m1', { profile: 'work', source: 'signal' })])
    listAllProfileSessions.mockResolvedValue({
      sessions: [row('m1', { profile: 'work', source: 'signal' }), row('m2', { profile: 'work', source: 'signal' })],
      total: 2
    })
    const { result } = renderHook(() => useSessionListActions({ profileScope: 'work' }))

    await act(async () => {
      await result.current.loadMoreMessagingForPlatform('signal')
    })

    expect(listAllProfileSessions.mock.calls[0][4]).toBe('work')
    expect($messagingSessions.get().map(s => s.id)).toEqual(['m1', 'm2'])
    expect($messagingPlatformTotals.get()).toEqual({ 'work:signal': 2 })
  })

  it('keeps rows from every profile when paginating the unified scope', async () => {
    setMessagingSessions([row('work-signal', { profile: 'work', source: 'signal' })])
    listAllProfileSessions.mockResolvedValue({
      sessions: [
        row('work-signal', { profile: 'work', source: 'signal' }),
        row('personal-signal', { profile: 'personal', source: 'signal' })
      ],
      total: 2
    })

    const { result } = renderHook(() => useSessionListActions({ profileScope: '__all__' }))

    await act(async () => {
      await result.current.loadMoreMessagingForPlatform('signal')
    })

    expect(listAllProfileSessions.mock.calls[0][4]).toBe('all')
    expect($messagingSessions.get().map(session => session.id)).toEqual(['work-signal', 'personal-signal'])
    expect($messagingPlatformTotals.get()).toEqual({ 'all:signal': 2 })
  })

  it('keeps loaded platform rows when pagination fails', async () => {
    const loaded = [row('work-signal', { profile: 'work', source: 'signal' })]
    setMessagingSessions(loaded)
    setMessagingPlatformTotals({ 'work:signal': 12 })
    listAllProfileSessions.mockRejectedValue(new Error('request failed'))

    const { result } = renderHook(() => useSessionListActions({ profileScope: 'work' }))

    await act(async () => {
      await expect(result.current.loadMoreMessagingForPlatform('signal')).resolves.toBeUndefined()
    })

    expect($messagingSessions.get()).toEqual(loaded)
    expect($messagingPlatformTotals.get()).toEqual({ 'work:signal': 12 })
  })

  it('keeps resolved platform totals separate across profile switches', async () => {
    listAllProfileSessions.mockResolvedValue({
      sessions: [row('work-signal', { profile: 'work', source: 'signal' })],
      total: 42
    })

    const { rerender, result } = renderHook(({ profileScope }) => useSessionListActions({ profileScope }), {
      initialProps: { profileScope: 'work' }
    })

    await act(async () => {
      await result.current.loadMoreMessagingForPlatform('signal')
    })

    expect($messagingPlatformTotals.get()).toEqual({ 'work:signal': 42 })

    rerender({ profileScope: 'personal' })

    expect($messagingPlatformTotals.get()['personal:signal']).toBeUndefined()
    expect($messagingPlatformTotals.get()['work:signal']).toBe(42)

    listAllProfileSessions.mockResolvedValue({
      sessions: [row('personal-signal', { profile: 'personal', source: 'signal' })],
      total: 3
    })

    await act(async () => {
      await result.current.loadMoreMessagingForPlatform('signal')
    })

    expect($messagingPlatformTotals.get()).toEqual({ 'personal:signal': 3, 'work:signal': 42 })

    rerender({ profileScope: 'work' })

    expect($messagingPlatformTotals.get()['work:signal']).toBe(42)
  })

  it('ignores an older overlapping load-more response for the same profile and platform', async () => {
    const older = deferred<{ sessions: SessionInfo[]; total: number }>()
    const newer = deferred<{ sessions: SessionInfo[]; total: number }>()

    setMessagingSessions([row('m1', { profile: 'work', source: 'signal' })])
    listAllProfileSessions.mockImplementationOnce(() => older.promise).mockImplementationOnce(() => newer.promise)

    const { result } = renderHook(() => useSessionListActions({ profileScope: 'work' }))
    const olderLoad = result.current.loadMoreMessagingForPlatform('signal')

    setMessagingSessions([
      row('m1', { profile: 'work', source: 'signal' }),
      row('m2', { profile: 'work', source: 'signal' })
    ])
    const newerLoad = result.current.loadMoreMessagingForPlatform('signal')

    await act(async () => {
      newer.resolve({
        sessions: [
          row('m1', { profile: 'work', source: 'signal' }),
          row('m2', { profile: 'work', source: 'signal' }),
          row('m3', { profile: 'work', source: 'signal' })
        ],
        total: 3
      })
      await newerLoad

      older.resolve({
        sessions: [row('m1', { profile: 'work', source: 'signal' }), row('m2', { profile: 'work', source: 'signal' })],
        total: 2
      })
      await olderLoad
    })

    expect($messagingSessions.get().map(session => session.id)).toEqual(['m1', 'm2', 'm3'])
    expect($messagingPlatformTotals.get()).toEqual({ 'work:signal': 3 })
  })

  it('ignores an in-flight response after the active profile changes', async () => {
    const work = deferred<{ sessions: SessionInfo[]; total: number }>()
    const personal = deferred<{ sessions: SessionInfo[]; total: number }>()

    listAllProfileSessions.mockImplementation((_limit, _min, _archived, _order, profile) =>
      profile === 'work' ? work.promise : personal.promise
    )

    const { rerender, result } = renderHook(({ profileScope }) => useSessionListActions({ profileScope }), {
      initialProps: { profileScope: 'work' }
    })

    const workRefresh = result.current.refreshMessagingSessions()
    rerender({ profileScope: 'personal' })
    const personalRefresh = result.current.refreshMessagingSessions()

    await act(async () => {
      personal.resolve({
        sessions: [row('personal-message', { profile: 'personal', source: 'telegram' })],
        total: 1
      })
      await personalRefresh
      work.resolve({ sessions: [row('work-message', { profile: 'work', source: 'signal' })], total: 1 })
      await workRefresh
    })

    expect(listAllProfileSessions.mock.calls.map(call => call[4])).toEqual(['work', 'personal'])
    expect($messagingSessions.get().map(session => session.id)).toEqual(['personal-message'])
  })

  it('does not let a callback captured before a profile switch disturb current totals', async () => {
    listAllProfileSessions.mockResolvedValue({ sessions: [], total: 0 })
    setMessagingPlatformTotals({ 'work:signal': 12 })

    const { rerender, result } = renderHook(({ profileScope }) => useSessionListActions({ profileScope }), {
      initialProps: { profileScope: 'work' }
    })

    const staleRefresh = result.current.refreshMessagingSessions

    rerender({ profileScope: 'personal' })

    await act(async () => {
      await staleRefresh()
    })

    expect(listAllProfileSessions).not.toHaveBeenCalled()
    expect($messagingPlatformTotals.get()).toEqual({ 'work:signal': 12 })
  })

  it('re-reads the messaging slice when a same-route re-activation lands mid-refresh', async () => {
    const pending = deferred<{ sessions: SessionInfo[]; total: number }>()
    const rows = [row('tg', { source: 'telegram' })]
    listAllProfileSessions.mockReturnValueOnce(pending.promise).mockResolvedValueOnce({ sessions: rows, total: 1 })
    const { result } = renderHook(() => useSessionListActions({ profileScope: 'default' }))

    const refresh = result.current.refreshMessagingSessions()
    gatewayScope.epoch += 1

    await act(async () => {
      pending.resolve({ sessions: rows, total: 1 })
      await refresh
    })

    expect(listAllProfileSessions).toHaveBeenCalledTimes(2)
    expect($messagingSessions.get().map(session => session.id)).toEqual(['tg'])
  })
})

// The flag is raised when the renderer starts ($sessionsLoading = atom(true)) and by a refresh that begins over an
// empty list. Queued prompts wait for it to drop (use-composer-queue, use-background-queue-drain), and with rows in
// the list no skeleton shows that it is still up.
describe('refreshSessions lowers a loading flag it did not raise', () => {
  it('lowers the start-up flag when a row was listed before the first refresh began', async () => {
    setSessionsLoading(true) // as the renderer starts
    setSessions([row('routed')]) // a window reloaded on a chat resumes it and lists its row
    listSidebarSessions.mockResolvedValue(sidebar({ sessions: [row('routed'), row('b')] }))
    const { result } = renderHook(() => useSessionListActions({ profileScope: 'default' }))

    await act(async () => {
      await result.current.refreshSessions()
    })

    expect(
      $sessions
        .get()
        .map(s => s.id)
        .sort()
    ).toEqual(['b', 'routed'])
    expect($sessionsLoading.get()).toBe(false)
  })

  it('lowers the flag of a refresh that was superseded by one begun over a filled list', async () => {
    setSessionsLoading(true) // as the renderer starts
    const first = deferred<SidebarSessionsResponse>()
    const second = deferred<SidebarSessionsResponse>()
    listSidebarSessions.mockReturnValueOnce(first.promise).mockReturnValueOnce(second.promise)
    const { result } = renderHook(() => useSessionListActions({ profileScope: 'default' }))

    const boot = result.current.refreshSessions() // list empty: raises the flag
    setSessions([row('routed')]) // the routed chat's row lands while the first read is out
    const later = result.current.refreshSessions() // reconnect or another window's broadcast: list not empty

    await act(async () => {
      first.resolve(sidebar({ sessions: [row('routed')] }))
      await boot
    })

    expect($sessionsLoading.get()).toBe(true) // the newest read is still out

    await act(async () => {
      second.resolve(sidebar({ sessions: [row('routed'), row('b')] }))
      await later
    })

    expect(
      $sessions
        .get()
        .map(s => s.id)
        .sort()
    ).toEqual(['b', 'routed'])
    expect($sessionsLoading.get()).toBe(false)
  })

  it('still leaves a populated, settled list alone', async () => {
    setSessions([row('a')])
    listSidebarSessions.mockResolvedValue(sidebar({ sessions: [row('a')] }))
    const { result } = renderHook(() => useSessionListActions({ profileScope: 'default' }))
    const states: boolean[] = []
    const off = $sessionsLoading.subscribe(value => states.push(value))

    await act(async () => {
      await result.current.refreshSessions()
    })

    off()
    expect(states).toEqual([false])
  })

  it('leaves a gateway switch its barrier when a refresh from before the switch settles', async () => {
    setSessions([row('a')])
    const stale = deferred<SidebarSessionsResponse>()
    const switched = deferred<SidebarSessionsResponse>()
    listSidebarSessions.mockReturnValueOnce(stale.promise).mockReturnValueOnce(switched.promise)
    const { result } = renderHook(() => useSessionListActions({ profileScope: 'default' }))

    const before = result.current.refreshSessions() // over a populated, settled list: flag down
    const token = beginGatewaySwitch() // wipes the lists and raises its barrier

    try {
      await act(async () => {
        stale.resolve(sidebar({ sessions: [row('a')] }))
        await before
      })

      expect($sessionsLoading.get()).toBe(true) // the switch has not loaded its list yet

      const after = result.current.refreshSessions() // begins under the barrier

      await act(async () => {
        switched.resolve(sidebar({ sessions: [row('b')] }))
        await after
      })

      expect($sessionsLoading.get()).toBe(false)
    } finally {
      endGatewaySwitch(token)
    }
  })
})

// A gateway PICK is a live activation, not a switch: the outgoing backend keeps
// its socket, so its turns stay busy in the mirror while the window shows the
// new backend. The sidebar refresh pages ONE backend, and carrying a row into
// it only because that row is running elsewhere paints the other backend's
// conversation into this sidebar as if it lived here.
describe('live rows stay on the backend that runs them', () => {
  const connection = (connectionId: string, mode: 'local' | 'remote') =>
    ({ baseUrl: 'http://127.0.0.1:9', connectionId, mode, profile: 'default' }) as unknown as HermesConnection

  // The fetch's request scope switches ahead of the window's descriptor; a
  // settled activation names the same backend in both.
  const activate = (connectionId: string, mode: 'local' | 'remote') => {
    setConnection(connection(connectionId, mode))
    setApiRequestConnection(mode === 'local' ? null : connectionId)
  }

  afterEach(() => {
    clearAllSessionStates()
    setConnection(null)
    setApiRequestConnection(null)
  })

  it('drops a row still running on the backend the window left', async () => {
    activate('homelab', 'remote')
    setSessions([row('local-running')])
    // Local primary events arrive untagged, so this turn is this device's.
    publishSessionState('rt-local', { ...createClientSessionState('local-running'), busy: true })

    listSidebarSessions.mockResolvedValue(sidebar({ sessions: [row('remote-idle')] }))
    const { result } = renderHook(() => useSessionListActions({ profileScope: 'default' }))

    await act(async () => {
      await result.current.refreshSessions()
    })

    expect($sessions.get().map(s => s.id)).toEqual(['remote-idle'])
    // Only the row left this sidebar; the turn keeps running where it started.
    expect($workingSessionIds.get()).toContain('local-running')
  })

  it('drops a compressed row running on the backend the window left', async () => {
    activate('homelab', 'remote')
    // The live tip still answers to its lineage root, which the merge also matches.
    setSessions([row('local-tip', { _lineage_root_id: 'local-root' })])
    publishSessionState('rt-local', { ...createClientSessionState('local-tip'), busy: true })

    listSidebarSessions.mockResolvedValue(sidebar({ sessions: [row('remote-idle')] }))
    const { result } = renderHook(() => useSessionListActions({ profileScope: 'default' }))

    await act(async () => {
      await result.current.refreshSessions()
    })

    expect($sessions.get().map(s => s.id)).toEqual(['remote-idle'])
  })

  it('drops a row whose turn on the backend the window left finishes mid-refresh', async () => {
    activate('homelab', 'remote')
    setSessions([row('local-done')])
    const running = { ...createClientSessionState('local-done'), busy: true }
    publishSessionState('rt-local', running)

    const pending = deferred<SidebarSessionsResponse>()
    listSidebarSessions.mockReturnValue(pending.promise)
    const { result } = renderHook(() => useSessionListActions({ profileScope: 'default' }))
    const refresh = result.current.refreshSessions()

    // The outgoing turn ends before the new backend's page lands: the row
    // moves from the working set into the settle grace set.
    publishSessionState('rt-local', { ...running, busy: false })
    settled.ids = ['local-done']

    await act(async () => {
      pending.resolve(sidebar({ sessions: [row('remote-idle')] }))
      await refresh
    })

    expect($sessions.get().map(s => s.id)).toEqual(['remote-idle'])
  })

  it("keeps a running row the active backend's own socket reported", async () => {
    activate('homelab', 'remote')
    setSessions([row('remote-running')])
    recordSessionEventScope({ connectionId: 'homelab', profile: 'default', session_id: 'rt-remote' })
    publishSessionState('rt-remote', { ...createClientSessionState('remote-running'), busy: true })

    listSidebarSessions.mockResolvedValue(sidebar({ sessions: [row('remote-old')] }))
    const { result } = renderHook(() => useSessionListActions({ profileScope: 'default' }))

    await act(async () => {
      await result.current.refreshSessions()
    })

    expect(
      $sessions
        .get()
        .map(s => s.id)
        .sort()
    ).toEqual(['remote-old', 'remote-running'])
  })

  it("keeps another gateway's running row in the unified list, which shows every gateway", async () => {
    activate('homelab', 'remote')
    setSessions([row('local-running')])
    publishSessionState('rt-local', { ...createClientSessionState('local-running'), busy: true })

    listSidebarSessions.mockResolvedValue(sidebar({ sessions: [row('remote-idle')] }))
    const { result } = renderHook(() => useSessionListActions({ profileScope: ALL_PROFILES }))

    await act(async () => {
      await result.current.refreshSessions()
    })

    expect(
      $sessions
        .get()
        .map(s => s.id)
        .sort()
    ).toEqual(['local-running', 'remote-idle'])
  })

  it('invalidates an older in-flight delta GET when refreshSessions runs directly (e.g. turn complete)', async () => {
    setApiRequestConnection('local')
    setConnection({ id: 'local', mode: 'local', name: 'This device' } as unknown as HermesConnection)
    setSessions([row('s-direct', { title: 'Initial title' })])

    const staleDelta = deferred<SessionInfo>()
    getSession.mockReset()
    getSession.mockReturnValueOnce(staleDelta.promise)

    // 1. Start a single-row delta GET before refreshSessions runs.
    const pendingDelta = applySessionsChangeDelta(
      [
        {
          connectionId: null,
          deletedIds: new Set(),
          fullRefresh: false,
          profile: 'default',
          sessionIds: new Set(['s-direct']),
          treeChanged: false
        }
      ],
      'local'
    )

    // 2. Direct refreshSessions (turn-complete path) publishes a newer title.
    listSidebarSessions.mockResolvedValueOnce(
      sidebar({ sessions: [row('s-direct', { last_active: 2000, title: 'Fresh turn-complete title' })] })
    )
    const { result } = renderHook(() => useSessionListActions({ profileScope: 'default' }))
    await act(async () => {
      await result.current.refreshSessions()
    })
    expect($sessions.get().find(s => s.id === 's-direct')?.title).toBe('Fresh turn-complete title')

    // 3. The older delta GET resolves last — it must NOT overwrite the newer title.
    staleDelta.resolve(row('s-direct', { last_active: 1500, title: 'Stale delta title' }))
    await pendingDelta

    expect($sessions.get().find(s => s.id === 's-direct')?.title).toBe('Fresh turn-complete title')
  })

  it('fences unified all-profiles refreshSessions across spliced secondary rows without discarding project-cache updates', async () => {
    setApiRequestConnection('local')
    setConnection({ id: 'local', mode: 'local', name: 'This device' } as unknown as HermesConnection)
    const primaryRow = row('s-pri-proj', { profile: 'default', project_id: 'p-pri', title: 'Primary old' })
    const secondaryRow = row('s-sec-1', { connection_id: 'homelab', profile: 'default', title: 'Secondary old' })
    const priCacheKey = portalProjectCacheKey({ connectionId: null, profile: 'default' }, 'p-pri')
    setSessions([primaryRow, secondaryRow])
    $portalProjectSessions.set({
      [priCacheKey]: {
        failed: false,
        loading: false,
        sessionCount: 1,
        sessionIds: ['s-pri-proj'],
        sessions: [primaryRow]
      }
    })

    const staleSecondaryDelta = deferred<SessionInfo>()
    const primaryProjectDelta = deferred<SessionInfo>()
    getSession.mockReset()
    getSession.mockImplementation((id: string) =>
      id === 's-sec-1' ? staleSecondaryDelta.promise : primaryProjectDelta.promise
    )

    // 1. Both a secondary delta GET and a primary project rename GET start before refreshSessions.
    const pendingSec = applySessionsChangeDelta(
      [
        {
          connectionId: 'homelab',
          deletedIds: new Set(),
          fullRefresh: false,
          profile: 'default',
          sessionIds: new Set(['s-sec-1']),
          treeChanged: false
        }
      ],
      'local'
    )
    const pendingPri = applySessionsChangeDelta(
      [
        {
          connectionId: null,
          deletedIds: new Set(),
          fullRefresh: false,
          profile: 'default',
          sessionIds: new Set(['s-pri-proj']),
          treeChanged: false
        }
      ],
      'local'
    )

    // 2. Unified ALL_PROFILES refreshSessions publishes a fresher secondary title (and primary list row),
    //    but does NOT update $portalProjectSessions.
    listSidebarSessions.mockResolvedValueOnce(
      sidebar({
        sessions: [
          row('s-pri-proj', { last_active: 2500, profile: 'default', project_id: 'p-pri', title: 'Primary from list' }),
          row('s-sec-1', {
            connection_id: 'homelab',
            last_active: 2500,
            profile: 'default',
            title: 'Secondary fresh from unified refresh'
          })
        ]
      })
    )
    const { result } = renderHook(() => useSessionListActions({ profileScope: ALL_PROFILES }))
    await act(async () => {
      await result.current.refreshSessions()
    })

    // 3. Stale secondary GET resolves last -> must NOT overwrite the fresher unified $sessions title.
    staleSecondaryDelta.resolve(
      row('s-sec-1', { connection_id: 'homelab', last_active: 1500, profile: 'default', title: 'Secondary stale GET' })
    )
    await pendingSec
    expect($sessions.get().find(s => s.id === 's-sec-1')?.title).toBe('Secondary fresh from unified refresh')

    // 4. Primary project rename GET resolves -> $sessions keeps unified refresh row,
    //    while $portalProjectSessions (untouched by refreshSessions) STILL receives the rename!
    primaryProjectDelta.resolve(
      row('s-pri-proj', { last_active: 2600, profile: 'default', project_id: 'p-pri', title: 'Primary renamed' })
    )
    await pendingPri
    expect($sessions.get().find(s => s.id === 's-pri-proj')?.title).toBe('Primary from list')
    expect($portalProjectSessions.get()?.[priCacheKey]?.sessions?.[0]?.title).toBe('Primary renamed')
  })

  it('limits refreshMessagingSessions fencing to the messaging slice so in-flight desktop renames still land', async () => {
    setApiRequestConnection('local')
    setConnection({ id: 'local', mode: 'local', name: 'This device' } as unknown as HermesConnection)
    setSessions([row('s-desk-1', { source: 'desktop', title: 'Desktop old' })])
    setMessagingSessions([row('s-msg-1', { source: 'telegram', title: 'Telegram old' })])

    const desktopDelta = deferred<SessionInfo>()
    const msgDelta = deferred<SessionInfo>()
    getSession.mockReset()
    getSession.mockImplementation((id: string) => (id === 's-desk-1' ? desktopDelta.promise : msgDelta.promise))

    const pendingDesk = applySessionsChangeDelta(
      [
        {
          connectionId: null,
          deletedIds: new Set(),
          fullRefresh: false,
          profile: 'default',
          sessionIds: new Set(['s-desk-1']),
          treeChanged: false
        }
      ],
      'local'
    )
    const pendingMsg = applySessionsChangeDelta(
      [
        {
          connectionId: null,
          deletedIds: new Set(),
          fullRefresh: false,
          profile: 'default',
          sessionIds: new Set(['s-msg-1']),
          treeChanged: false
        }
      ],
      'local'
    )

    // Messaging-only refresh updates $messagingSessions with a fresher Telegram title.
    listAllProfileSessions.mockResolvedValueOnce({
      sessions: [row('s-msg-1', { last_active: 2500, source: 'telegram', title: 'Telegram fresh' })]
    })
    const { result } = renderHook(() => useSessionListActions({ profileScope: 'default' }))
    await act(async () => {
      await result.current.refreshMessagingSessions()
    })

    // Older Telegram GET is fenced out of $messagingSessions, while the desktop rename STILL lands in $sessions.
    msgDelta.resolve(row('s-msg-1', { last_active: 1500, source: 'telegram', title: 'Telegram stale' }))
    desktopDelta.resolve(row('s-desk-1', { last_active: 2600, source: 'desktop', title: 'Desktop renamed' }))
    await Promise.all([pendingMsg, pendingDesk])

    expect($messagingSessions.get().find(s => s.id === 's-msg-1')?.title).toBe('Telegram fresh')
    expect($sessions.get().find(s => s.id === 's-desk-1')?.title).toBe('Desktop renamed')
  })

  it('keeps an in-flight secondary delta rename when a unified refreshSessions marks that connection uncovered', async () => {
    setApiRequestConnection('local')
    setConnection({ id: 'local', mode: 'local', name: 'This device' } as unknown as HermesConnection)
    setSessions([
      row('s-loc-1', { profile: 'default', title: 'Local old' }),
      row('s-sec-uncov', { connection_id: 'homelab', profile: 'default', title: 'Secondary before' })
    ])

    const secDelta = deferred<SessionInfo>()
    getSession.mockReset()
    getSession.mockReturnValueOnce(secDelta.promise)

    // 1. Secondary delta GET starts before unified refreshSessions.
    const pendingSec = applySessionsChangeDelta(
      [
        {
          connectionId: 'homelab',
          deletedIds: new Set(),
          fullRefresh: false,
          profile: 'default',
          sessionIds: new Set(['s-sec-uncov']),
          treeChanged: false
        }
      ],
      'local'
    )

    // 2. Unified refreshSessions returns a partial page with homelab in uncovered_connections.
    listSidebarSessions.mockResolvedValueOnce({
      cron: { sessions: [] },
      messaging: { sessions: [] },
      recents: {
        sessions: [row('s-loc-1', { last_active: 2500, profile: 'default', title: 'Local fresh' })],
        uncovered_connections: ['homelab']
      }
    })
    const { result } = renderHook(() => useSessionListActions({ profileScope: ALL_PROFILES }))
    await act(async () => {
      await result.current.refreshSessions()
    })

    // 3. Secondary delta GET resolves — must STILL apply because homelab was uncovered.
    secDelta.resolve(
      row('s-sec-uncov', {
        connection_id: 'homelab',
        last_active: 2600,
        profile: 'default',
        title: 'Secondary renamed while uncovered'
      })
    )
    await pendingSec

    expect($sessions.get().find(s => s.id === 's-sec-uncov')?.title).toBe('Secondary renamed while uncovered')
  })

  it('still evicts an unarchived secondary chat from $archivedSessions even after a unified recents refresh fences recents', async () => {
    setApiRequestConnection('local')
    setConnection({ id: 'local', mode: 'local', name: 'This device' } as unknown as HermesConnection)
    const archivedSec = row('s-sec-unarch', {
      archived: true,
      connection_id: 'homelab',
      profile: 'default',
      title: 'Was archived'
    })
    $archivedSessions.set([archivedSec])
    setSessions([row('s-loc-1', { profile: 'default', title: 'Local chat' })])

    const unarchiveDelta = deferred<SessionInfo>()
    getSession.mockReset()
    getSession.mockReturnValueOnce(unarchiveDelta.promise)

    const pendingUnarch = applySessionsChangeDelta(
      [
        {
          connectionId: 'homelab',
          deletedIds: new Set(),
          fullRefresh: false,
          profile: 'default',
          sessionIds: new Set(['s-sec-unarch']),
          treeChanged: true
        }
      ],
      'local'
    )

    // Unified recents refresh publishes the restored row into $sessions (fencing recents, not Archived).
    listSidebarSessions.mockResolvedValueOnce(
      sidebar({
        sessions: [
          row('s-loc-1', { profile: 'default', title: 'Local chat' }),
          row('s-sec-unarch', {
            archived: false,
            connection_id: 'homelab',
            last_active: 3000,
            profile: 'default',
            title: 'Restored in recents'
          })
        ]
      })
    )
    const { result } = renderHook(() => useSessionListActions({ profileScope: ALL_PROFILES }))
    await act(async () => {
      await result.current.refreshSessions()
    })

    unarchiveDelta.resolve(
      row('s-sec-unarch', {
        archived: false,
        connection_id: 'homelab',
        last_active: 3000,
        profile: 'default',
        title: 'Restored via delta'
      })
    )
    const deltaResult = await pendingUnarch

    expect(deltaResult.touchedArchived).toBe(true)
    expect($archivedSessions.get().some(s => s.id === 's-sec-unarch')).toBe(false)
    expect($sessions.get().find(s => s.id === 's-sec-unarch')?.title).toBe('Restored in recents')
  })

  it('excludes structured { profile, error } failed profiles from recents watermark commits', async () => {
    setApiRequestConnection('local')
    setConnection({ id: 'local', mode: 'local', name: 'This device' } as unknown as HermesConnection)
    setSessions([
      row('s-def-1', { profile: 'default', title: 'Default initial' }),
      row('s-cod-1', { profile: 'coder', title: 'Coder initial' })
    ])

    const coderDelta = deferred<SessionInfo>()
    const defaultDelta = deferred<SessionInfo>()
    getSession.mockReset()
    getSession.mockReturnValueOnce(coderDelta.promise).mockReturnValueOnce(defaultDelta.promise)

    const pendingCoderDelta = applySessionsChangeDelta(
      [
        {
          connectionId: 'local',
          deletedIds: new Set(),
          fullRefresh: false,
          profile: 'coder',
          sessionIds: new Set(['s-cod-1']),
          treeChanged: false
        }
      ],
      'local'
    )
    const pendingDefaultDelta = applySessionsChangeDelta(
      [
        {
          connectionId: 'local',
          deletedIds: new Set(),
          fullRefresh: false,
          profile: 'default',
          sessionIds: new Set(['s-def-1']),
          treeChanged: false
        }
      ],
      'local'
    )

    // Unified recents refresh succeeds for default but reports a structured error for coder.
    listSidebarSessions.mockResolvedValueOnce(
      sidebar({
        errors: [{ error: 'database is locked', profile: 'coder' }],
        sessions: [
          row('s-def-1', { last_active: 3000, profile: 'default', title: 'Default fresh from list' }),
          row('s-cod-1', { last_active: 1000, profile: 'coder', title: 'Coder carried forward stale' })
        ]
      })
    )
    const { result } = renderHook(() => useSessionListActions({ profileScope: ALL_PROFILES }))
    await act(async () => {
      await result.current.refreshSessions()
    })

    coderDelta.resolve(
      row('s-cod-1', { last_active: 2500, profile: 'coder', title: 'Coder updated via delta' })
    )
    defaultDelta.resolve(
      row('s-def-1', { last_active: 1500, profile: 'default', title: 'Default stale delta' })
    )
    await Promise.all([pendingCoderDelta, pendingDefaultDelta])

    // Failed profile's delta must still land; succeeded profile's stale delta must be fenced.
    expect($sessions.get().find(s => s.id === 's-cod-1')?.title).toBe('Coder updated via delta')
    expect($sessions.get().find(s => s.id === 's-def-1')?.title).toBe('Default fresh from list')
  })

  it('keeps older open-tile chats carried forward by mergeSessionPage eligible for pending delta renames', async () => {
    setApiRequestConnection('local')
    setConnection({ id: 'local', mode: 'local', name: 'This device' } as unknown as HermesConnection)
    $sessionTiles.set([{ runtimeId: 'rt-old-open', storedSessionId: 's-old-open' }])
    setSessions([
      row('s-recent-1', { last_active: 5000, profile: 'default', title: 'Recent initial' }),
      row('s-old-open', { last_active: 100, profile: 'default', title: 'Older open chat before rename' }),
      row('s-gone', { last_active: 4000, profile: 'default', title: 'Deleted chat' })
    ])

    const carriedDelta = deferred<SessionInfo>()
    const recentDelta = deferred<SessionInfo>()
    const deletedDelta = deferred<SessionInfo>()
    getSession.mockReset()
    getSession
      .mockReturnValueOnce(carriedDelta.promise)
      .mockReturnValueOnce(recentDelta.promise)
      .mockReturnValueOnce(deletedDelta.promise)

    const pendingCarried = applySessionsChangeDelta(
      [
        {
          connectionId: 'local',
          deletedIds: new Set(),
          fullRefresh: false,
          profile: 'default',
          sessionIds: new Set(['s-old-open']),
          treeChanged: false
        }
      ],
      'local'
    )
    const pendingRecent = applySessionsChangeDelta(
      [
        {
          connectionId: 'local',
          deletedIds: new Set(),
          fullRefresh: false,
          profile: 'default',
          sessionIds: new Set(['s-recent-1']),
          treeChanged: false
        }
      ],
      'local'
    )
    const pendingDeleted = applySessionsChangeDelta(
      [
        {
          connectionId: 'local',
          deletedIds: new Set(),
          fullRefresh: false,
          profile: 'default',
          sessionIds: new Set(['s-gone']),
          treeChanged: false
        }
      ],
      'local'
    )

    // Refresh returns only the top page (s-recent-1); mergeSessionPage carries s-old-open forward
    // because it is open in a tile, while s-gone is dropped as deleted.
    listSidebarSessions.mockResolvedValueOnce(
      sidebar({
        sessions: [row('s-recent-1', { last_active: 6000, profile: 'default', title: 'Recent fresh from page' })]
      })
    )
    const { result } = renderHook(() => useSessionListActions({ profileScope: 'default' }))
    await act(async () => {
      await result.current.refreshSessions()
    })

    // All three in-flight deltas resolve after the refresh:
    carriedDelta.resolve(
      row('s-old-open', { last_active: 100, profile: 'default', title: 'Older open chat renamed' })
    )
    recentDelta.resolve(row('s-recent-1', { last_active: 5500, profile: 'default', title: 'Stale recent delta' }))
    deletedDelta.resolve(row('s-gone', { last_active: 4000, profile: 'default', title: 'Zombie deleted chat' }))
    await Promise.all([pendingCarried, pendingRecent, pendingDeleted])

    // Carried-forward open tile receives its rename; page-covered row stays fresh; deleted row cannot resurrect.
    expect($sessions.get().find(s => s.id === 's-old-open')?.title).toBe('Older open chat renamed')
    expect($sessions.get().find(s => s.id === 's-recent-1')?.title).toBe('Recent fresh from page')
    expect($sessions.get().some(s => s.id === 's-gone')).toBe(false)

    $sessionTiles.set([])
  })

  it('keeps older Load-more messaging chats carried forward by publishMessagingRefresh eligible for pending delta renames', async () => {
    setApiRequestConnection('local')
    setConnection({ id: 'local', mode: 'local', name: 'This device' } as unknown as HermesConnection)
    const seed = Array.from({ length: MESSAGING_SECTION_LIMIT }, (_, i) =>
      row(`tg-${i}`, { last_active: 5000 - i, profile: 'default', source: 'telegram', started_at: 4000 - i })
    )
    const paged = row('tg-paged-old', {
      last_active: 100,
      profile: 'default',
      source: 'telegram',
      started_at: 90,
      title: 'Paged TG before'
    })
    setMessagingSessions([...seed, paged])

    const pagedDelta = deferred<SessionInfo>()
    const topDelta = deferred<SessionInfo>()
    getSession.mockReset()
    getSession.mockReturnValueOnce(pagedDelta.promise).mockReturnValueOnce(topDelta.promise)

    const pendingPaged = applySessionsChangeDelta(
      [
        {
          connectionId: 'local',
          deletedIds: new Set(),
          fullRefresh: false,
          profile: 'default',
          sessionIds: new Set(['tg-paged-old']),
          treeChanged: false
        }
      ],
      'local'
    )
    const pendingTop = applySessionsChangeDelta(
      [
        {
          connectionId: 'local',
          deletedIds: new Set(),
          fullRefresh: false,
          profile: 'default',
          sessionIds: new Set(['tg-0']),
          treeChanged: false
        }
      ],
      'local'
    )

    // Capped messaging refresh returns only seed (tg-0..tg-99) and carries tg-paged-old forward.
    const refreshedSeed = seed.map((item, i) => (i === 0 ? { ...item, title: 'Top TG fresh' } : item))
    listSidebarSessions.mockResolvedValueOnce(sidebar({ sessions: [] }, [], refreshedSeed))

    const { result } = renderHook(() => useSessionListActions({ profileScope: 'default' }))
    await act(async () => {
      await result.current.refreshSessions()
    })

    pagedDelta.resolve({ ...paged, title: 'Paged TG renamed' })
    topDelta.resolve({ ...seed[0], title: 'Top TG stale delta' })
    await Promise.all([pendingPaged, pendingTop])

    expect($messagingSessions.get().find(s => s.id === 'tg-paged-old')?.title).toBe('Paged TG renamed')
    expect($messagingSessions.get().find(s => s.id === 'tg-0')?.title).toBe('Top TG fresh')
  })
})

describe('a sidebar refresh keeps messaging rows paged in with Load more', () => {
  it('a capped messaging seed does not collapse a platform the user paged deeper', async () => {
    // One recency page across platforms: Telegram traffic fills it, so only
    // the 3 newest Signal rows make the seed.
    const signal = Array.from({ length: 13 }, (_, i) => row(`signal-${i}`, { last_active: 2000 - i, source: 'signal' }))

    const telegram = Array.from({ length: MESSAGING_SECTION_LIMIT - 3 }, (_, i) =>
      row(`tg-${i}`, { last_active: 3000 - i, source: 'telegram' })
    )

    listAllProfileSessions.mockResolvedValueOnce({ limit: 113, offset: 0, sessions: signal, total: 13 })
    listSidebarSessions.mockResolvedValue(sidebar({ sessions: [] }, [], [...telegram, ...signal.slice(0, 3)]))
    setMessagingSessions(signal.slice(0, 3))
    const { result } = renderHook(() => useSessionListActions({ profileScope: 'default' }))

    await act(async () => {
      await result.current.loadMoreMessagingForPlatform('signal')
    })
    expect($messagingSessions.get().filter(s => s.source === 'signal')).toHaveLength(13)

    // Every finished turn re-reads the sidebar.
    await act(async () => {
      await result.current.refreshSessions()
    })

    expect(
      $messagingSessions
        .get()
        .filter(s => s.source === 'signal')
        .map(s => s.id)
    ).toEqual(signal.map(s => s.id))
    expect($messagingSessions.get().filter(s => s.source === 'telegram')).toHaveLength(telegram.length)
  })

  it('keeps a paged chat older than a one-platform seed window through the next refresh', async () => {
    // 100 newer Telegram chats fill the combined seed window; the paged one is older than all of them.
    const seed = Array.from({ length: MESSAGING_SECTION_LIMIT }, (_, i) =>
      row(`tg-${i}`, { last_active: 5000 - i, source: 'telegram', started_at: 4000 - i })
    )

    const paged = row('work-tg', { last_active: 100, profile: 'work', source: 'telegram', started_at: 90 })
    const gone = row('gone-tg', { last_active: 4990, source: 'telegram', started_at: 4000 })
    setMessagingSessions([...seed, gone])
    listAllProfileSessions.mockResolvedValue({ sessions: [...seed, gone, paged], total: MESSAGING_SECTION_LIMIT + 2 })
    const { result } = renderHook(() => useSessionListActions({ profileScope: ALL_PROFILES }))

    await act(async () => {
      await result.current.loadMoreMessagingForPlatform('telegram')
    })

    expect($messagingSessions.get().map(s => s.id)).toContain('work-tg')

    // The Load more click also deepens recents, whose batched refresh re-seeds messaging at the cap.
    listSidebarSessions.mockResolvedValue(sidebar({ sessions: [] }, [], seed))

    await act(async () => {
      await result.current.refreshSessions()
    })

    const ids = $messagingSessions.get().map(s => s.id)
    // Older than the window's oldest row: the capped page says nothing about it, so it stays.
    expect(ids).toContain('work-tg')
    // Inside the window but not listed: the page is authoritative there, so it goes.
    expect(ids).not.toContain('gone-tg')
    expect(ids).toHaveLength(MESSAGING_SECTION_LIMIT + 1)
  })
})
