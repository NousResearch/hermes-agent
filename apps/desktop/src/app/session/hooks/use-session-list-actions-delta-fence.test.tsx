import { act, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { HermesConnection } from '@/global'
import { type SessionInfo, setApiRequestConnection, type SidebarSessionsResponse } from '@/hermes'
import { setCronJobs } from '@/store/cron'
import { resetLiveSync } from '@/store/live-sync'
import { $portalProjectSessions, portalProjectCacheKey } from '@/store/portal-projects'
import { ALL_PROFILES } from '@/store/profile'
import {
  $cronSessions,
  $messagingSessions,
  $sessions,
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
import { $sessionTiles } from '@/store/session-states'
import { $archivedSessions } from '@/store/sidebar-archive'

import { deferred } from '../../../test/deferred'

import { useSessionListActions } from './use-session-list-actions'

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

const sidebar = (
  recents: {
    errors?: Array<{ error: string; profile: string }>
    profiles_truncated?: Record<string, boolean>
    sessions: SessionInfo[]
  },
  cron: SessionInfo[] = [],
  messaging: SessionInfo[] = []
): SidebarSessionsResponse => ({
  cron: { sessions: cron },
  messaging: { sessions: messaging },
  recents: { errors: recents.errors, profiles_truncated: recents.profiles_truncated, sessions: recents.sessions }
})

const listSidebarSessions = vi.fn()
const listAllProfileSessions = vi.fn()
const getCronJobs = vi.fn()
const getSession = vi.fn()
const gatewayScope = vi.hoisted(() => ({ epoch: 0 }))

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

const removed = vi.hoisted(() => ({ ids: new Set<string>() }))

vi.mock('@/store/session-removal', async importActual => ({
  ...(await importActual<Record<string, unknown>>()),
  $removedSessionIds: { get: () => removed.ids }
}))

const settled = vi.hoisted(() => ({ ids: [] as string[] }))

vi.mock('@/store/session-states', async importActual => ({
  ...(await importActual<Record<string, unknown>>()),
  getRecentlySettledSessionIds: () => settled.ids
}))

beforeEach(() => {
  resetLiveSync()
  gatewayScope.epoch = 0
  settled.ids = []
  getCronJobs.mockReset()
  getCronJobs.mockResolvedValue([])
  getSession.mockReset()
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
  $portalProjectSessions.set({})
  $archivedSessions.set([])
  $sessionTiles.set([])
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
  $portalProjectSessions.set({})
  $archivedSessions.set([])
  $sessionTiles.set([])
})

describe('session-list refresh delta watermarks (HADESK-357)', () => {
  it('invalidates an older in-flight delta GET when refreshSessions runs directly (e.g. turn complete)', async () => {
    setApiRequestConnection('local')
    setConnection({ id: 'local', mode: 'local', name: 'This device' } as unknown as HermesConnection)
    setSessions([row('s-direct', { title: 'Initial title' })])

    const staleDelta = deferred<SessionInfo>()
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

    coderDelta.resolve(row('s-cod-1', { last_active: 2500, profile: 'coder', title: 'Coder updated via delta' }))
    defaultDelta.resolve(row('s-def-1', { last_active: 1500, profile: 'default', title: 'Default stale delta' }))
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
    carriedDelta.resolve(row('s-old-open', { last_active: 100, profile: 'default', title: 'Older open chat renamed' }))
    recentDelta.resolve(row('s-recent-1', { last_active: 5500, profile: 'default', title: 'Stale recent delta' }))
    deletedDelta.resolve(row('s-gone', { last_active: 4000, profile: 'default', title: 'Zombie deleted chat' }))
    await Promise.all([pendingCarried, pendingRecent, pendingDeleted])

    // Carried-forward open tile receives its rename; page-covered row stays fresh; deleted row cannot resurrect.
    expect($sessions.get().find(s => s.id === 's-old-open')?.title).toBe('Older open chat renamed')
    expect($sessions.get().find(s => s.id === 's-recent-1')?.title).toBe('Recent fresh from page')
    expect($sessions.get().some(s => s.id === 's-gone')).toBe(false)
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

  it('qualifies carried-forward session exclusions by owner so same-ID chats in different profiles do not collide', async () => {
    setApiRequestConnection('local')
    setConnection({ id: 'local', mode: 'local', name: 'This device' } as unknown as HermesConnection)
    // Direction 1 (recents): default/s-shared is returned fresh on the page while coder/s-shared is
    // carried forward as an open tile. Bare-ID matching would falsely mark coder/s-shared covered.
    $sessionTiles.set([{ runtimeId: 'rt-coder-shared', storedSessionId: 's-shared' }])
    setSessions([
      row('s-shared', { last_active: 5000, profile: 'default', title: 'Default shared initial' }),
      row('s-shared', { last_active: 100, profile: 'coder', title: 'Coder shared initial' })
    ])

    // Direction 2 (messaging): coder/tg-shared is carried forward past the capped Load-more window,
    // while default/tg-shared was inside the window and deleted on the server. Bare-ID matching would
    // falsely exempt deleted default/tg-shared from fencing and let it resurrect.
    const seed = Array.from({ length: MESSAGING_SECTION_LIMIT }, (_, i) =>
      row(`tg-${i}`, { last_active: 5000 - i, profile: 'default', source: 'telegram', started_at: 4000 - i })
    )
    setMessagingSessions([
      ...seed,
      row('tg-shared', {
        last_active: 4950,
        profile: 'default',
        source: 'telegram',
        started_at: 4000,
        title: 'Default TG deleted'
      }),
      row('tg-shared', {
        last_active: 100,
        profile: 'coder',
        source: 'telegram',
        started_at: 90,
        title: 'Coder TG carried'
      })
    ])

    const defaultSharedDelta = deferred<SessionInfo>()
    const coderSharedDelta = deferred<SessionInfo>()
    const defaultDeletedTgDelta = deferred<SessionInfo>()
    const coderCarriedTgDelta = deferred<SessionInfo>()
    getSession
      .mockReturnValueOnce(defaultSharedDelta.promise)
      .mockReturnValueOnce(coderSharedDelta.promise)
      .mockReturnValueOnce(defaultDeletedTgDelta.promise)
      .mockReturnValueOnce(coderCarriedTgDelta.promise)

    const pDefShared = applySessionsChangeDelta(
      [
        {
          connectionId: 'local',
          deletedIds: new Set(),
          fullRefresh: false,
          profile: 'default',
          sessionIds: new Set(['s-shared']),
          treeChanged: false
        }
      ],
      'local'
    )
    const pCodShared = applySessionsChangeDelta(
      [
        {
          connectionId: 'local',
          deletedIds: new Set(),
          fullRefresh: false,
          profile: 'coder',
          sessionIds: new Set(['s-shared']),
          treeChanged: false
        }
      ],
      'local'
    )
    const pDefDelTg = applySessionsChangeDelta(
      [
        {
          connectionId: 'local',
          deletedIds: new Set(),
          fullRefresh: false,
          profile: 'default',
          sessionIds: new Set(['tg-shared']),
          treeChanged: false
        }
      ],
      'local'
    )
    const pCodCarriedTg = applySessionsChangeDelta(
      [
        {
          connectionId: 'local',
          deletedIds: new Set(),
          fullRefresh: false,
          profile: 'coder',
          sessionIds: new Set(['tg-shared']),
          treeChanged: false
        }
      ],
      'local'
    )

    listSidebarSessions.mockResolvedValueOnce(
      sidebar(
        { sessions: [row('s-shared', { last_active: 6000, profile: 'default', title: 'Default shared fresh' })] },
        [],
        seed
      )
    )
    const { result } = renderHook(() => useSessionListActions({ profileScope: ALL_PROFILES }))
    await act(async () => {
      await result.current.refreshSessions()
    })

    defaultSharedDelta.resolve(
      row('s-shared', { last_active: 5500, profile: 'default', title: 'Default shared stale' })
    )
    coderSharedDelta.resolve(row('s-shared', { last_active: 100, profile: 'coder', title: 'Coder shared renamed' }))
    defaultDeletedTgDelta.resolve(
      row('tg-shared', {
        last_active: 4950,
        profile: 'default',
        source: 'telegram',
        title: 'Default TG zombie resurrect'
      })
    )
    coderCarriedTgDelta.resolve(
      row('tg-shared', { last_active: 100, profile: 'coder', source: 'telegram', title: 'Coder TG renamed' })
    )
    await Promise.all([pDefShared, pCodShared, pDefDelTg, pCodCarriedTg])

    // Direction 1: default/s-shared stays fresh; coder/s-shared gets its rename.
    expect($sessions.get().find(s => s.id === 's-shared' && s.profile === 'default')?.title).toBe(
      'Default shared fresh'
    )
    expect($sessions.get().find(s => s.id === 's-shared' && s.profile === 'coder')?.title).toBe('Coder shared renamed')
    // Direction 2: coder/tg-shared gets its rename; deleted default/tg-shared stays fenced and cannot resurrect.
    expect($messagingSessions.get().find(s => s.id === 'tg-shared' && s.profile === 'coder')?.title).toBe(
      'Coder TG renamed'
    )
    expect($messagingSessions.get().some(s => s.id === 'tg-shared' && s.profile === 'default')).toBe(false)
  })

  it('still fences a fetched row when mergeSessionPage carries a non-local connection_id onto an untagged refresh row', async () => {
    setApiRequestConnection('local')
    setConnection({ id: 'local', mode: 'local', name: 'This device' } as unknown as HermesConnection)
    // Previous row carries a non-local connection_id tag; server returns the same row untagged with a fresher title.
    setSessions([
      row('s-tagged', {
        connection_id: 'homelab',
        last_active: 1000,
        profile: 'default',
        title: 'Tagged before'
      })
    ])

    const staleTaggedDelta = deferred<SessionInfo>()
    getSession.mockReturnValueOnce(staleTaggedDelta.promise)

    const pendingStale = applySessionsChangeDelta(
      [
        {
          connectionId: 'homelab',
          deletedIds: new Set(),
          fullRefresh: false,
          profile: 'default',
          sessionIds: new Set(['s-tagged']),
          treeChanged: false
        }
      ],
      'local'
    )

    // Unified local refresh returns s-tagged untagged (no connection_id); mergeSessionPage preserves
    // previous.connection_id = 'homelab' on the merged row. Because s-tagged WAS fetched, it must NOT
    // be treated as a carried-forward survivor.
    listSidebarSessions.mockResolvedValueOnce(
      sidebar({
        sessions: [row('s-tagged', { last_active: 3000, profile: 'default', title: 'Fresh untagged title' })]
      })
    )
    const { result } = renderHook(() => useSessionListActions({ profileScope: ALL_PROFILES }))
    await act(async () => {
      await result.current.refreshSessions()
    })
    expect($sessions.get().find(s => s.id === 's-tagged')?.connection_id).toBe('homelab')
    expect($sessions.get().find(s => s.id === 's-tagged')?.title).toBe('Fresh untagged title')

    // Older 'homelab' delta GET resolves last — must stay fenced and NOT overwrite the fresh page title.
    staleTaggedDelta.resolve(
      row('s-tagged', {
        connection_id: 'homelab',
        last_active: 1500,
        profile: 'default',
        title: 'Stale homelab delta'
      })
    )
    await pendingStale

    expect($sessions.get().find(s => s.id === 's-tagged')?.title).toBe('Fresh untagged title')
  })

  it('keeps pending cron and messaging renames eligible when a refresh reports a wildcard all-profiles scan error', async () => {
    setApiRequestConnection('local')
    setConnection({ id: 'local', mode: 'local', name: 'This device' } as unknown as HermesConnection)
    setCronSessions([row('s-cron-1', { last_active: 1000, profile: 'default', source: 'cron', title: 'Cron old' })])
    setMessagingSessions([
      row('s-tg-1', { last_active: 1000, profile: 'default', source: 'telegram', title: 'TG old' })
    ])

    const cronDelta = deferred<SessionInfo>()
    const tgDelta = deferred<SessionInfo>()
    getSession.mockReturnValueOnce(cronDelta.promise).mockReturnValueOnce(tgDelta.promise)

    const pCron = applySessionsChangeDelta(
      [
        {
          connectionId: 'local',
          deletedIds: new Set(),
          fullRefresh: false,
          profile: 'default',
          sessionIds: new Set(['s-cron-1']),
          treeChanged: false
        }
      ],
      'local'
    )
    const pTg = applySessionsChangeDelta(
      [
        {
          connectionId: 'local',
          deletedIds: new Set(),
          fullRefresh: false,
          profile: 'default',
          sessionIds: new Set(['s-tg-1']),
          treeChanged: false
        }
      ],
      'local'
    )

    // Batched sidebar refresh reports a wildcard profile:'all' scan error; carryForwardFailedProfileSessions
    // preserves prior cron and messaging rows, so their pending renames must stay eligible.
    listSidebarSessions.mockResolvedValueOnce({
      cron: { errors: [{ error: 'scan failed', profile: 'all' }], sessions: [] },
      messaging: { errors: [{ error: 'scan failed', profile: 'all' }], sessions: [] },
      recents: { errors: [{ error: 'scan failed', profile: 'all' }], sessions: [] }
    })
    const { result } = renderHook(() => useSessionListActions({ profileScope: ALL_PROFILES }))
    await act(async () => {
      await result.current.refreshSessions()
    })

    cronDelta.resolve(row('s-cron-1', { last_active: 2500, profile: 'default', source: 'cron', title: 'Cron renamed' }))
    tgDelta.resolve(row('s-tg-1', { last_active: 2500, profile: 'default', source: 'telegram', title: 'TG renamed' }))
    await Promise.all([pCron, pTg])

    expect($cronSessions.get().find(s => s.id === 's-cron-1')?.title).toBe('Cron renamed')
    expect($messagingSessions.get().find(s => s.id === 's-tg-1')?.title).toBe('TG renamed')
  })

  it('fences fresh secondary gateway rows while keeping carried primary rows eligible on a primary profile:all scan error', async () => {
    setApiRequestConnection('local')
    setConnection({ id: 'local', mode: 'local', name: 'This device' } as unknown as HermesConnection)
    setSessions([
      row('s-pri-carried', { last_active: 1000, profile: 'default', title: 'Primary old' }),
      row('s-sec-fresh', { connection_id: 'homelab', last_active: 1000, profile: 'default', title: 'Secondary old' })
    ])

    const priDelta = deferred<SessionInfo>()
    const secDelta = deferred<SessionInfo>()
    getSession.mockReturnValueOnce(priDelta.promise).mockReturnValueOnce(secDelta.promise)

    const pPri = applySessionsChangeDelta(
      [
        {
          connectionId: 'local',
          deletedIds: new Set(),
          fullRefresh: false,
          profile: 'default',
          sessionIds: new Set(['s-pri-carried']),
          treeChanged: false
        }
      ],
      'local'
    )
    const pSec = applySessionsChangeDelta(
      [
        {
          connectionId: 'homelab',
          deletedIds: new Set(),
          fullRefresh: false,
          profile: 'default',
          sessionIds: new Set(['s-sec-fresh']),
          treeChanged: false
        }
      ],
      'local'
    )

    // Primary local scan fails with profile:'all' (carrying primary rows forward), while secondary
    // 'homelab' answers with a fresh title in the same unified response.
    listSidebarSessions.mockResolvedValueOnce(
      sidebar({
        errors: [{ error: 'primary scan failed', profile: 'all' }],
        sessions: [
          row('s-sec-fresh', {
            connection_id: 'homelab',
            last_active: 3000,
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

    priDelta.resolve(row('s-pri-carried', { last_active: 2500, profile: 'default', title: 'Primary renamed' }))
    secDelta.resolve(
      row('s-sec-fresh', {
        connection_id: 'homelab',
        last_active: 1500,
        profile: 'default',
        title: 'Secondary stale delta'
      })
    )
    await Promise.all([pPri, pSec])

    // Carried primary row receives its rename; fresh secondary row stays fenced against the older GET.
    expect($sessions.get().find(s => s.id === 's-pri-carried')?.title).toBe('Primary renamed')
    expect($sessions.get().find(s => s.id === 's-sec-fresh')?.title).toBe('Secondary fresh from unified refresh')
  })

  it('fences fresh untagged per-profile remote-override rows while keeping carried primary rows eligible on a primary profile:all scan error', async () => {
    setApiRequestConnection('local')
    setConnection({ id: 'local', mode: 'local', name: 'This device' } as unknown as HermesConnection)
    setSessions([
      row('s-pri-carried', { last_active: 1000, profile: 'default', title: 'Primary old' }),
      row('s-remote-override', { last_active: 1000, profile: 'remote-box', title: 'Remote override old' })
    ])

    const priDelta = deferred<SessionInfo>()
    const overrideDelta = deferred<SessionInfo>()
    getSession.mockReturnValueOnce(priDelta.promise).mockReturnValueOnce(overrideDelta.promise)

    const pPri = applySessionsChangeDelta(
      [
        {
          connectionId: 'local',
          deletedIds: new Set(),
          fullRefresh: false,
          profile: 'default',
          sessionIds: new Set(['s-pri-carried']),
          treeChanged: false
        }
      ],
      'local'
    )
    const pOverride = applySessionsChangeDelta(
      [
        {
          connectionId: null,
          deletedIds: new Set(),
          fullRefresh: false,
          profile: 'remote-box',
          sessionIds: new Set(['s-remote-override']),
          treeChanged: false
        }
      ],
      'local'
    )

    // Primary local scan fails with profile:'all', while a per-profile remote override returns
    // an untagged row (profile set, no connection_id) in the same unified response.
    listSidebarSessions.mockResolvedValueOnce(
      sidebar({
        errors: [{ error: 'primary scan failed', profile: 'all' }],
        sessions: [
          row('s-remote-override', {
            last_active: 3000,
            profile: 'remote-box',
            title: 'Remote override fresh from unified refresh'
          })
        ]
      })
    )
    const { result } = renderHook(() => useSessionListActions({ profileScope: ALL_PROFILES }))
    await act(async () => {
      await result.current.refreshSessions()
    })

    priDelta.resolve(row('s-pri-carried', { last_active: 2500, profile: 'default', title: 'Primary renamed' }))
    overrideDelta.resolve(
      row('s-remote-override', {
        last_active: 1500,
        profile: 'remote-box',
        title: 'Remote override stale delta'
      })
    )
    await Promise.all([pPri, pOverride])

    // Carried primary row receives its rename; fresh untagged remote-override row stays fenced.
    expect($sessions.get().find(s => s.id === 's-pri-carried')?.title).toBe('Primary renamed')
    expect($sessions.get().find(s => s.id === 's-remote-override')?.title).toBe(
      'Remote override fresh from unified refresh'
    )
  })
})
