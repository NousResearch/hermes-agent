// @vitest-environment jsdom
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

import type { HermesConnection } from '@/global'
import { createClientSessionState } from '@/lib/chat-runtime'
import { onPersistenceEvent, readKey, writeKey } from '@/lib/storage'
import { $closedErrors } from '@/store/closed-errors'
import { $activeGatewayProfile } from '@/store/profile'
import {
  $sessions,
  $sessionsLoading,
  mergeSessionPage,
  setConnection,
  setRememberedSessionId,
  setSessions,
  setSessionsLoading,
  setUnlistedSessionOwnerRows
} from '@/store/session'
import { deleteRuntimeSessionOwner, recordRuntimeSessionEventScope } from '@/store/session-runtime-owners'
import { $sessionStates, $sessionTiles, saveTiles } from '@/store/session-states'
import { $shellChoice } from '@/store/shell-variant'
import { isOpenDraftRow } from '@/store/sidebar-draft-rows'
import type { SessionInfo } from '@/types/hermes'

import {
  $sidebarSnapshotRefreshing,
  _resetSidebarSnapshotForTests,
  clearAllSidebarSnapshots,
  currentSidebarSnapshotScope,
  ensureSidebarSnapshotForScope,
  hydrateSidebarSnapshot,
  installSidebarSnapshotBoot,
  isSidebarSnapshotPainted,
  markSidebarSnapshotLive,
  readSidebarSnapshot,
  saveSidebarSnapshot,
  SIDEBAR_SNAPSHOT_KEY_PREFIX,
  SIDEBAR_SNAPSHOT_MAX_ROWS,
  SIDEBAR_SNAPSHOT_MAX_SCOPES,
  sidebarSnapshotMachineKey,
  sidebarSnapshotScopeForProfile,
  sidebarSnapshotScopeKey
} from './sidebar-snapshot'

const row = (id: string, extra: Partial<SessionInfo> = {}): SessionInfo =>
  ({
    id,
    title: id,
    message_count: 1,
    source: 'desktop',
    started_at: 1_000,
    last_active: 1_000,
    ...extra
  }) as SessionInfo

const remote = (connectionId: string, baseUrl = 'https://gw.example:8443', profile = 'default'): HermesConnection =>
  ({
    baseUrl,
    connectionId,
    mode: 'remote',
    profile,
    token: 't',
    wsUrl: 'ws://x'
  }) as unknown as HermesConnection

const localScope = sidebarSnapshotScopeKey('local', 'default')
const workScope = sidebarSnapshotScopeKey('local', 'work')

beforeAll(() => {
  installSidebarSnapshotBoot()
})

beforeEach(() => {
  window.localStorage.clear()
  setSessions([])
  setSessionsLoading(false)
  _resetSidebarSnapshotForTests()
})

afterEach(() => {
  vi.useRealTimers()
})

describe('sidebar snapshot cold boot', () => {
  it('restores the last finished reply time without reviving stale running flags', () => {
    saveSidebarSnapshot(localScope, [
      row('working', { last_active: 3000, last_completed_at: 1500, is_running: true }),
      row('new', { last_active: 2000, last_completed_at: null })
    ])
    hydrateSidebarSnapshot(localScope)
    expect($sessions.get().map(session => session.last_completed_at)).toEqual([1500, null])
    expect($sessions.get()[0].is_running).toBeUndefined()
  })

  it('keeps the pre-turn age instead of caching legacy heartbeats across reloads', () => {
    saveSidebarSnapshot(localScope, [row('chat', { last_active: 1500 })])
    const live = row('chat', { turn_started_at: 2000, last_active: 3000 })
    saveSidebarSnapshot(localScope, [live])
    saveSidebarSnapshot(localScope, [{ ...live, last_active: 4000 }])
    hydrateSidebarSnapshot(localScope)
    expect($sessions.get()[0].last_active).toBe(1500)
    expect($sessions.get()[0].turn_started_at).toBeUndefined()
  })

  it('does not restore a first-turn heartbeat after switching to a legacy listing', () => {
    saveSidebarSnapshot(localScope, [row('new', { last_active: 3000, last_completed_at: null })])
    saveSidebarSnapshot(localScope, [row('new', { last_active: 4000, is_running: true })])
    hydrateSidebarSnapshot(localScope)
    expect($sessions.get()[0].last_active).toBe(1000)
  })

  it('does not save a remote optimistic send before the running listing arrives', () => {
    const chat = row('chat', { connection_id: 'cloud', profile: 'default', last_active: 1500 })
    const twin = { ...chat, connection_id: 'other' }
    saveSidebarSnapshot(localScope, [chat, twin])
    recordRuntimeSessionEventScope({ connectionId: 'cloud', profile: 'default', session_id: 'stream' })
    try {
      $sessionStates.set({ stream: { ...createClientSessionState('chat'), busy: true, turnStartedAt: 2000 } })
      saveSidebarSnapshot(localScope, [{ ...chat, last_active: 3000 }, { ...twin, last_active: 2500 }])
      const saved = readSidebarSnapshot(localScope)!
      expect(saved.find(r => r.connection_id === 'cloud')?.last_active).toBe(1500)
      expect(saved.find(r => r.connection_id === 'other')?.last_active).toBe(2500)
    } finally {
      $sessionStates.set({})
      deleteRuntimeSessionOwner('stream')
    }
  })

  it('repairs a pre-upgrade snapshot whose activity was written during the current turn', () => {
    saveSidebarSnapshot(localScope, [row('chat', { last_active: 3000 })])
    saveSidebarSnapshot(localScope, [row('chat', { last_active: 4000, turn_started_at: 2000 })])
    expect(readSidebarSnapshot(localScope)![0].last_active).toBe(1000)
  })

  it('paints the cached rows before any live RPC resolves', () => {
    saveSidebarSnapshot(localScope, [
      row('old', { last_active: 1_000 }),
      row('newer', { last_active: 3_000 }),
      row('middle', { last_active: 2_000 })
    ])

    expect($sessions.get()).toHaveLength(0)

    expect(hydrateSidebarSnapshot(localScope)).toBe(3)
    // Recency-first, matching the sidebar's server order.
    expect($sessions.get().map(session => session.id)).toEqual(['newer', 'middle', 'old'])
    // Rows are painted; the remaining work is a quiet refresh, not a skeleton.
    expect($sidebarSnapshotRefreshing.get()).toBe(true)
  })

  it('does nothing (and stays unbusy) without a snapshot', () => {
    expect(hydrateSidebarSnapshot(localScope)).toBe(0)
    expect($sessions.get()).toEqual([])
    expect($sidebarSnapshotRefreshing.get()).toBe(false)
  })

  it('never replaces live rows with a cached page', () => {
    saveSidebarSnapshot(localScope, [row('cached')])
    markSidebarSnapshotLive(localScope, [row('live')])

    expect(hydrateSidebarSnapshot(localScope)).toBe(1)
    expect($sessions.get().map(session => session.id)).toEqual(['live'])
  })
})

describe('sidebar snapshot on a launch whose gateway is still starting', () => {
  const firstRender = async (localProfile: null | string) => {
    saveSidebarSnapshot(localScope, [row('kept')])
    vi.stubGlobal('hermesDesktop', { localProfile })
    vi.resetModules()
    // The classic shell lists one agent's chats at a time.
    ;(await import('@/store/shell-variant')).$shellChoice.set(false)
    ;(await import('./sidebar-snapshot')).installSidebarSnapshotBoot()

    return (await import('@/store/session')).$sessions.get().map(session => session.id)
  }

  afterEach(() => {
    vi.unstubAllGlobals()
    vi.resetModules()
  })

  it('already has the list this machine kept, and never paints it for a window opening elsewhere', async () => {
    expect(await firstRender('default')).toEqual(['kept'])
    expect(await firstRender(null)).toEqual([])
    expect(await firstRender('work')).toEqual([])
  })
})

describe('sidebar snapshot reconciliation', () => {
  it('adopts the reconciled live page and rewrites the cache', () => {
    saveSidebarSnapshot(localScope, [
      row('kept-title', { last_active: 3_000 }),
      row('stale', { last_active: 1_000 }),
      row('selected', { last_active: 2_000 })
    ])
    hydrateSidebarSnapshot(localScope)

    const incoming = [
      row('kept-title', { title: 'Renamed by the server', last_active: 4_000 }),
      row('fresh', { last_active: 3_500 })
    ]

    const merged = mergeSessionPage($sessions.get(), incoming, ['selected'])

    setSessions(merged)
    markSidebarSnapshotLive(localScope, merged)

    expect($sessions.get().map(session => session.id)).toEqual(['kept-title', 'fresh', 'selected'])
    expect($sidebarSnapshotRefreshing.get()).toBe(false)

    const stored = readSidebarSnapshot(localScope)!
    expect(stored.map(session => session.id)).toEqual(['kept-title', 'fresh', 'selected'])
    expect(stored[0].title).toBe('Renamed by the server')
  })

  it('clears the cache when a profile returns an explicit empty page', () => {
    saveSidebarSnapshot(localScope, [row('gone')])
    hydrateSidebarSnapshot(localScope)

    markSidebarSnapshotLive(localScope, [])

    expect(readKey(localScope)).toBeNull()
    expect(readSidebarSnapshot(localScope)).toBeNull()
    expect($sidebarSnapshotRefreshing.get()).toBe(false)
  })

  it('keeps renames/removals that mutate the painted list after the live page', () => {
    vi.useFakeTimers()

    setConnection({
      baseUrl: 'http://local',
      connectionId: 'local',
      isFullscreen: false,
      mode: 'local'
    } as unknown as HermesConnection)
    const scope = currentSidebarSnapshotScope()!
    markSidebarSnapshotLive(scope, [row('one'), row('two')])
    setSessions([row('one', { title: 'Renamed locally' })])

    vi.advanceTimersByTime(400)

    const stored = readSidebarSnapshot(scope)!

    expect(stored).toHaveLength(1)
    expect(stored[0]).toMatchObject({ id: 'one', title: 'Renamed locally' })
  })
})

describe('sidebar snapshot scoping', () => {
  it('never shares a cache between profiles on the same machine', () => {
    saveSidebarSnapshot(localScope, [row('default-row')])
    saveSidebarSnapshot(workScope, [row('work-row')])

    expect(hydrateSidebarSnapshot(localScope)).toBe(1)
    expect($sessions.get().map(session => session.id)).toEqual(['default-row'])

    setSessions([])
    _resetSidebarSnapshotForTests()

    expect(hydrateSidebarSnapshot(workScope)).toBe(1)
    expect($sessions.get().map(session => session.id)).toEqual(['work-row'])
  })

  it('keys a connection by both registry id and resolved base URL', () => {
    const a = sidebarSnapshotScopeForProfile('default', remote('gw-1', 'https://a.example'))
    const repointed = sidebarSnapshotScopeForProfile('default', remote('gw-1', 'https://b.example'))

    expect(a).not.toBe(repointed)
    expect(sidebarSnapshotMachineKey(remote('gw-1', 'https://a.example'))).not.toBe(
      sidebarSnapshotMachineKey(remote('gw-2', 'https://a.example'))
    )
  })

  it('swaps a cached page when the machine changes, never painting the old one', () => {
    saveSidebarSnapshot(localScope, [row('this-machine')])
    const remoteScope = sidebarSnapshotScopeForProfile('default', remote('gw-1'))!
    saveSidebarSnapshot(remoteScope, [row('remote-machine')])

    hydrateSidebarSnapshot(localScope)
    expect($sessions.get().map(session => session.id)).toEqual(['this-machine'])

    ensureSidebarSnapshotForScope(remoteScope)

    expect($sessions.get().map(session => session.id)).toEqual(['remote-machine'])
    expect($sidebarSnapshotRefreshing.get()).toBe(true)
  })

  it('has no scope until a connection descriptor is observed', () => {
    setConnection(null)
    expect(currentSidebarSnapshotScope()).toBeNull()
    expect(sidebarSnapshotScopeForProfile('default')).toBeNull()

    setConnection({
      baseUrl: 'http://local',
      connectionId: 'local',
      isFullscreen: false,
      mode: 'local'
    } as unknown as HermesConnection)

    const scope = currentSidebarSnapshotScope()

    expect(scope).not.toBeNull()
    expect(scope!.startsWith(`${SIDEBAR_SNAPSHOT_KEY_PREFIX}.`)).toBe(true)

    markSidebarSnapshotLive(scope!, [row('x')])
    expect(readSidebarSnapshot(scope!)).toHaveLength(1)
  })
})

describe('sidebar snapshot safety', () => {
  it('fails closed on corrupt JSON', () => {
    writeKey(localScope, '{ definitely not json')

    expect(hydrateSidebarSnapshot(localScope)).toBe(0)
    expect($sessions.get()).toEqual([])
    expect($sidebarSnapshotRefreshing.get()).toBe(false)
  })

  it('fails closed on an unknown schema version', () => {
    writeKey(localScope, JSON.stringify({ v: 99, savedAt: 0, rows: [row('old')] }))

    expect(hydrateSidebarSnapshot(localScope)).toBe(0)
    expect($sessions.get()).toEqual([])
  })

  it('drops individual malformed rows but keeps the valid page', () => {
    writeKey(
      localScope,
      JSON.stringify({ v: 1, savedAt: 0, rows: [{ nope: true }, { id: 'valid', title: 'ok' }, null] })
    )

    expect(hydrateSidebarSnapshot(localScope)).toBe(1)
    expect($sessions.get()[0]).toMatchObject({ id: 'valid', title: 'ok' })
  })

  it('never persists message previews', () => {
    saveSidebarSnapshot(localScope, [row('secret', { preview: 'TOP SECRET MESSAGE BODY' })])

    const raw = readKey(localScope)!

    expect(raw).not.toContain('TOP SECRET')
    expect(JSON.parse(raw).rows[0].preview).toBeNull()
  })

  it('preserves branch naming and fork boundary metadata across reload while still dropping preview', () => {
    saveSidebarSnapshot(localScope, [
      row('branch-1', {
        _branched_from: 'parent-1',
        first_branch_message: 'Try passkeys instead',
        fork_after_row_id: 42,
        parent_session_id: 'parent-1',
        preview: 'Parent opening secret',
        title: 'Auth refactor #2',
        title_source: 'derived'
      })
    ])

    const raw = readKey(localScope)!

    expect(raw).not.toContain('Parent opening secret')
    expect(hydrateSidebarSnapshot(localScope)).toBe(1)
    expect($sessions.get()[0]).toMatchObject({
      _branched_from: 'parent-1',
      first_branch_message: 'Try passkeys instead',
      fork_after_row_id: 42,
      preview: null,
      title_source: 'derived'
    })
  })

  it('caps rows per scope and scopes kept overall', () => {
    saveSidebarSnapshot(
      localScope,
      Array.from({ length: SIDEBAR_SNAPSHOT_MAX_ROWS + 20 }, (_, index) =>
        row(`row-${index}`, { last_active: 1_000 + index, started_at: 0 })
      )
    )

    const bounded = readSidebarSnapshot(localScope)!

    expect(bounded).toHaveLength(SIDEBAR_SNAPSHOT_MAX_ROWS)
    expect(bounded[0]).toMatchObject({ last_active: 1_000 + SIDEBAR_SNAPSHOT_MAX_ROWS + 19 })
    expect(bounded[0].id).toBe(`row-${SIDEBAR_SNAPSHOT_MAX_ROWS + 19}`)

    window.localStorage.clear()
    _resetSidebarSnapshotForTests()

    const scopes = Array.from({ length: SIDEBAR_SNAPSHOT_MAX_SCOPES + 2 }, (_, index) =>
      sidebarSnapshotScopeKey('local', `profile-${index}`)
    )

    for (const scope of scopes) {
      saveSidebarSnapshot(scope, [row(`row-${scope}`)])
    }

    expect(readKey(scopes[0])).toBeNull()
    expect(readKey(scopes[1])).toBeNull()
    expect(readKey(scopes.at(-1)!)).not.toBeNull()
    expect(JSON.parse(readKey(`${SIDEBAR_SNAPSHOT_KEY_PREFIX}.index`)!)).toHaveLength(SIDEBAR_SNAPSHOT_MAX_SCOPES)
  })
})

describe('sidebar snapshot machine switches', () => {
  it('holds the skeleton instead of flashing empty when the new machine has no cache', () => {
    saveSidebarSnapshot(localScope, [row('local-row')])
    hydrateSidebarSnapshot(localScope)
    expect(isSidebarSnapshotPainted(localScope)).toBe(true)

    ensureSidebarSnapshotForScope(sidebarSnapshotScopeForProfile('default', remote('gw-1'))!)

    expect($sessions.get()).toEqual([])
    expect($sessionsLoading.get()).toBe(true)
    expect($sidebarSnapshotRefreshing.get()).toBe(false)
  })

  it('keeps live rows on screen until the new machine live page lands', () => {
    setSessions([row('live-row')])
    markSidebarSnapshotLive(localScope, $sessions.get())

    ensureSidebarSnapshotForScope(sidebarSnapshotScopeForProfile('default', remote('gw-1'))!)

    expect($sessions.get().map(session => session.id)).toEqual(['live-row'])
    expect($sessionsLoading.get()).toBe(false)
  })
})

describe('sidebar snapshot cached-row fidelity', () => {
  it('preserves project_id tri-state and absence', () => {
    saveSidebarSnapshot(localScope, [
      row('absent'),
      row('null', { project_id: null }),
      row('detached', { project_id: '' }),
      row('explicit', { project_id: 'project-1' })
    ])

    const stored = readSidebarSnapshot(localScope)!
    const byId = new Map(stored.map(session => [session.id, session]))

    expect(Object.hasOwn(byId.get('absent')!, 'project_id')).toBe(false)
    expect(byId.get('null')!.project_id).toBeNull()
    expect(byId.get('detached')!.project_id).toBe('')
    expect(byId.get('explicit')!.project_id).toBe('project-1')
  })

  it('never paints a stale active badge from the cache', () => {
    saveSidebarSnapshot(localScope, [row('active', { is_active: true })])

    expect(readSidebarSnapshot(localScope)![0].is_active).toBe(false)
  })

  it('deduplicates by connection + profile + id, not bare id', () => {
    saveSidebarSnapshot(localScope, [
      row('same-id', { connection_id: 'gw-a', last_active: 2_000 }),
      row('same-id', { connection_id: 'gw-b', last_active: 1_000 })
    ])

    expect(readSidebarSnapshot(localScope)).toHaveLength(2)
  })
})

describe('sidebar snapshot persistence guard', () => {
  it('never persists rows that were painted from a snapshot', () => {
    vi.useFakeTimers()
    saveSidebarSnapshot(localScope, [row('cached')])
    hydrateSidebarSnapshot(localScope)
    setSessions([row('mutated')])

    vi.advanceTimersByTime(400)

    expect(readSidebarSnapshot(localScope)!.map(session => session.id)).toEqual(['cached'])
  })

  it('a live page cancels a pending debounce write', () => {
    vi.useFakeTimers()
    markSidebarSnapshotLive(localScope, [row('live')])
    setSessions([row('later')])
    markSidebarSnapshotLive(localScope, [row('authoritative')])

    vi.advanceTimersByTime(400)

    expect(readSidebarSnapshot(localScope)!.map(session => session.id)).toEqual(['authoritative'])
  })

  it('a machine transition cancels the pending write for the scope being left', () => {
    vi.useFakeTimers()
    setConnection({
      baseUrl: 'http://local',
      connectionId: 'local',
      isFullscreen: false,
      mode: 'local'
    } as unknown as HermesConnection)
    const leftScope = currentSidebarSnapshotScope()!
    markSidebarSnapshotLive(leftScope, [row('kept')])
    setSessions([row('later')])

    ensureSidebarSnapshotForScope(sidebarSnapshotScopeForProfile('default', remote('gw-1'))!)
    vi.advanceTimersByTime(400)

    expect(readSidebarSnapshot(leftScope)!.map(session => session.id)).toEqual(['kept'])
  })
})

describe('sidebar snapshot sign-out', () => {
  it('removes every cached page and the index, and the errors kept in Notifications', () => {
    $closedErrors.set([
      { closedAt: 0, count: 1, notification: { createdAt: 0, id: 'x', kind: 'error', message: 'x' }, seen: false }
    ])
    saveSidebarSnapshot(localScope, [row('default-row')])
    saveSidebarSnapshot(workScope, [row('work-row')])
    expect(readSidebarSnapshot(localScope)).toHaveLength(1)
    expect(readSidebarSnapshot(workScope)).toHaveLength(1)

    clearAllSidebarSnapshots()

    expect(readKey(localScope)).toBeNull()
    expect(readKey(workScope)).toBeNull()
    expect(readKey(`${SIDEBAR_SNAPSHOT_KEY_PREFIX}.index`)).toBeNull()
    expect(readSidebarSnapshot(localScope)).toBeNull()
    expect($closedErrors.get()).toEqual([])
  })
})

describe('sidebar snapshot write deduplication', () => {
  it.each([false, true])('repairs a failed index write before eviction (reload: %s)', reload => {
    const originalSetItem = window.localStorage.setItem
    const rows = [row('a')]

    window.localStorage.setItem = function mockedSetItem(key: string, value: string) {
      if (key === `${SIDEBAR_SNAPSHOT_KEY_PREFIX}.index`) {
        throw new DOMException('Quota exceeded', 'QuotaExceededError')
      }

      return originalSetItem.call(this, key, value)
    }

    try {
      saveSidebarSnapshot(localScope, rows)
    } finally {
      window.localStorage.setItem = originalSetItem
    }

    expect(readSidebarSnapshot(localScope)).toHaveLength(1)

    if (reload) {
      _resetSidebarSnapshotForTests()
      expect(hydrateSidebarSnapshot(localScope)).toBe(1)
    }

    saveSidebarSnapshot(localScope, rows)

    for (let i = 0; i < SIDEBAR_SNAPSHOT_MAX_SCOPES; i += 1) {
      saveSidebarSnapshot(sidebarSnapshotScopeKey('local', `other-${i}`), rows)
    }

    expect(readSidebarSnapshot(localScope)).toBeNull()
  })

  it('skips rewriting localStorage and the scope index when rows are unchanged', () => {
    const writes: string[] = []
    const unsubscribe = onPersistenceEvent(event => {
      if (event.op === 'write') {
        writes.push(event.key)
      }
    })

    try {
      const initial = [row('a', { last_active: 2_000, title: 'Alpha' }), row('b', { last_active: 1_000, title: 'Beta' })]

      markSidebarSnapshotLive(localScope, initial)
      expect(writes).toEqual([localScope, `${SIDEBAR_SNAPSHOT_KEY_PREFIX}.index`])

      writes.length = 0
      // Periodic refresh returning identical rows (even in different input order) writes nothing.
      markSidebarSnapshotLive(localScope, [
        row('b', { last_active: 1_000, title: 'Beta' }),
        row('a', { last_active: 2_000, title: 'Alpha' })
      ])
      expect(writes).toEqual([])

      // Cold hydration seeds the dedup cache so an identical first live refresh also skips rewriting.
      _resetSidebarSnapshotForTests()
      setSessions([])
      expect(hydrateSidebarSnapshot(localScope)).toBe(2)
      writes.length = 0
      markSidebarSnapshotLive(localScope, initial)
      expect(writes).toEqual([])

      // A real metadata change persists again.
      markSidebarSnapshotLive(localScope, [
        row('a', { last_active: 3_000, title: 'Alpha updated' }),
        row('b', { last_active: 1_000, title: 'Beta' })
      ])
      expect(writes).toEqual([localScope, `${SIDEBAR_SNAPSHOT_KEY_PREFIX}.index`])

      // A cross-window storage event clears the scope's dedup entry so the next save writes.
      writes.length = 0
      window.dispatchEvent(new StorageEvent('storage', { key: localScope, newValue: null }))
      saveSidebarSnapshot(localScope, [
        row('a', { last_active: 3_000, title: 'Alpha updated' }),
        row('b', { last_active: 1_000, title: 'Beta' })
      ])
      expect(writes).toEqual([localScope, `${SIDEBAR_SNAPSHOT_KEY_PREFIX}.index`])
    } finally {
      unsubscribe()
    }
  })

  it('keeps a scope that is in use but unchanged ahead of scopes used less recently', () => {
    vi.useFakeTimers()

    try {
      const others = Array.from({ length: SIDEBAR_SNAPSHOT_MAX_SCOPES }, (_, index) =>
        sidebarSnapshotScopeKey('local', `other-${index}`)
      )
      const rows = [row('a', { last_active: 2_000, title: 'Alpha' })]

      vi.setSystemTime(1_000)
      saveSidebarSnapshot(localScope, rows)

      for (const [index, scope] of others.entries()) {
        // The open scope refreshes with the same rows, then another scope is saved.
        vi.setSystemTime(2_000 + index * 10)
        saveSidebarSnapshot(localScope, rows)
        vi.setSystemTime(2_005 + index * 10)
        saveSidebarSnapshot(scope, [row(`x${index}`, { last_active: 1_000, title: `X${index}` })])
      }

      expect(readSidebarSnapshot(localScope)?.map(session => session.id)).toEqual(['a'])
      expect(readSidebarSnapshot(others[0])).toBeNull()
    } finally {
      vi.useRealTimers()
    }
  })

  it('retries saving identical rows after a failed localStorage write', () => {
    const originalSetItem = window.localStorage.setItem
    let failOnce = true

    window.localStorage.setItem = function mockedSetItem(key: string, value: string) {
      if (failOnce && key === localScope) {
        failOnce = false
        throw new DOMException('Quota exceeded', 'QuotaExceededError')
      }

      return originalSetItem.call(this, key, value)
    }

    try {
      const rows = [row('a', { last_active: 2_000, title: 'Alpha' })]

      saveSidebarSnapshot(localScope, rows)
      expect(readKey(localScope)).toBeNull()

      // Next refresh with identical rows must retry and succeed once storage is writable again.
      saveSidebarSnapshot(localScope, rows)
      expect(readSidebarSnapshot(localScope)?.map(session => session.id)).toEqual(['a'])
    } finally {
      window.localStorage.setItem = originalSetItem
    }
  })

  it('evicts the oldest cached scope and retries when saving a new scope hits storage quota', () => {
    const scopes = Array.from({ length: SIDEBAR_SNAPSHOT_MAX_SCOPES + 1 }, (_, i) =>
      sidebarSnapshotScopeKey('local', `p-${i}`)
    )
    const nowSpy = vi.spyOn(Date, 'now')
    const originalSetItem = window.localStorage.setItem
    const originalRemoveItem = window.localStorage.removeItem

    try {
      // Fill storage up to the cap with 8 scopes.
      for (let i = 0; i < SIDEBAR_SNAPSHOT_MAX_SCOPES; i += 1) {
        nowSpy.mockReturnValue(1_000 + i * 100)
        saveSidebarSnapshot(scopes[i]!, [row(`r-${i}`)])
      }

      // Simulate full storage: writing the 9th scope throws until at least one older scope is evicted.
      let freed = false

      window.localStorage.removeItem = function mockedRemoveItem(key: string) {
        if (key === scopes[0]) {
          freed = true
        }

        return originalRemoveItem.call(this, key)
      }
      window.localStorage.setItem = function mockedSetItem(key: string, value: string) {
        if (key === scopes[SIDEBAR_SNAPSHOT_MAX_SCOPES] && !freed) {
          throw new DOMException('Quota exceeded', 'QuotaExceededError')
        }

        return originalSetItem.call(this, key, value)
      }

      nowSpy.mockReturnValue(9_000)
      saveSidebarSnapshot(scopes[SIDEBAR_SNAPSHOT_MAX_SCOPES]!, [row('r-new')])

      expect(readKey(scopes[0]!)).toBeNull()
      expect(readSidebarSnapshot(scopes[SIDEBAR_SNAPSHOT_MAX_SCOPES]!)?.map(session => session.id)).toEqual(['r-new'])
    } finally {
      nowSpy.mockRestore()
      window.localStorage.setItem = originalSetItem
      window.localStorage.removeItem = originalRemoveItem
    }
  })

  it('repairs an identical refresh after another window drops the scope from the index', () => {
    const nowSpy = vi.spyOn(Date, 'now')
    const indexKey = `${SIDEBAR_SNAPSHOT_KEY_PREFIX}.index`
    const rows = [row('a')]
    const otherScopes = Array.from({ length: SIDEBAR_SNAPSHOT_MAX_SCOPES - 1 }, (_, index) =>
      sidebarSnapshotScopeKey('local', `other-${index}`)
    )

    try {
      nowSpy.mockReturnValue(1_000)
      saveSidebarSnapshot(localScope, rows)

      // A second window saved its own scopes from a stale index and replaced the
      // shared index without localScope. Its page write landed, so this window's
      // page key never changes — only the index does.
      for (const [index, scope] of otherScopes.entries()) {
        nowSpy.mockReturnValue(2_000 + index)
        writeKey(scope, JSON.stringify({ v: 1, savedAt: 2_000 + index, rows: [row(`other-${index}`)] }))
      }
      writeKey(
        indexKey,
        JSON.stringify(otherScopes.map((scope, index) => ({ key: scope, at: 2_000 + index })))
      )
      for (const scope of [...otherScopes, indexKey]) {
        window.dispatchEvent(new StorageEvent('storage', { key: scope }))
      }

      const writes: string[] = []
      const unsubscribe = onPersistenceEvent(event => {
        if (event.op === 'write') {
          writes.push(event.key)
        }
      })

      try {
        nowSpy.mockReturnValue(1_500)
        // Identical rows must still rewrite the page and its index entry, because
        // the page is no longer reachable from eviction.
        saveSidebarSnapshot(localScope, rows)
      } finally {
        unsubscribe()
      }

      expect(writes).toEqual([localScope, indexKey])
      expect(JSON.parse(readKey(indexKey)!).map((entry: { key: string }) => entry.key)).toContain(localScope)

      // Filling the index from here must evict the restored entry, not leave a ninth page behind.
      for (let i = 0; i < SIDEBAR_SNAPSHOT_MAX_SCOPES; i += 1) {
        nowSpy.mockReturnValue(3_000 + i)
        saveSidebarSnapshot(sidebarSnapshotScopeKey('local', `fresh-${i}`), rows)
      }

      const storedKeys: string[] = []

      for (let i = 0; i < window.localStorage.length; i += 1) {
        const key = window.localStorage.key(i)

        if (key?.startsWith(`${SIDEBAR_SNAPSHOT_KEY_PREFIX}.`) && key !== indexKey) {
          storedKeys.push(key)
        }
      }

      expect(readSidebarSnapshot(localScope)).toBeNull()
      expect(storedKeys).toHaveLength(SIDEBAR_SNAPSHOT_MAX_SCOPES)
      expect(JSON.parse(readKey(indexKey)!)).toHaveLength(SIDEBAR_SNAPSHOT_MAX_SCOPES)
    } finally {
      nowSpy.mockRestore()
    }
  })
})

it('saves an unsent chat with the list while its tab is open', () => {
  const saved = () => readSidebarSnapshot(localScope)!.map(session => session.id)

  setUnlistedSessionOwnerRows([row('draft', { last_active: 2_000, message_count: 0, title: null, tool_call_count: 0 })])
  $sessionTiles.set([{ dir: 'center', storedSessionId: 'draft' }])

  try {
    markSidebarSnapshotLive(localScope, [row('listed')])
    expect(saved()).toEqual(['draft', 'listed'])

    $sessionTiles.set([])
    markSidebarSnapshotLive(localScope, [row('listed')])
    expect(saved()).toEqual(['listed'])
  } finally {
    $sessionTiles.set([])
    setUnlistedSessionOwnerRows([])
  }
})

it('an unsent chat stays open while another agent is on screen', () => {
  const draft = row('draft', { message_count: 0, title: null, tool_call_count: 0 })
  const profile = $activeGatewayProfile.get()

  // Classic keeps a strip per agent; the redesign's stays on screen.
  $shellChoice.set(false)
  saveTiles([{ dir: 'center', storedSessionId: 'draft' }])

  try {
    $activeGatewayProfile.set('another-agent')
    expect($sessionTiles.get()).toEqual([])
    expect(isOpenDraftRow(draft)).toBe(true)
    expect(isOpenDraftRow({ ...draft, message_count: 1 })).toBe(false)
  } finally {
    $activeGatewayProfile.set(profile)
    saveTiles([])
    $shellChoice.set(null)
  }

  expect(isOpenDraftRow(draft)).toBe(false)
})

it('does not save an unsent chat that nothing has open any more', () => {
  const unsent = { message_count: 0, title: null, tool_call_count: 0 }
  setRememberedSessionId('reopened', $activeGatewayProfile.get())

  try {
    markSidebarSnapshotLive(localScope, [row('closed', unsent), row('reopened', unsent), row('listed')])
    expect(readSidebarSnapshot(localScope)!.map(session => session.id)).toEqual(['reopened', 'listed'])
  } finally {
    setRememberedSessionId(null, $activeGatewayProfile.get())
  }
})
