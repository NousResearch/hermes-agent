// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { durableStatusTarget } from '@/app/chat/composer/status-stack/durable-status'
import type { ClientSessionState } from '@/app/types'

import {
  $backgroundRunningSessionIds,
  $backgroundSettledAtByRuntime,
  $backgroundStatusBySession,
  type ComposerStatusItem,
  dismissBackgroundProcess,
  reconcileBackgroundProcesses,
  resetSessionBackground
} from './composer-status'
import {
  $durableStatusItemsByStoredSession,
  mergeStatusItems,
  resetDurableStatusCache
} from './composer-status-durable'
import {
  $liveWorkRoster,
  $liveWorkRosterRoutes,
  setLiveWorkRosterRoutes,
  setLiveWorkRosterSource
} from './live-work-roster'
import { $portalProjectSessions } from './portal-projects'
import { $sessions, _resetSessionOwnerHintsForTests, setSessionOwnerHint } from './session'
import { deleteRuntimeSessionOwner, recordRuntimeSessionEventScope } from './session-runtime-owners'
import { $sessionStates, clearAllSessionStates, dropSessionState } from './session-states'

const running = (id: string, title = `task ${id}`): ComposerStatusItem => ({
  id,
  state: 'running',
  title,
  type: 'background'
})

const boundState = (storedSessionId: string): ClientSessionState =>
  ({ messages: [], storedSessionId }) as unknown as ClientSessionState

const durableRows = (storedId = 'stored-a') => $durableStatusItemsByStoredSession.get()[storedId] ?? []

beforeEach(() => {
  vi.useFakeTimers({ now: 1_000 })
  resetDurableStatusCache()
  $backgroundStatusBySession.set({})
  $backgroundSettledAtByRuntime.set({})
  $sessionStates.set({})
  $sessions.set([])
  $portalProjectSessions.set({})
  $liveWorkRoster.set({})
  $liveWorkRosterRoutes.set({})
})

afterEach(() => {
  _resetSessionOwnerHintsForTests({ storage: true })
  resetDurableStatusCache()
  $backgroundStatusBySession.set({})
  $backgroundSettledAtByRuntime.set({})
  $sessionStates.set({})
  $sessions.set([])
  $portalProjectSessions.set({})
  $liveWorkRoster.set({})
  $liveWorkRosterRoutes.set({})
  vi.clearAllTimers()
  vi.useRealTimers()
})

describe('$durableStatusItemsByStoredSession', () => {
  it('projects roster background counts at 0ms before any runtime binds', () => {
    setLiveWorkRosterSource('ambient', [{ background: 2, session_id: 'stored-a', subagents: 0 }], 1_000, ['stored-a'])

    const rows = durableRows()

    expect(rows.map(row => row.id)).toEqual(['roster-bg:stored-a:0', 'roster-bg:stored-a:1'])
    expect(rows[0]).toMatchObject({ placeholder: true, state: 'running', type: 'background' })
  })

  it('holds a running row across a runtime rebind until a live snapshot settles', () => {
    $sessionStates.set({ 'rt-old': boundState('stored-a') })
    $backgroundStatusBySession.set({ 'rt-old': [running('p1')] })

    expect(durableRows().map(row => row.id)).toEqual(['p1'])

    // Resume rebinds to a fresh runtime id and the old event feed is gone.
    $sessionStates.set({ 'rt-new': boundState('stored-a') })
    $backgroundStatusBySession.set({})

    expect(durableRows().map(row => row.id)).toEqual(['p1'])

    // The new runtime's process.list reports no running process.
    vi.setSystemTime(2_000)
    $backgroundSettledAtByRuntime.set({ 'rt-new': 2_000 })

    expect(durableRows()).toEqual([])
  })

  it.each(['exited', 'absent'])('retires a retained runtime row when its replacement reports it %s', status => {
    $sessions.set([
      { id: 'stored-a', connection_id: 'local', profile: 'default' } as ReturnType<typeof $sessions.get>[number]
    ])
    $sessionStates.set({ old: boundState('stored-a'), other: boundState('stored-b') })
    const job = { command: 'watch checks', session_id: 'watch', status: 'running' }
    reconcileBackgroundProcesses('old', [job])
    reconcileBackgroundProcesses('other', [{ ...job, session_id: 'other-job' }])
    $sessionStates.set({ ...$sessionStates.get(), current: boundState('stored-a') })
    expect(durableRows().map(row => row.id)).toEqual(['watch'])
    reconcileBackgroundProcesses('current', [], 0)
    expect(durableRows().map(row => row.id)).toEqual(['watch'])

    reconcileBackgroundProcesses('current', status === 'absent' ? [] : [{ ...job, status, exit_code: 0 }])
    vi.advanceTimersByTime(15_000)
    expect(durableRows()).toEqual([])
    expect($backgroundRunningSessionIds.get()).toEqual(['stored-b'])
    expect(durableRows('stored-b').map(row => row.id)).toEqual(['other-job'])
  })

  it.each(['recent', 'legacy', 'legacy routed', 'project'])(
    'retires only finished ancestor jobs after compression (%s)',
    source => {
      const rows = [
        {
          id: 'tip',
          _lineage_root_id: 'root',
          _lineage_ids: ['root', 'middle', 'tip'],
          connection_id: source.startsWith('legacy') ? undefined : 'local',
          profile: 'default'
        } as ReturnType<typeof $sessions.get>[number]
      ]
      if (source === 'project') {
        $portalProjectSessions.set({ project: { sessions: rows } as never })
      } else {
        $sessions.set(rows)
      }
      if (source === 'legacy routed' || source === 'project') {
        setSessionOwnerHint('tip', { connectionId: 'local', profile: 'default' })
        setSessionOwnerHint('middle', { connectionId: 'local', profile: 'default' })
      }
      $sessionStates.set({ old: boundState('middle'), current: boundState('tip') })
      const job = { command: 'build', session_id: 'build', status: 'running' }
      const live = { ...job, session_id: 'serve' }
      reconcileBackgroundProcesses('old', [job, live])
      reconcileBackgroundProcesses('current', [live])
      expect(durableRows('tip').map(row => row.id)).toEqual(['serve'])
      reconcileBackgroundProcesses('old', [])
      expect(durableRows('tip').map(row => row.id)).toEqual(['serve'])
      reconcileBackgroundProcesses('current', [])
      expect(durableRows('root')).toEqual([])
    }
  )

  it('matches a resumed route before its first event without clearing a different owner', () => {
    const route = { connectionId: 'remote', profile: 'work' }
    $sessionStates.set({ old: boundState('stored-a'), current: boundState('stored-a') })
    recordRuntimeSessionEventScope({ ...route, session_id: 'old' })
    try {
      setSessionOwnerHint('stored-a', route)
      reconcileBackgroundProcesses('old', [{ session_id: 'p1', status: 'running' }])
      recordRuntimeSessionEventScope({ ...route, connectionId: 'other', session_id: 'current' })
      reconcileBackgroundProcesses('current', [])
      expect(durableRows().map(row => row.id)).toEqual(['p1'])
      deleteRuntimeSessionOwner('current')
      setLiveWorkRosterRoutes({ a: ['stored-a'], b: ['stored-a'] })
      reconcileBackgroundProcesses('current', [])
      expect($backgroundStatusBySession.get().old).toHaveLength(1)
      setLiveWorkRosterRoutes({})
      reconcileBackgroundProcesses('current', [])
      expect(durableRows()).toEqual([])
    } finally {
      deleteRuntimeSessionOwner('current')
      deleteRuntimeSessionOwner('old')
      _resetSessionOwnerHintsForTests({ storage: true })
    }
  })

  it('never doubles a count once live rows arrive or the bound runtime settles', () => {
    setLiveWorkRosterSource('ambient', [{ background: 2, session_id: 'stored-a', subagents: 0 }], 1_000, ['stored-a'])

    const placeholders = durableRows()
    expect(placeholders).toHaveLength(2)
    expect(mergeStatusItems([], placeholders, { runtimeReconciled: true, storedBound: true })).toEqual([])

    $sessionStates.set({ rt: boundState('stored-a') })
    $backgroundStatusBySession.set({ rt: [running('p1')] })

    const live = durableRows()
    expect(live.map(row => row.id)).toEqual(['p1'])
    const merged = mergeStatusItems([running('p1')], live)
    expect(merged.map(row => row.id)).toEqual(['p1'])
  })

  it('adds a placeholder only for the roster count not covered by live rows', () => {
    $sessionStates.set({ rt: boundState('stored-a') })
    reconcileBackgroundProcesses('rt', [{ command: 'task p1', session_id: 'p1', status: 'running' }])

    // A roster read NEWER than the live event says two processes exist.
    vi.setSystemTime(2_000)
    setLiveWorkRosterSource('ambient', [{ background: 2, session_id: 'stored-a', subagents: 0 }], 2_000, ['stored-a'])

    const rows = durableRows()
    expect(rows.map(row => row.id).sort()).toEqual(['p1', 'roster-bg:stored-a:0'])

    // Runtime rows are authoritative for background rows: the placeholder
    // disappears instead of adding a second row to the live count.
    expect(mergeStatusItems([running('p1')], rows).map(row => row.id)).toEqual(['p1'])
  })

  it('withholds rows when current routes claim the id for two sources', () => {
    setLiveWorkRosterRoutes({ source_a: ['shared'], source_b: ['shared'] })
    setLiveWorkRosterSource('source-a', [{ background: 2, session_id: 'shared', subagents: 0 }], 1_000, ['shared'])
    setLiveWorkRosterSource('source-b', [{ background: 0, session_id: 'shared', subagents: 0 }], 1_000, ['shared'])
    $sessionStates.set({ rt: boundState('shared') })
    $backgroundStatusBySession.set({ rt: [running('p1')] })

    expect($durableStatusItemsByStoredSession.get().shared).toBeUndefined()
  })

  it('drops a held row when a route-covering roster read reports idle', () => {
    $sessionStates.set({ rt: boundState('stored-a') })
    reconcileBackgroundProcesses('rt', [{ command: 'task p1', session_id: 'p1', status: 'running' }])
    expect(durableRows()).toHaveLength(1)

    vi.setSystemTime(2_000)
    setLiveWorkRosterSource('ambient', [], 2_000, ['stored-a'])

    expect(durableRows()).toEqual([])
  })

  it('drops a held row immediately on a running-row dismissal', () => {
    $sessionStates.set({ rt: boundState('stored-a') })
    $backgroundStatusBySession.set({ rt: [running('p1')] })
    expect(durableRows()).toHaveLength(1)

    dismissBackgroundProcess('rt', 'p1')

    expect(durableRows()).toEqual([])
  })

  it('drops a held row immediately on rewind/background reset', () => {
    $sessionStates.set({ rt: boundState('stored-a') })
    $backgroundStatusBySession.set({ rt: [running('p1')] })
    expect(durableRows()).toHaveLength(1)

    resetSessionBackground('rt')

    expect(durableRows()).toEqual([])
  })

  it('releases a hold when the settled stamp EQUALS its heard-at', () => {
    $sessionStates.set({ rt: boundState('stored-a') })
    reconcileBackgroundProcesses('rt', [{ command: 'task p-equal', session_id: 'p-equal', status: 'running' }])
    expect(durableRows()).toHaveLength(1)

    $backgroundStatusBySession.set({})
    $backgroundSettledAtByRuntime.set({ rt: Date.now() })

    expect(durableRows()).toEqual([])
  })

  it('preserves a rebind hold when only the runtime state is dropped', () => {
    $sessionStates.set({ rt: boundState('stored-a') })
    $backgroundStatusBySession.set({ rt: [running('p1')] })
    expect(durableRows()).toHaveLength(1)

    dropSessionState('rt')

    expect(durableRows().map(item => item.id)).toEqual(['p1'])

    clearAllSessionStates()

    expect(durableRows()).toEqual([])
  })

  it('resets holds and settled stamps when every session state is cleared', () => {
    $sessionStates.set({ rt: boundState('stored-a') })
    $backgroundStatusBySession.set({ rt: [running('p1')] })
    expect(durableRows()).toHaveLength(1)

    clearAllSessionStates()

    expect($durableStatusItemsByStoredSession.get()['stored-a']).toBeUndefined()
    expect($backgroundSettledAtByRuntime.get()).toEqual({})
  })

  it('expires a hold after the bounded TTL via the single expiry timer', () => {
    $sessionStates.set({ rt: boundState('stored-a') })
    $backgroundStatusBySession.set({ rt: [running('p1')] })
    expect(durableRows()).toHaveLength(1)

    $backgroundStatusBySession.set({})
    vi.advanceTimersByTime(61_000)

    expect(durableRows()).toEqual([])
  })

  it('expires an evicted runtime hold after five minutes with zero other store writes', () => {
    $sessionStates.set({ rt: boundState('stored-a') })
    $backgroundStatusBySession.set({ rt: [running('p1')] })
    expect(durableRows()).toHaveLength(1)

    // Eviction drops the runtime binding; the rebind hold must outlive it.
    dropSessionState('rt')
    $backgroundStatusBySession.set({})
    expect(durableRows()).toHaveLength(1)

    // Only the expiry timer may touch a store from here on.
    vi.advanceTimersByTime(5 * 60_000)

    expect($durableStatusItemsByStoredSession.get()).toEqual({})
  })

  it('records a hold for a running row that appears before its runtime binds', () => {
    $backgroundStatusBySession.set({ rt: [running('p1')] })
    $sessionStates.set({ rt: boundState('stored-a') })

    expect(durableRows().map(row => row.id)).toEqual(['p1'])
  })

  it('writes settled stamps only on a genuine running → settled transition', () => {
    const writes: Record<string, number>[] = []
    const unsubscribe = $backgroundSettledAtByRuntime.subscribe(value => writes.push(value))
    writes.length = 0

    for (let poll = 0; poll < 5; poll += 1) {
      reconcileBackgroundProcesses('rt-idle', [])
    }

    for (let runtime = 0; runtime < 200; runtime += 1) {
      reconcileBackgroundProcesses(`rt-${runtime}`, [])
    }

    expect(writes).toEqual([])
    expect($backgroundSettledAtByRuntime.get()).toEqual({})
    unsubscribe()
  })

  it('caps settled runtime keys at 64 after many real transitions', () => {
    for (let runtime = 0; runtime < 80; runtime += 1) {
      reconcileBackgroundProcesses(`rt-${runtime}`, [
        { command: 'task', session_id: `p-${runtime}`, status: 'running' }
      ])
      reconcileBackgroundProcesses(`rt-${runtime}`, [])
    }

    expect(Object.keys($backgroundSettledAtByRuntime.get()).length).toBeLessThanOrEqual(64)
  })

  it('does not republish when another chat streams or polls without changing this chat', () => {
    $sessionStates.set({ 'rt-a': boundState('stored-a'), 'rt-b': boundState('stored-b') })
    $backgroundStatusBySession.set({ 'rt-a': [running('p1')] })

    const slice = durableRows()
    let notifies = 0
    const off = $durableStatusItemsByStoredSession.listen(() => {
      notifies += 1
    })

    // A streaming delta republishes $sessionStates with the same bindings.
    $sessionStates.set({ ...$sessionStates.get(), 'rt-b': { ...boundState('stored-b'), busy: true } })
    // A poll rewrites the same rows as fresh objects.
    $backgroundStatusBySession.set({ 'rt-a': [running('p1')], 'rt-b': [] })

    off()
    expect(notifies).toBe(0)
    expect(durableRows()).toBe(slice)
  })
})

describe('durableStatusTarget', () => {
  it('treats the New Chat route as no chat at all', () => {
    expect(durableStatusTarget('primary', '/', 'previous-stored', 'runtime-previous')).toEqual({
      durableId: null,
      runtimeBelongsToRoute: false
    })
  })
})

describe('mergeStatusItems', () => {
  it('lets runtime rows win by id and preserves runtime identity when nothing changes', () => {
    const live = running('p1', 'live title')
    const stale = running('p1', 'durable title')
    const placeholder: ComposerStatusItem = {
      id: 'roster-bg:stored-a:0',
      placeholder: true,
      state: 'running',
      title: 'Background task',
      type: 'background'
    }

    const merged = mergeStatusItems([live], [stale, placeholder])

    expect(merged).toEqual([live])
    expect(mergeStatusItems([live], [stale])).toEqual([live])
  })
})
