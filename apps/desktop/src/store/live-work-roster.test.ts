import { afterEach, describe, expect, it, vi } from 'vitest'

import {
  $backgroundRunningSessionIds,
  $backgroundStatusBySession,
  dismissBackgroundProcess,
  reconcileBackgroundProcesses
} from './composer-status'
import {
  $liveWorkRoster,
  $liveWorkRosterRoutes,
  noteEventFed,
  setLiveWorkRosterRoutes,
  setLiveWorkRosterSource
} from './live-work-roster'
import { $delegatingSessionIds } from './session-dot-state'
import { $sessionSubagentSummaryById } from './session-subagent-summary'
import { $subagentsBySession, type SubagentProgress } from './subagents'

const child = (status: SubagentProgress['status'], updatedAt: number) =>
  ({ id: 'c1', index: 0, status, updatedAt }) as unknown as SubagentProgress

afterEach(() => {
  vi.clearAllTimers()
  vi.useRealTimers()
  $liveWorkRoster.set({})
  $liveWorkRosterRoutes.set({})
  $subagentsBySession.set({})
  $backgroundStatusBySession.set({})
})

describe('backend roster feeds rows no mounted tile speaks for', () => {
  it('lights a conversation the roster reports with running children', () => {
    setLiveWorkRosterSource('ambient', [{ session_id: 'off-screen', subagents: 2, background: 0 }])

    expect($delegatingSessionIds.get()).toContain('off-screen')
  })

  it('keeps an event-fed entry newer than the roster read authoritative', () => {
    setLiveWorkRosterSource('ambient', [{ session_id: 'open-pane', subagents: 1, background: 0 }], 1_000)
    $subagentsBySession.set({ 'open-pane': [child('completed', 2_000)] })

    expect($delegatingSessionIds.get()).not.toContain('open-pane')
  })

  it('never lets retained child history hide work a newer roster read saw', () => {
    $subagentsBySession.set({ 'old-pane': [child('completed', 1_000)] })
    setLiveWorkRosterSource('ambient', [{ session_id: 'old-pane', subagents: 1, background: 0 }], 2_000)

    expect($delegatingSessionIds.get()).toContain('old-pane')
  })

  it('never lets a retained background list hide a process a newer roster read saw', () => {
    $backgroundStatusBySession.set({ 'old-pane': [{ id: 'p1', state: 'done', title: 'sleep', type: 'background' }] })
    setLiveWorkRosterSource('ambient', [{ session_id: 'old-pane', subagents: 0, background: 1 }])

    expect($backgroundRunningSessionIds.get()).toContain('old-pane')
  })

  it('a newer read from the source covering a row ends a running entry its hidden pane stopped updating', () => {
    vi.useFakeTimers()
    vi.setSystemTime(1_000)
    reconcileBackgroundProcesses('pane', [{ command: 'sleep', session_id: 'p1', status: 'running' }])
    $subagentsBySession.set({ pane: [child('running', 1_000)] })
    expect($backgroundRunningSessionIds.get()).toContain('pane')
    expect($delegatingSessionIds.get()).toContain('pane')

    setLiveWorkRosterSource('ambient', [], 2_000, ['pane'])

    expect($backgroundRunningSessionIds.get()).not.toContain('pane')
    expect($delegatingSessionIds.get()).not.toContain('pane')
  })

  it('a read from a source that does not cover the row never ends its running entry', () => {
    vi.useFakeTimers()
    vi.setSystemTime(1_000)
    reconcileBackgroundProcesses('pane', [{ command: 'sleep', session_id: 'p1', status: 'running' }])

    setLiveWorkRosterSource('other-profile', [], 2_000, ['someone-else'])

    expect($backgroundRunningSessionIds.get()).toContain('pane')
  })

  it('never stamps a local dismissal as a fresher backend snapshot than the roster read', () => {
    vi.useFakeTimers()
    vi.setSystemTime(1_000)
    reconcileBackgroundProcesses('pane', [
      { command: 'a', exit_code: 0, session_id: 'p1', status: 'exited' },
      { command: 'b', exit_code: 0, session_id: 'p2', status: 'exited' }
    ])
    setLiveWorkRosterSource('ambient', [{ session_id: 'pane', subagents: 0, background: 1 }], 2_000)

    vi.setSystemTime(3_000)
    dismissBackgroundProcess('pane', 'p1')

    expect($backgroundStatusBySession.get().pane?.map(item => item.id)).toEqual(['p2'])
    expect($backgroundRunningSessionIds.get()).toContain('pane')
  })

  it('never leaks another source label or count while the owning source is pending or failed', () => {
    setLiveWorkRosterRoutes({ 'source-a': ['shared'], 'source-b': ['other-b'] })
    setLiveWorkRosterSource(
      'source-b',
      [
        {
          background: 1,
          session_id: 'shared',
          subagents: 1,
          tasks: [{ goal: 'Secret B task', started_at: 10, status: 'running', subagent_id: 'b1' }]
        }
      ],
      1_000,
      ['other-b']
    )

    expect($sessionSubagentSummaryById.get().shared).toBeUndefined()
    expect($delegatingSessionIds.get()).not.toContain('shared')
    expect($backgroundRunningSessionIds.get()).not.toContain('shared')
  })

  it('ignores stale reply covers from a former owner after a row moves to a new route', () => {
    setLiveWorkRosterRoutes({ 'source-a': ['moved'], 'source-b': ['still-b'] })
    // Late reply from B still carries its pre-reassignment covers list containing 'moved'.
    setLiveWorkRosterSource(
      'source-b',
      [
        {
          background: 1,
          session_id: 'moved',
          subagents: 1,
          tasks: [{ goal: 'Old B label', started_at: 10, status: 'running', subagent_id: 'b1' }]
        }
      ],
      1_000,
      ['moved', 'still-b']
    )

    expect($sessionSubagentSummaryById.get().moved).toBeUndefined()
    expect($delegatingSessionIds.get()).not.toContain('moved')
    expect($backgroundRunningSessionIds.get()).not.toContain('moved')
  })

  it('keeps an idle owning source idle for both subagents and background even if another source reports a colliding id', () => {
    setLiveWorkRosterRoutes({ 'source-a': ['shared'], 'source-b': ['other-b'] })
    setLiveWorkRosterSource('source-a', [], 1_000, ['shared'])
    setLiveWorkRosterSource(
      'source-b',
      [
        {
          background: 1,
          session_id: 'shared',
          subagents: 2,
          tasks: [{ goal: 'Foreign B label', started_at: 10, status: 'running', subagent_id: 'b1' }]
        }
      ],
      1_000,
      ['other-b']
    )

    expect($sessionSubagentSummaryById.get().shared).toBeUndefined()
    expect($delegatingSessionIds.get()).not.toContain('shared')
    expect($backgroundRunningSessionIds.get()).not.toContain('shared')
  })

  it('withholds both task labels and counts whenever multiple current routes claim the same stored id', () => {
    setLiveWorkRosterRoutes({ 'source-a': ['dup'], 'source-b': ['dup'] })
    // Source A is still pending (or idle); only source B replied.
    setLiveWorkRosterSource(
      'source-b',
      [
        {
          background: 1,
          session_id: 'dup',
          subagents: 1,
          tasks: [{ goal: 'Ambiguous label', started_at: 10, status: 'running', subagent_id: 'b1' }]
        }
      ],
      1_000,
      ['dup']
    )

    expect($sessionSubagentSummaryById.get().dup).toBeUndefined()
    expect($delegatingSessionIds.get()).not.toContain('dup')
    expect($backgroundRunningSessionIds.get()).not.toContain('dup')
  })

  it('ignores a late empty idle reply from a former owner after a row moves to a new route', () => {
    vi.useFakeTimers()
    vi.setSystemTime(1_000)
    reconcileBackgroundProcesses('reassigned', [{ command: 'sleep', session_id: 'p1', status: 'running' }])
    $subagentsBySession.set({ reassigned: [child('running', 1_000)] })
    setLiveWorkRosterRoutes({ 'source-a': ['reassigned'], 'source-b': ['other-b'] })

    // Former owner B delivers a late empty reply with its pre-reassignment covers containing 'reassigned'.
    setLiveWorkRosterSource('source-b', [], 2_000, ['reassigned', 'other-b'])

    expect($backgroundRunningSessionIds.get()).toContain('reassigned')
    expect($delegatingSessionIds.get()).toContain('reassigned')
    expect($sessionSubagentSummaryById.get().reassigned?.activeCount).toBe(1)
  })

  it('hydrates owned rows with tasks in multi-source setups while keeping unowned rows count-only', () => {
    setLiveWorkRosterRoutes({ 'primary:default': ['owned-a'], 'remote::bot2': ['owned-b'] })
    setLiveWorkRosterSource(
      'primary:default',
      [
        {
          background: 1,
          session_id: 'owned-a',
          subagents: 1,
          tasks: [{ goal: 'Primary task', started_at: 10, status: 'running', subagent_id: 'p1' }]
        },
        {
          background: 0,
          session_id: 'unowned-row',
          subagents: 2,
          tasks: [{ goal: 'Unowned task', started_at: 20, status: 'running', subagent_id: 'u1' }]
        }
      ],
      1_000,
      ['owned-a']
    )

    expect($sessionSubagentSummaryById.get()['owned-a']).toEqual({
      activeCount: 1,
      tasks: [{ goal: 'Primary task', id: 'p1', startedAt: 10_000, status: 'running' }]
    })
    expect($backgroundRunningSessionIds.get()).toContain('owned-a')
    expect($sessionSubagentSummaryById.get()['unowned-row']).toEqual({ activeCount: 2, tasks: [] })
  })

  it('skips mutating $liveWorkRoster on unchanged idle polls, but still advances watermark after event-fed work', () => {
    vi.useFakeTimers()
    vi.setSystemTime(1_000)
    setLiveWorkRosterSource('primary', [], 1_000, ['s1', 's2'])

    const mutations = vi.fn()
    const off = $liveWorkRoster.listen(mutations)

    try {
      // 6 identical idle 10s polls: 0 store mutations (was 6).
      for (let i = 1; i <= 6; i += 1) {
        setLiveWorkRosterSource('primary', [], 1_000 + i * 10_000, ['s1', 's2'])
      }

      expect(mutations).toHaveBeenCalledTimes(0)

      // Event-fed work arrives at t = 75_000 -> next empty roster at t = 80_000 must advance `at` to prove idle.
      vi.setSystemTime(75_000)
      reconcileBackgroundProcesses('s1', [{ command: 'sleep 10', session_id: 'bg-stale', status: 'running' }])
      expect($backgroundRunningSessionIds.get()).toContain('s1')

      setLiveWorkRosterSource('primary', [], 80_000, ['s1', 's2'])
      expect(mutations).toHaveBeenCalledTimes(1)
      expect($backgroundRunningSessionIds.get()).not.toContain('s1')

      // Subsequent unchanged idle polls skip again.
      setLiveWorkRosterSource('primary', [], 90_000, ['s1', 's2'])
      expect(mutations).toHaveBeenCalledTimes(1)
    } finally {
      off()
    }
  })

  it('keeps noteEventFed pure so reading projections never forces a later idle roster write', () => {
    setLiveWorkRosterSource('primary', [], 1_000, ['s1'])

    const mutations = vi.fn()
    const off = $liveWorkRoster.listen(mutations)

    try {
      const localMap = new Map<string, number>()
      noteEventFed(localMap, ['s1'], 5_000)
      expect(localMap.get('s1')).toBe(5_000)

      // No store write happened, so an unchanged idle poll must still be skipped.
      setLiveWorkRosterSource('primary', [], 10_000, ['s1'])
      expect(mutations).toHaveBeenCalledTimes(0)
    } finally {
      off()
    }
  })

  it('publishes identical active snapshots so missing-detail consumers can retry after transient failures', () => {
    setLiveWorkRosterSource('primary', [{ background: 1, session_id: 's1', subagents: 0 }], 1_000, ['s1'])

    const mutations = vi.fn()
    const off = $liveWorkRoster.listen(mutations)

    try {
      setLiveWorkRosterSource('primary', [{ background: 1, session_id: 's1', subagents: 0 }], 11_000, ['s1'])
      setLiveWorkRosterSource('primary', [{ background: 1, session_id: 's1', subagents: 0 }], 21_000, ['s1'])

      expect(mutations).toHaveBeenCalledTimes(2)
      expect($liveWorkRoster.get().primary?.at).toBe(21_000)
    } finally {
      off()
    }
  })
})
