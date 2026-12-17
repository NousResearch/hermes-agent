import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { createClientSessionState } from '@/lib/chat-runtime'
import type { SessionInfo } from '@/types/hermes'

import { gatewayRouteState } from './gateway'
import {
  $liveWorkRoster,
  $liveWorkRosterRoutes,
  setLiveWorkRosterRoutes,
  setLiveWorkRosterSource
} from './live-work-roster'
import { $sessions } from './session'
import { $sessionTiles, clearAllSessionStates, publishSessionState, recordSessionEventScope } from './session-states'
import { $sessionSubagentSummaryById } from './session-subagent-summary'
import { $subagentsBySession, type SubagentProgress } from './subagents'

const makeSubagent = (overrides: Partial<SubagentProgress> & { id: string }): SubagentProgress => ({
  filesRead: [],
  filesWritten: [],
  goal: `Task ${overrides.id}`,
  parentId: null,
  startedAt: 100,
  status: 'running',
  stream: [],
  taskCount: 2,
  taskIndex: 0,
  updatedAt: 200,
  ...overrides
})

describe('$sessionSubagentSummaryById', () => {
  beforeEach(() => {
    clearAllSessionStates()
    $sessionTiles.set([])
    $liveWorkRoster.set({})
    $liveWorkRosterRoutes.set({})
    $sessions.set([])
    $subagentsBySession.set({})
  })

  afterEach(() => {
    clearAllSessionStates()
    $sessionTiles.set([])
    $liveWorkRoster.set({})
    $liveWorkRosterRoutes.set({})
    $sessions.set([])
    $subagentsBySession.set({})
  })

  it('counts active subagents and scopes popover tasks to the active delegation', () => {
    publishSessionState('rt-1', { ...createClientSessionState('s-1'), busy: true })
    $subagentsBySession.set({
      'rt-1': [
        makeSubagent({
          delegationId: 'old',
          goal: 'Old batch',
          id: 'old-1',
          startedAt: 10,
          status: 'completed',
          taskIndex: 0
        }),
        makeSubagent({
          delegationId: 'cur',
          goal: 'Second task',
          id: 'b-task',
          startedAt: 120,
          status: 'running',
          taskIndex: 1
        }),
        makeSubagent({
          delegationId: 'cur',
          goal: 'First done',
          id: 'a-task',
          startedAt: 100,
          status: 'completed',
          taskIndex: 0
        }),
        makeSubagent({
          delegationId: 'cur',
          goal: 'Third task',
          id: 'c-task',
          startedAt: 130,
          status: 'queued',
          taskIndex: 2
        })
      ]
    })

    const summary = $sessionSubagentSummaryById.get()['s-1']

    expect(summary?.activeCount).toBe(2)
    expect(summary?.tasks.map(t => `${t.id}:${t.status}`)).toEqual([
      'a-task:completed',
      'b-task:running',
      'c-task:queued'
    ])
  })

  it('lists a live chat running children before siblings queued earlier than they started', () => {
    // A queued child's startedAt is its queue time; the windowed children that started
    // running later still head the popover, the same order the roster path draws.
    publishSessionState('rt-1', { ...createClientSessionState('s-1'), busy: true })
    $subagentsBySession.set({
      'rt-1': [
        makeSubagent({ delegationId: 'd', id: 'q-2', startedAt: 100, status: 'queued', taskIndex: 2 }),
        makeSubagent({ delegationId: 'd', id: 'q-3', startedAt: 100, status: 'queued', taskIndex: 3 }),
        makeSubagent({ delegationId: 'd', id: 'r-0', startedAt: 150, status: 'running', taskIndex: 0 }),
        makeSubagent({ delegationId: 'd', id: 'r-1', startedAt: 160, status: 'running', taskIndex: 1 })
      ]
    })

    expect($sessionSubagentSummaryById.get()['s-1']?.tasks.map(t => `${t.id}:${t.status}`)).toEqual([
      'r-0:running',
      'r-1:running',
      'q-2:queued',
      'q-3:queued'
    ])
  })

  it('falls back to the live-work roster when no live subagent stream has arrived yet', () => {
    $liveWorkRoster.set({
      local: {
        at: 500,
        covers: new Set(['s-remote']),
        sessions: { 's-remote': { background: 0, subagents: 3 } }
      }
    })

    const summary = $sessionSubagentSummaryById.get()['s-remote']

    expect(summary).toEqual({ activeCount: 3, tasks: [] })
  })

  it('clears stale local subagent state when a newer roster snapshot reports zero', () => {
    publishSessionState('rt-2', { ...createClientSessionState('s-2'), busy: false })
    $subagentsBySession.set({
      'rt-2': [makeSubagent({ id: 'stale-1', status: 'running', updatedAt: 100 })]
    })
    $liveWorkRoster.set({
      local: {
        at: 500,
        covers: new Set(['s-2']),
        sessions: {}
      }
    })

    expect($sessionSubagentSummaryById.get()['s-2']).toBeUndefined()
  })

  it('populates popover tasks from the live-work roster when no live subagent stream has arrived yet', () => {
    setLiveWorkRosterSource(
      'local',
      [
        {
          background: 0,
          session_id: 's-reloaded',
          subagents: 3,
          tasks: [
            { goal: 'Second task', started_at: null, status: 'queued', subagent_id: 't-late' },
            { goal: 'First task', started_at: 100, status: 'running', subagent_id: 't-early' },
            { goal: '', started_at: 300, status: 'running', subagent_id: 't-blank' }
          ]
        }
      ],
      500,
      ['s-reloaded']
    )

    const summary = $sessionSubagentSummaryById.get()['s-reloaded']

    expect(summary?.activeCount).toBe(3)
    expect(summary?.tasks.map(t => ({ goal: t.goal, id: t.id, status: t.status }))).toEqual([
      { goal: 'First task', id: 't-early', status: 'running' },
      { goal: 'Subagent', id: 't-blank', status: 'running' },
      { goal: 'Second task', id: 't-late', status: 'queued' }
    ])
  })

  it('prefers event-fed tasks over roster tasks while a live subagent stream is active', () => {
    publishSessionState('rt-live', { ...createClientSessionState('s-live'), busy: true })
    $subagentsBySession.set({
      'rt-live': [
        makeSubagent({
          delegationId: 'cur',
          goal: 'Already finished sibling',
          id: 'done-1',
          startedAt: 90,
          status: 'completed',
          taskIndex: 0,
          updatedAt: 250
        }),
        makeSubagent({
          delegationId: 'cur',
          goal: 'Still running child',
          id: 'live-2',
          startedAt: 100,
          status: 'running',
          taskIndex: 1,
          updatedAt: 250
        })
      ]
    })
    setLiveWorkRosterSource(
      'local',
      [
        {
          background: 0,
          session_id: 's-live',
          subagents: 1,
          tasks: [{ goal: 'Still running child', started_at: 100, status: 'running', subagent_id: 'live-2' }]
        }
      ],
      200,
      ['s-live']
    )

    const summary = $sessionSubagentSummaryById.get()['s-live']

    expect(summary?.activeCount).toBe(1)
    expect(summary?.tasks.map(t => `${t.id}:${t.status}`)).toEqual(['done-1:completed', 'live-2:running'])
  })

  it('replaces stale event-fed tasks when a newer owned task-bearing roster reports fewer or different live children', () => {
    publishSessionState('rt-stale', { ...createClientSessionState('s-stale'), busy: false })
    $subagentsBySession.set({
      'rt-stale': [
        makeSubagent({ goal: 'Finished child 1', id: 'old-1', startedAt: 10, status: 'running', updatedAt: 100 }),
        makeSubagent({ goal: 'Finished child 2', id: 'old-2', startedAt: 20, status: 'running', updatedAt: 100 })
      ]
    })
    setLiveWorkRosterSource(
      'local',
      [
        {
          background: 0,
          session_id: 's-stale',
          subagents: 1,
          tasks: [{ goal: 'Current live child', started_at: 300, status: 'running', subagent_id: 'new-3' }]
        }
      ],
      500,
      ['s-stale']
    )

    const summary = $sessionSubagentSummaryById.get()['s-stale']

    expect(summary?.activeCount).toBe(1)
    expect(summary?.tasks.map(t => ({ goal: t.goal, id: t.id, status: t.status }))).toEqual([
      { goal: 'Current live child', id: 'new-3', status: 'running' }
    ])
  })

  it('replaces an older event summary with the newer roster live tasks even when active ids and goals match', () => {
    publishSessionState('rt-same', { ...createClientSessionState('s-same'), busy: true })
    $subagentsBySession.set({
      'rt-same': [
        makeSubagent({
          delegationId: 'cur',
          goal: 'Completed sibling',
          id: 'done-1',
          startedAt: 90,
          status: 'completed',
          taskIndex: 0,
          updatedAt: 100
        }),
        makeSubagent({
          delegationId: 'cur',
          goal: 'Long tool call child',
          id: 'live-2',
          startedAt: 100,
          status: 'running',
          taskIndex: 1,
          updatedAt: 100
        })
      ]
    })
    setLiveWorkRosterSource(
      'local',
      [
        {
          background: 0,
          session_id: 's-same',
          subagents: 1,
          tasks: [{ goal: 'Long tool call child', started_at: 250, status: 'running', subagent_id: 'live-2' }]
        }
      ],
      15_000,
      ['s-same']
    )

    const summary = $sessionSubagentSummaryById.get()['s-same']

    expect(summary?.activeCount).toBe(1)
    expect(summary?.tasks).toEqual([
      { goal: 'Long tool call child', id: 'live-2', startedAt: 250_000, status: 'running' }
    ])

    // Timestamp-only update survives summary stabilization.
    setLiveWorkRosterSource(
      'local',
      [
        {
          background: 0,
          session_id: 's-same',
          subagents: 1,
          tasks: [{ goal: 'Long tool call child', started_at: 300, status: 'running', subagent_id: 'live-2' }]
        }
      ],
      16_000,
      ['s-same']
    )

    expect($sessionSubagentSummaryById.get()['s-same']?.tasks[0]?.startedAt).toBe(300_000)
  })

  it('withholds event-fed summaries when current routes claim the same session id for multiple owners', () => {
    publishSessionState('rt-dup', { ...createClientSessionState('dup'), busy: true })
    $subagentsBySession.set({
      'rt-dup': [makeSubagent({ goal: 'Private A task', id: 'a1', status: 'running', updatedAt: 500 })]
    })
    setLiveWorkRosterRoutes({ 'source-a': ['dup'], 'source-b': ['dup'] })

    expect($sessionSubagentSummaryById.get().dup).toBeUndefined()
  })

  it('replaces a cached running task goal when a newer roster reports a continued run under the same subagent id', () => {
    publishSessionState('rt-cont', { ...createClientSessionState('s-cont'), busy: false })
    $subagentsBySession.set({
      'rt-cont': [
        makeSubagent({ goal: 'Original goal', id: 'sub-1', startedAt: 10, status: 'running', updatedAt: 100 })
      ]
    })
    setLiveWorkRosterSource(
      'local',
      [
        {
          background: 0,
          session_id: 's-cont',
          subagents: 1,
          tasks: [{ goal: 'Follow-up goal', started_at: 400, status: 'running', subagent_id: 'sub-1' }]
        }
      ],
      500,
      ['s-cont']
    )

    const summary = $sessionSubagentSummaryById.get()['s-cont']

    expect(summary?.activeCount).toBe(1)
    expect(summary?.tasks.map(t => ({ goal: t.goal, id: t.id, status: t.status }))).toEqual([
      { goal: 'Follow-up goal', id: 'sub-1', status: 'running' }
    ])
  })

  it('never resurrects a pre-restart queued task on a retained canonical tile across empty and subsequent rosters', () => {
    publishSessionState('s-canon', { ...createClientSessionState('s-canon'), busy: false })
    $sessionTiles.set([{ runtimeId: 's-canon', storedSessionId: 's-canon' }])
    $subagentsBySession.set({
      's-canon': [
        makeSubagent({
          goal: 'Dead pre-restart queued task',
          id: 'q1',
          startedAt: 100,
          status: 'queued',
          taskIndex: 0,
          updatedAt: 100
        })
      ]
    })

    // Empty roster after restart clears the sidebar row.
    setLiveWorkRosterSource('local', [], 500, ['s-canon'])
    expect($sessionSubagentSummaryById.get()['s-canon']).toBeUndefined()

    // Subsequent work started elsewhere replaces verbatim without re-appending dead `q1`.
    setLiveWorkRosterSource(
      'local',
      [
        {
          background: 0,
          session_id: 's-canon',
          subagents: 1,
          tasks: [{ goal: 'Fresh post-restart task', started_at: 600, status: 'running', subagent_id: 'live-new' }]
        }
      ],
      650,
      ['s-canon']
    )

    const summary = $sessionSubagentSummaryById.get()['s-canon']

    expect(summary?.activeCount).toBe(1)
    expect(summary?.tasks.map(t => ({ goal: t.goal, id: t.id, status: t.status }))).toEqual([
      { goal: 'Fresh post-restart task', id: 'live-new', status: 'running' }
    ])
  })

  it('never splices a former owner cached queued task onto the new owner newer roster under a shared canonical ID', () => {
    const sourceA = gatewayRouteState('conn-a', 'botA').key
    const sourceB = gatewayRouteState('conn-b', 'botB').key

    publishSessionState('shared', { ...createClientSessionState('shared'), busy: true })
    // Even if A overwrote event provenance and holds a tile for `shared`, B's cached queued task never splices onto A's roster.
    recordSessionEventScope({ connectionId: 'conn-a', profile: 'botA', session_id: 'shared' })
    $sessionTiles.set([
      {
        ownerRoute: { connectionId: 'conn-a', profile: 'botA' },
        runtimeId: 'shared',
        storedSessionId: 'shared'
      }
    ])
    $subagentsBySession.set({
      shared: [
        makeSubagent({
          goal: 'Secret B queued goal',
          id: 'q-b',
          startedAt: 100,
          status: 'queued',
          taskIndex: 0,
          updatedAt: 100
        })
      ]
    })
    setLiveWorkRosterRoutes({ [sourceA]: ['shared'], [sourceB]: ['other-b'] })
    setLiveWorkRosterSource(
      sourceA,
      [
        {
          background: 0,
          session_id: 'shared',
          subagents: 1,
          tasks: [{ goal: 'Source A running task', started_at: 400, status: 'running', subagent_id: 'a1' }]
        }
      ],
      500,
      ['shared']
    )

    const summary = $sessionSubagentSummaryById.get().shared

    expect(summary?.activeCount).toBe(1)
    expect(summary?.tasks.map(t => ({ goal: t.goal, id: t.id, status: t.status }))).toEqual([
      { goal: 'Source A running task', id: 'a1', status: 'running' }
    ])
  })

  it('keeps every live task when one source lists children on both sides of a compression', () => {
    // Children keep the stored id of the segment that spawned them, so one read
    // can list every segment of a compressed conversation as its own row.
    $sessions.set([{ _lineage_ids: ['root', 'mid', 'tip'], _lineage_root_id: 'root', id: 'tip' } as SessionInfo])
    setLiveWorkRosterSource(
      'local',
      [
        {
          background: 0,
          session_id: 'root',
          subagents: 1,
          tasks: [{ goal: 'First segment', started_at: 100, status: 'running', subagent_id: 'r1' }]
        },
        {
          background: 0,
          session_id: 'mid',
          subagents: 1,
          tasks: [{ goal: 'Middle segment', started_at: 200, status: 'running', subagent_id: 'm1' }]
        },
        {
          background: 0,
          session_id: 'tip',
          subagents: 1,
          tasks: [{ goal: 'After compression', started_at: 300, status: 'queued', subagent_id: 't1' }]
        }
      ],
      500,
      ['tip']
    )

    const expected = {
      activeCount: 3,
      tasks: [
        { goal: 'First segment', id: 'r1', startedAt: 100_000, status: 'running' },
        { goal: 'Middle segment', id: 'm1', startedAt: 200_000, status: 'running' },
        { goal: 'After compression', id: 't1', startedAt: 300_000, status: 'queued' }
      ]
    }

    for (const id of ['root', 'mid', 'tip']) {
      expect($sessionSubagentSummaryById.get()[id]).toEqual(expected)
    }
  })

  it("adds a count-only backend's pre- and post-compression rows for one conversation", () => {
    $sessions.set([{ id: 'tip', _lineage_root_id: 'root' } as SessionInfo])
    setLiveWorkRosterSource(
      'local',
      [
        { background: 0, session_id: 'root', subagents: 2 },
        { background: 0, session_id: 'tip', subagents: 1 }
      ],
      500,
      ['tip']
    )

    expect($sessionSubagentSummaryById.get().tip).toEqual({ activeCount: 3, tasks: [] })
  })

  it('never adds counts that two sources report for the same conversation', () => {
    $sessions.set([{ id: 'tip', _lineage_root_id: 'root' } as SessionInfo])
    setLiveWorkRosterSource('source-a', [{ background: 0, session_id: 'root', subagents: 1 }], 500)
    setLiveWorkRosterSource('source-b', [{ background: 0, session_id: 'tip', subagents: 1 }], 500)

    expect($sessionSubagentSummaryById.get().tip).toEqual({ activeCount: 1, tasks: [] })
  })
})
