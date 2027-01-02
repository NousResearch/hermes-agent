import { describe, expect, it } from 'vitest'

import {
  $settledSubagentsBySession,
  $subagentsBySession,
  pruneFinishedSessionSubagents,
  reconcileSubagentSnapshot,
  type SubagentProgress,
  upsertSubagent
} from '@/store/subagents'

import { delegateGoals, delegateProgress, delegateRowsFromCall, mergeDelegateRows } from './delegate-model'

const subagent = (overrides: Partial<SubagentProgress>): SubagentProgress => ({
  filesRead: [],
  filesWritten: [],
  goal: 'Research Cursor',
  id: 'sub-1',
  parentId: null,
  startedAt: 0,
  status: 'running',
  stream: [],
  taskCount: 1,
  taskIndex: 0,
  updatedAt: 0,
  ...overrides
})

describe('delegateGoals', () => {
  it('reads a batch in task order and a single goal alike', () => {
    expect(delegateGoals({ tasks: [{ goal: 'A' }, { goal: 'B' }] })).toEqual(['A', 'B'])
    expect(delegateGoals({ goal: 'Solo' })).toEqual(['Solo'])
    expect(delegateGoals('{"goal":"Serialized"}')).toEqual(['Serialized'])
  })
})

describe('delegateRowsFromCall', () => {
  it('reads as running before a result and parked once dispatched', () => {
    const args = { tasks: [{ goal: 'A' }, { goal: 'B' }] }

    expect(delegateRowsFromCall(args, undefined).map(r => r.status)).toEqual(['running', 'running'])
    expect(delegateRowsFromCall(args, { status: 'dispatched', goals: ['A', 'B'] }).map(r => r.status)).toEqual([
      'dispatched',
      'dispatched'
    ])
  })

  it('renders a missed steer from its typed field beside an exact schema-valid summary', () => {
    const summary = '{"city":"Berlin"}'

    const rows = delegateRowsFromCall(
      { tasks: [{ goal: 'A' }, { goal: 'B' }] },
      JSON.stringify({
        results: [
          { status: 'completed', summary, schema_valid: true, missed_steer: 'use metric units' },
          { status: 'failed', summary: '', error: 'boom', missed_steer: 'check auth' }
        ]
      })
    )

    expect(rows[0].activity).toEqual([
      summary,
      '[steer did not land — the subagent finished before it could be delivered: use metric units]'
    ])
    // A restored failure row keeps its error before the note, as the completion notice does: the note
    // must never read as the failure's reason.
    expect(rows[1].activity).toEqual([
      'boom',
      '[steer did not land — the subagent finished before it could be delivered: check auth]'
    ])
  })

  it('keeps the error and the missed steer of a failed unit a background handle ran inline', () => {
    const rows = delegateRowsFromCall(
      { tasks: [{ goal: 'A' }, { goal: 'B' }] },
      {
        status: 'dispatched',
        goals: ['A', 'B'],
        inline_results: [{ task_index: 1, status: 'timeout', error: 'Timed out after 600s', missed_steer: 'stop' }]
      }
    )

    expect(rows.map(r => r.status)).toEqual(['dispatched', 'failed'])
    expect(rows[1].activity).toEqual([
      'Timed out after 600s',
      '[steer did not land — the subagent finished before it could be delivered: stop]'
    ])
  })

  it('shows the digest of a condensed batch on the rows that carry no text of their own', () => {
    const digest = [
      '--- RESULT ---',
      'Died: 1',
      '',
      '✗ died',
      '  Error: HTTP 401: key revoked',
      '<subagent_result>',
      'Self-reported output of a subagent.',
      '',
      '✓ Task 2 (3s): B — all good | full report: /r/2.txt',
      '</subagent_result>'
    ].join('\n')

    const rows = delegateRowsFromCall(
      { tasks: [{ goal: 'A' }, { goal: 'B' }] },
      {
        digest,
        results: [
          { task_index: 0, status: 'failed', duration_seconds: 2 },
          { task_index: 1, status: 'completed', duration_seconds: 3 }
        ]
      }
    )

    expect(rows.map(r => r.status)).toEqual(['failed', 'completed'])
    expect(rows[0].activity).toEqual([
      '--- RESULT ---',
      'Died: 1',
      '✗ died',
      '  Error: HTTP 401: key revoked',
      '✓ Task 2 (3s): B — all good | full report: /r/2.txt'
    ])
    expect(rows[1].activity).toEqual(rows[0].activity)
  })

  it('takes status, model and duration from each settled result', () => {
    const rows = delegateRowsFromCall(
      { tasks: [{ goal: 'A' }, { goal: 'B' }] },
      {
        results: [
          { status: 'completed', summary: 'found it', model: 'anthropic/claude-opus-5', duration_seconds: 12 },
          { status: 'failed', summary: 'nope' }
        ]
      }
    )

    expect(rows.map(r => r.status)).toEqual(['completed', 'failed'])
    expect(rows[0]).toMatchObject({ activity: ['found it'], durationSeconds: 12, model: 'anthropic/claude-opus-5' })
  })

  // #73728 / #85492: the delegate tool settles rows with 'ok', 'error' or
  // 'timeout' — anything that is not a success must render as failed instead
  // of hiding behind a green 'completed' check.
  it('renders timeout/error settled results as failed, ok as completed', () => {
    const rows = delegateRowsFromCall(
      { tasks: [{ goal: 'A' }, { goal: 'B' }, { goal: 'C' }, { goal: 'D' }] },
      {
        results: [
          { status: 'ok', summary: 'done' },
          { status: 'timeout', error: 'Timed out after 600s' },
          { status: 'error', error: 'boom' },
          { status: 'failure' }
        ]
      }
    )

    expect(rows.map(r => r.status)).toEqual(['completed', 'failed', 'failed', 'failed'])
  })

  it('still lists a background dispatch whose goals only survive in the result', () => {
    expect(delegateRowsFromCall({}, { status: 'dispatched', goals: ['A', 'B'] }).map(r => r.goal)).toEqual(['A', 'B'])
  })

  it('carries the delegation id a settled result or dispatch handle names onto every row', () => {
    const settled = delegateRowsFromCall(
      { tasks: [{ goal: 'A' }] },
      { delegation_id: 'deleg_abc', results: [{ status: 'ok', summary: 'done' }] }
    )

    const dispatched = delegateRowsFromCall({}, { status: 'dispatched', delegation_id: 'deleg_abc', goals: ['A'] })

    expect(settled.map(r => r.delegationId)).toEqual(['deleg_abc'])
    expect(dispatched.map(r => r.delegationId)).toEqual(['deleg_abc'])
    expect(delegateRowsFromCall({ tasks: [{ goal: 'A' }] }, undefined)[0]!.delegationId).toBeUndefined()
  })
})

describe('mergeDelegateRows', () => {
  it('joins fallback rows by the tool call id they were keyed with', () => {
    const rows = delegateRowsFromCall({ tasks: [{ goal: 'A' }, { goal: 'B' }] }, undefined, 'call-7')

    const merged = mergeDelegateRows(
      rows,
      [
        subagent({ id: 'delegate-tool:call-7:1', goal: 'B', status: 'completed' }),
        subagent({ id: 'delegate-tool:call-7:0', goal: 'A', model: 'gpt-5' })
      ],
      'call-7'
    )

    expect(merged.map(r => r.status)).toEqual(['running', 'completed'])
    expect(merged[0]!.model).toBe('gpt-5')
  })

  it('joins native events by goal text and prefers their live state', () => {
    const rows = delegateRowsFromCall({ tasks: [{ goal: 'Research Cursor' }] }, undefined, 'call-1')

    const merged = mergeDelegateRows(
      rows,
      [
        subagent({
          goal: 'Research Cursor',
          model: 'anthropic/claude-opus-5',
          sessionId: 'child-1',
          stream: [
            { at: 1, kind: 'tool', text: 'Read File("a.ts")' },
            { at: 2, kind: 'progress', text: 'comparing' }
          ]
        })
      ],
      'call-1'
    )

    expect(merged[0]).toMatchObject({
      activity: ['Read File("a.ts")', 'comparing'],
      model: 'anthropic/claude-opus-5',
      sessionId: 'child-1',
      status: 'running'
    })
  })

  it('never lets a second delegation claim another call\u2019s workers', () => {
    const rows = delegateRowsFromCall({ tasks: [{ goal: 'C' }] }, undefined, 'call-2')

    // Two unrelated children in the session, neither matching this call's goal.
    const merged = mergeDelegateRows(
      rows,
      [subagent({ id: 'other-a', goal: 'A' }), subagent({ id: 'other-b', goal: 'B' })],
      'call-2'
    )

    expect(merged[0]!.goal).toBe('C')
    expect(merged[0]!.model).toBeUndefined()
  })

  it('falls back to task order only when both sides agree on the shape', () => {
    const rows = delegateRowsFromCall({ tasks: [{ goal: 'A' }, { goal: 'B' }] }, undefined, 'call-3')

    const merged = mergeDelegateRows(
      rows,
      [
        subagent({ id: 'x', goal: 'renamed A', taskIndex: 0, model: 'm0' }),
        subagent({ id: 'y', goal: 'renamed B', taskIndex: 1, model: 'm1' })
      ],
      'call-3'
    )

    expect(merged.map(r => r.model)).toEqual(['m0', 'm1'])
  })

  // #136532: two delegations sharing a goal string used to re-adopt each
  // other's workers — a settled card re-painted with a newer call's live child.
  it('joins by the delegation id first, so a repeated goal never crosses calls', () => {
    const settledCard = delegateRowsFromCall(
      { tasks: [{ goal: 'Harden the scanner' }] },
      { delegation_id: 'deleg_old', results: [{ status: 'ok', summary: 'done' }] }
    )

    const liveCard = delegateRowsFromCall(
      { tasks: [{ goal: 'Harden the scanner' }] },
      { delegation_id: 'deleg_new', status: 'dispatched' },
      'call-2'
    )

    const live = [
      subagent({
        id: 'sa-old',
        delegationId: 'deleg_old',
        goal: 'Harden the scanner',
        status: 'completed',
        model: 'old-model'
      }),
      subagent({
        id: 'sa-new',
        delegationId: 'deleg_new',
        goal: 'Harden the scanner',
        status: 'running',
        model: 'new-model'
      })
    ]

    const mergedSettled = mergeDelegateRows(settledCard, live, 'call-1')
    const mergedLive = mergeDelegateRows(liveCard, live, 'call-2')

    expect(mergedSettled[0]).toMatchObject({ model: 'old-model', status: 'completed' })
    expect(mergedLive[0]).toMatchObject({ model: 'new-model', status: 'running' })
  })

  it('counts a unit split of one delegation (id -1, -2 …) as the same call', () => {
    const rows = delegateRowsFromCall(
      { tasks: [{ goal: 'A' }, { goal: 'B' }] },
      { delegation_id: 'deleg_x', results: [{ status: 'ok' }, { status: 'ok' }] }
    )

    const merged = mergeDelegateRows(
      rows,
      [
        subagent({ id: 'u1', delegationId: 'deleg_x-1', taskIndex: 0, model: 'm0' }),
        subagent({ id: 'u2', delegationId: 'deleg_x-2', taskIndex: 1, model: 'm1' })
      ],
      'call-1'
    )

    expect(merged.map(r => r.model)).toEqual(['m0', 'm1'])
  })

  it('never claims a live child whose delegation id belongs to another call', () => {
    const rows = delegateRowsFromCall(
      { tasks: [{ goal: 'A' }, { goal: 'B' }] },
      { delegation_id: 'deleg_mine', results: [{ status: 'ok' }, { status: 'ok' }] }
    )

    // Both children carry a foreign delegation id and unmatchable goals, so
    // neither join may adopt them; the rows keep their settled result state.
    const merged = mergeDelegateRows(
      rows,
      [
        subagent({ id: 'f1', delegationId: 'deleg_other', goal: 'X', taskIndex: 0, model: 'foreign' }),
        subagent({ id: 'f2', delegationId: 'deleg_other', goal: 'Y', taskIndex: 1, model: 'foreign' })
      ],
      'call-1'
    )

    expect(merged.map(r => r.model)).toEqual([undefined, undefined])
    expect(merged.map(r => r.status)).toEqual(['completed', 'completed'])
  })

  // A batch without a live-transcript id leaves its children unstamped while
  // its dispatch handle still names a generated id: goal and order still join.
  it('refuses a same-goal child of another call but joins an unstamped one', () => {
    const rows = delegateRowsFromCall(
      { tasks: [{ goal: 'A' }, { goal: 'B' }] },
      { delegation_id: 'deleg_mine', goals: ['A', 'B'], status: 'dispatched' }
    )

    const merged = mergeDelegateRows(rows, [
      subagent({ id: 'f1', delegationId: 'deleg_other', goal: 'A', taskIndex: 0, model: 'foreign' }),
      subagent({ id: 'u1', goal: 'A', taskIndex: 0, model: 'mine' })
    ])

    expect(merged.map(r => r.model)).toEqual(['mine', undefined])
  })

  // Older gateways did not send the task index. Keep the goal fallback for them.
  it('places children from a cold roster by goal, not by an index it never sent', () => {
    reconcileSubagentSnapshot('sess-cold', [
      { delegation_id: 'deleg_x', goal: 'B', model: 'mB', status: 'running', subagent_id: 'sa-b' },
      { delegation_id: 'deleg_x', goal: 'A', model: 'mA', status: 'running', subagent_id: 'sa-a' }
    ])

    const rows = delegateRowsFromCall(
      { tasks: [{ goal: 'A' }, { goal: 'B' }] },
      { delegation_id: 'deleg_x', status: 'dispatched' }
    )

    const merged = mergeDelegateRows(rows, $subagentsBySession.get()['sess-cold'] ?? [])

    expect(merged.map(r => [r.goal, r.model])).toEqual([
      ['A', 'mA'],
      ['B', 'mB']
    ])
  })

  it.each(['queued', 'running'])('keeps a %s sibling distinct from a failed task on reload', status => {
    const sid = `cold-${status}`
    const child = { delegation_id: 'deleg_same', goal: 'Same task' }
    reconcileSubagentSnapshot(
      sid,
      [{ ...child, subagent_id: 'live', status, task_index: 1 }],
      [{ ...child, status: 'failed', task_index: 0 }]
    )
    const rows = delegateRowsFromCall({ tasks: [child, child] }, { delegation_id: 'deleg_same', status: 'dispatched' })
    const merged = mergeDelegateRows(rows, $subagentsBySession.get()[sid] ?? [])

    expect(merged.map(row => row.status)).toEqual(['failed', status])
  })

  // One call may repeat a goal; only the task index tells those children apart.
  it('keeps repeated goals of one call on their own task index', () => {
    const rows = delegateRowsFromCall(
      { tasks: [{ goal: 'Run the suite' }, { goal: 'Run the suite' }] },
      { delegation_id: 'deleg_x', status: 'dispatched' }
    )

    const merged = mergeDelegateRows(rows, [
      subagent({ id: 'other', delegationId: 'deleg_y', goal: 'Something else', model: 'other' }),
      subagent({ id: 's1', delegationId: 'deleg_x', goal: 'Run the suite', taskIndex: 1, model: 'm1' }),
      subagent({ id: 's0', delegationId: 'deleg_x', goal: 'Run the suite', taskIndex: 0, model: 'm0' })
    ])

    expect(merged.map(r => r.model)).toEqual(['m0', 'm1'])
  })

  // A foreground call still running has no result, so no delegation id yet,
  // while its children already carry one.
  it('still joins a stamped child to a call whose result has not arrived', () => {
    const rows = delegateRowsFromCall({ tasks: [{ goal: 'A' }] }, undefined)

    const merged = mergeDelegateRows(rows, [subagent({ id: 's0', delegationId: 'deleg_x', goal: 'A', model: 'm0' })])

    expect(merged[0]).toMatchObject({ model: 'm0', status: 'running' })
  })
})

describe('delegateProgress', () => {
  // One call split into two completion units (`group`s build and docs): the
  // card counts the whole call, and a completion the gateway re-delivers after
  // a reconnect re-settles its row instead of counting it again.
  it('counts both delivery groups of a call once each, through a replayed completion', () => {
    const sid = 'progress-replay'
    const goals = ['Build module A', 'Build module B', 'Document A', 'Document B', 'Document C']
    const handle = { delegation_id: 'deleg_p', goals, status: 'dispatched' }
    const rows = delegateRowsFromCall({ tasks: goals.map(goal => ({ goal })) }, handle, 'call-p')
    const event = (index: number, status: string, unit: string) => ({
      delegation_id: `deleg_p-${unit}`,
      goal: goals[index],
      status,
      subagent_id: `sa-${index}`,
      task_count: goals.length,
      task_index: index
    })

    upsertSubagent(sid, event(0, 'running', '1'), true, 'subagent.start')
    upsertSubagent(sid, event(2, 'running', '2'), true, 'subagent.start')
    upsertSubagent(sid, event(0, 'completed', '1'), true, 'subagent.complete')

    const live = () => $subagentsBySession.get()[sid]
    const before = delegateProgress(mergeDelegateRows(rows, live(), 'call-p'))

    upsertSubagent(sid, event(0, 'completed', '1'), true, 'subagent.complete')

    expect(before).toEqual({ cancelled: 0, done: 1, running: 1, total: 5, waiting: 3 })
    expect(delegateProgress(mergeDelegateRows(rows, live(), 'call-p'))).toEqual(before)
  })

  it('reads a never-started child as stopped, not failed', () => {
    const rows = delegateRowsFromCall(
      { tasks: [{ goal: 'A' }, { goal: 'B' }] },
      { results: [{ status: 'completed' }, { status: 'cancelled', not_started: true }] }
    )

    expect(rows.map(r => r.status)).toEqual(['completed', 'interrupted'])
    expect(delegateProgress(rows)).toEqual({ cancelled: 1, done: 1, running: 0, total: 2, waiting: 0 })
  })

  // A background fan-out of five: every child is announced up front, two have
  // started, one is stopped before it starts, and the parent's
  // completion turn then prunes the finished rows from the live list.
  it('counts announced children as waiting, and keeps settled counts after the completion turn prunes them', () => {
    const sid = 'progress-window'
    const goals = ['Item 0', 'Item 1', 'Item 2', 'Item 3', 'Item 4']
    const rows = delegateRowsFromCall(
      { tasks: goals.map(goal => ({ goal })) },
      { delegation_id: 'deleg_w', goals, status: 'dispatched' },
      'call-w'
    )
    const event = (index: number, extra: Record<string, unknown> = {}) => ({
      delegation_id: 'deleg_w',
      goal: goals[index],
      subagent_id: `sa-w${index}`,
      task_count: 5,
      task_index: index,
      ...extra
    })
    const progress = () =>
      delegateProgress(
        mergeDelegateRows(
          rows,
          [...($subagentsBySession.get()[sid] ?? []), ...($settledSubagentsBySession.get()[sid] ?? [])],
          'call-w'
        )
      )

    goals.forEach((_goal, index) => upsertSubagent(sid, event(index), true, 'subagent.spawn_requested'))
    upsertSubagent(sid, event(0), true, 'subagent.start')
    upsertSubagent(sid, event(1), true, 'subagent.start')
    upsertSubagent(sid, event(1), true, 'subagent.spawn_requested') // a replay never un-starts a child
    expect(progress()).toEqual({ cancelled: 0, done: 0, running: 2, total: 5, waiting: 3 })

    for (const index of [0, 1, 2, 3]) {
      upsertSubagent(sid, event(index, { status: 'completed' }), true, 'subagent.complete')
    }
    upsertSubagent(
      sid,
      event(4, { status: 'interrupted', summary: 'Stopped before it started.' }),
      true,
      'subagent.complete'
    )
    const finished = progress()
    expect(finished).toEqual({ cancelled: 1, done: 4, running: 0, total: 5, waiting: 0 })

    pruneFinishedSessionSubagents(sid)
    expect($subagentsBySession.get()[sid]).toEqual([])
    expect(progress()).toEqual(finished)
  })
})
