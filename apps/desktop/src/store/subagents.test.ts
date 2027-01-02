import { beforeEach, describe, expect, it, vi } from 'vitest'

import {
  $settledSubagentsBySession,
  $subagentsBySession,
  activeSubagentCount,
  buildSubagentTree,
  clearSessionSubagents,
  failedSubagentCount,
  isTerminalSubagentCompletion,
  pruneDelegateFallbackSubagents,
  pruneFinishedSessionSubagents,
  reconcileSubagentSnapshot,
  subagentListHeardAt,
  type SubagentPayload,
  subagentsForPanel,
  upsertSubagent
} from './subagents'

const listFor = (sid: string) => $subagentsBySession.get()[sid] ?? []

describe('subagent store', () => {
  beforeEach(() => $subagentsBySession.set({}))

  it('upserts subagent progress and keeps terminal status stable', () => {
    upsertSubagent('s1', { goal: 'scan files', status: 'running', subagent_id: 'a1', task_index: 0 })
    upsertSubagent('s1', { goal: 'scan files', status: 'completed', subagent_id: 'a1', summary: 'done', task_index: 0 })
    upsertSubagent('s1', { goal: 'scan files', status: 'running', subagent_id: 'a1', task_index: 0, text: 'late' })

    const item = listFor('s1')[0]
    expect(item?.status).toBe('completed')
    expect(item?.summary).toBe('done')
  })

  it('maps route_label into routeLabel, keeps it across later events and roster refreshes', () => {
    upsertSubagent('s1', { goal: 'routed', status: 'running', subagent_id: 'a1', task_index: 0, route_label: 'stackr' })
    expect(listFor('s1')[0]?.routeLabel).toBe('stackr')

    // A later live event without route_label must not erase the identity.
    upsertSubagent('s1', { goal: 'routed', status: 'running', subagent_id: 'a1', task_index: 0, text: 'working' })
    expect(listFor('s1')[0]?.routeLabel).toBe('stackr')

    // The roster snapshot path (subagent.list) carries the same field.
    clearSessionSubagents('s1')
    reconcileSubagentSnapshot('s1', [
      { goal: 'routed', status: 'running', subagent_id: 'a1', task_index: 0, route_label: 'stackr', started_at: 1_700_000_000 }
    ])
    expect(listFor('s1')[0]?.routeLabel).toBe('stackr')
  })

  it('accepts a terminal subagent.complete for an interrupted session, and still drops live progress', () => {
    upsertSubagent('stopped', { goal: 'finishing', status: 'running', subagent_id: 'sa-1', task_index: 0 })

    // Stop interrupts the turn, not the children: the completion must land.
    expect(isTerminalSubagentCompletion('subagent.complete', { status: 'completed' })).toBe(true)
    expect(isTerminalSubagentCompletion('subagent.complete', { status: 'timeout' })).toBe(true)
    expect(isTerminalSubagentCompletion('subagent.complete', { status: 'cancelled' })).toBe(true)
    upsertSubagent(
      'stopped',
      { status: 'completed', subagent_id: 'sa-1', task_index: 0, summary: 'done after Stop' },
      false,
      'subagent.complete'
    )
    expect(listFor('stopped')[0]?.status).toBe('completed')
    expect(listFor('stopped')[0]?.summary).toBe('done after Stop')

    // Non-terminal completions and live progress keep the interrupted guard.
    expect(isTerminalSubagentCompletion('subagent.complete', { status: 'running' })).toBe(false)
    expect(isTerminalSubagentCompletion('subagent.complete', {})).toBe(false)
    expect(isTerminalSubagentCompletion('subagent.progress', { status: 'running' })).toBe(false)
    expect(isTerminalSubagentCompletion('subagent.start', { status: 'completed' })).toBe(false)
  })

  it('keeps completed children retired across turn pruning, late frames, and roster refreshes', () => {
    const finished = { subagent_id: 'finished', goal: 'Finished task', status: 'running' }
    const live = { subagent_id: 'live', goal: 'Background task', status: 'queued' }
    upsertSubagent('owner', finished, true, 'subagent.start')
    upsertSubagent('owner', live, true, 'subagent.spawn_requested')
    upsertSubagent('owner', { ...finished, status: 'completed', summary: 'Done' }, false, 'subagent.complete')
    upsertSubagent('owner', { ...finished, text: '(°□°) pondering...' }, false, 'subagent.thinking')
    expect(listFor('owner')[0]?.status).toBe('completed')

    // A completion starts a new parent turn before every delayed child frame
    // or roster read has drained. Pruning is presentation, not a new child run.
    pruneFinishedSessionSubagents('owner')
    const pruned = listFor('owner')
    reconcileSubagentSnapshot('owner', [finished, live])
    upsertSubagent('owner', finished, true, 'subagent.start')
    upsertSubagent('owner', { ...finished, text: '(°□°) pondering...' }, false, 'subagent.thinking')
    expect(listFor('owner')).toBe(pruned)
    expect(listFor('owner').map(item => item.id)).toEqual(['live'])

    // Roster-discovered terminal state has the same authority as an event.
    reconcileSubagentSnapshot('owner', [{ ...live, status: 'interrupted' }])
    pruneFinishedSessionSubagents('owner')
    reconcileSubagentSnapshot('owner', [finished, live])
    expect(activeSubagentCount(listFor('owner'))).toBe(0)

    // Retirement is scoped to this runtime session, not an ID-global ban.
    upsertSubagent('other', finished, true, 'subagent.start')
    expect(activeSubagentCount(listFor('other'))).toBe(1)
    clearSessionSubagents('owner')
    upsertSubagent('owner', finished, true, 'subagent.start')
    expect(activeSubagentCount(listFor('owner'))).toBe(1)
  })

  it('lands durable failed delegations as failed rows once, and never over a live row or a retired one (#97202)', () => {
    const failure = {
      completed_at: 1_700_000_000,
      delegation_id: 'd1',
      dispatched_at: 1_699_999_700,
      error: 'interrupted: waiting for model response',
      goal: 'Audit billing',
      status: 'error',
      task_index: 0
    }

    // A renderer reload emptied the store; the roster has no live children left.
    reconcileSubagentSnapshot('owner', [], [failure])
    const [row] = listFor('owner')
    expect(row).toMatchObject({ goal: 'Audit billing', status: 'failed', summary: failure.error, delegationId: 'd1' })
    expect(row).toMatchObject({ durationSeconds: 300, startedAt: 1_699_999_700_000, updatedAt: 1_700_000_000_000 })
    expect(failedSubagentCount(listFor('owner'))).toBe(1)

    // Repeated polls keep the same frame.
    const first = listFor('owner')
    reconcileSubagentSnapshot('owner', [], [failure])
    expect(listFor('owner')).toBe(first)

    // A turn that pruned the row retires it for good.
    pruneFinishedSessionSubagents('owner')
    reconcileSubagentSnapshot('owner', [], [failure])
    expect(listFor('owner')).toEqual([])

    // An event-fed row for the same task wins over the durable copy.
    upsertSubagent(
      'live',
      { delegation_id: 'd1', goal: 'Audit billing', status: 'failed', subagent_id: 'sa-1', task_index: 0 },
      true,
      'subagent.complete'
    )
    reconcileSubagentSnapshot('live', [], [failure])
    expect(listFor('live').map(item => item.id)).toEqual(['sa-1'])
  })

  it('counts a split failure once across live events, repeated snapshots and turn pruning', () => {
    const task = { goal: 'Audit billing', status: 'error', task_index: 0 }
    const live = { ...task, delegation_id: 'deleg_abcd1234', subagent_id: 'sa-0', summary: 'Live failure' }
    const failure = { ...task, delegation_id: 'deleg_abcd1234-1', error: 'Stored failure' }
    const failures = [failure, { ...failure, task_index: 1 }, { ...failure, delegation_id: 'deleg_1234abcd-1' }]

    upsertSubagent('owner', live, true, 'subagent.complete')
    reconcileSubagentSnapshot('owner', [], failures)
    const first = listFor('owner')
    expect(failedSubagentCount(first)).toBe(3)
    expect(first[0]).toMatchObject({ id: 'sa-0', summary: 'Live failure' })
    reconcileSubagentSnapshot('owner', [], failures)
    expect(listFor('owner')).toBe(first)

    pruneFinishedSessionSubagents('owner')
    reconcileSubagentSnapshot('owner', [], failures)
    expect(listFor('owner')).toEqual([])

    reconcileSubagentSnapshot('snapshot-first', [], [failure])
    upsertSubagent('snapshot-first', live, true, 'subagent.complete')
    expect(failedSubagentCount(listFor('snapshot-first'))).toBe(1)
    pruneFinishedSessionSubagents('snapshot-first')
    upsertSubagent('snapshot-first', live, true, 'subagent.complete')
    expect(listFor('snapshot-first')).toEqual([])
  })

  it('builds parent/child trees', () => {
    upsertSubagent('s1', { goal: 'parent', status: 'running', subagent_id: 'p', task_index: 0 })
    upsertSubagent('s1', { goal: 'child', parent_id: 'p', status: 'queued', subagent_id: 'c', task_index: 1 })

    const tree = buildSubagentTree(listFor('s1'))
    expect(tree).toHaveLength(1)
    expect(tree[0]?.children[0]?.goal).toBe('child')
    expect(activeSubagentCount(listFor('s1'))).toBe(2)
  })

  it('keeps root nodes in spawn order, not task index order', () => {
    const nowSpy = vi.spyOn(Date, 'now')
    nowSpy.mockReturnValueOnce(1_000)
    upsertSubagent('s1', { goal: 'first spawn', status: 'running', subagent_id: 'a', task_index: 2 })
    nowSpy.mockReturnValueOnce(2_000)
    upsertSubagent('s1', { goal: 'second spawn', status: 'running', subagent_id: 'b', task_index: 0 })
    nowSpy.mockRestore()

    expect(buildSubagentTree(listFor('s1')).map(n => n.id)).toEqual(['a', 'b'])
  })

  it('captures live thinking/progress/tool stream lines', () => {
    upsertSubagent(
      's1',
      { goal: 'scan files', status: 'queued', subagent_id: 'a1', task_index: 0 },
      true,
      'subagent.spawn_requested'
    )
    upsertSubagent(
      's1',
      {
        status: 'running',
        subagent_id: 'a1',
        task_index: 0,
        tool_name: 'search_files',
        tool_preview: 'pattern=hermes'
      },
      false,
      'subagent.tool'
    )
    upsertSubagent(
      's1',
      { status: 'running', subagent_id: 'a1', task_index: 0, text: 'plan the search order' },
      false,
      'subagent.thinking'
    )
    upsertSubagent(
      's1',
      { status: 'running', subagent_id: 'a1', task_index: 0, text: 'found candidate matches' },
      false,
      'subagent.progress'
    )
    upsertSubagent(
      's1',
      { status: 'completed', subagent_id: 'a1', summary: 'search complete', task_index: 0 },
      false,
      'subagent.complete'
    )

    const item = listFor('s1')[0]
    expect(item?.stream.map(e => e.kind)).toEqual(['tool', 'thinking', 'progress', 'summary'])
    expect(item?.stream.find(e => e.kind === 'tool')?.text).toContain('Search Files')
    expect(item?.stream.find(e => e.kind === 'thinking')?.text).toBe('plan the search order')
    expect(item?.stream.find(e => e.kind === 'summary')?.text).toBe('search complete')
  })

  it('prunes delegate fallback rows once native events arrive', () => {
    upsertSubagent('s1', { goal: 'fallback', status: 'running', subagent_id: 'delegate-tool:abc:0', task_index: 0 })
    upsertSubagent('s1', { goal: 'native', status: 'running', subagent_id: 'sa-0-xyz', task_index: 0 })

    pruneDelegateFallbackSubagents('s1')

    expect(listFor('s1').map(item => item.id)).toEqual(['sa-0-xyz'])
  })

  // Contract: the status-bar "Agents" indicator and the Spawn-tree panel read
  // the same scope — every session's LIVE subagents plus terminal rows only
  // from the session the user is in — so a count can never point at an empty
  // tree, and finished history from inactive sessions stops accumulating (#75505).
  it('keeps live rows from every session, terminal rows only for the session in view', () => {
    upsertSubagent('s1', { goal: 'a', status: 'running', subagent_id: 'a', task_index: 0 })
    upsertSubagent('s1', { goal: 'b', status: 'failed', subagent_id: 'b', task_index: 1 })
    upsertSubagent('s2', { goal: 'c', status: 'running', subagent_id: 'c', task_index: 0 })
    upsertSubagent('s2', { goal: 'd', status: 'failed', subagent_id: 'd', task_index: 1 })

    const active = 's1'
    const panel = subagentsForPanel($subagentsBySession.get(), active)
    const indicatorRunning = Object.values($subagentsBySession.get()).reduce((n, l) => n + activeSubagentCount(l), 0)

    const indicatorFailed = Object.entries($subagentsBySession.get())
      .filter(([sid]) => sid === active)
      .reduce((n, [, l]) => n + failedSubagentCount(l), 0)

    // The active-session-only filter would have reported 1/1 here, not 2/1.
    expect(indicatorRunning).toBe(2)
    expect(indicatorFailed).toBe(1)
    expect(panel.map(item => item.id)).toEqual(['a', 'b', 'c'])
    expect(indicatorRunning + indicatorFailed).toBe(panel.length)
  })

  it('clears one session without touching another', () => {
    upsertSubagent('s1', { goal: 'one', status: 'running', subagent_id: 'a1', task_index: 0 })
    upsertSubagent('s2', { goal: 'two', status: 'running', subagent_id: 'a2', task_index: 0 })

    clearSessionSubagents('s1')

    expect($subagentsBySession.get().s1).toBeUndefined()
    expect($subagentsBySession.get().s2).toHaveLength(1)
  })

  it('creates and clears a session id that collides with an object prototype key', () => {
    expect(() =>
      upsertSubagent('toString', { goal: 'proto', status: 'running', subagent_id: 'a1', task_index: 0 })
    ).not.toThrow()
    expect($subagentsBySession.get().toString).toHaveLength(1)

    clearSessionSubagents('toString')

    expect(Object.hasOwn($subagentsBySession.get(), 'toString')).toBe(false)
  })

  // Regression test for #64015: still-RUNNING background subagents must survive
  // the per-turn wipe that previously dropped them at message.start. The fix
  // replaces clearSessionSubagents() with pruneFinishedSessionSubagents() at
  // the use-message-stream message.start handler, so only terminal-status rows
  // get filtered out.
  it('pruneFinishedSessionSubagents keeps running/queued and drops terminal rows', () => {
    upsertSubagent('s1', { goal: 'live-a', status: 'running', subagent_id: 'live-a', task_index: 0 })
    upsertSubagent('s1', { goal: 'live-b', status: 'queued', subagent_id: 'live-b', task_index: 1 })
    upsertSubagent('s1', { goal: 'done', status: 'completed', subagent_id: 'done', task_index: 2 })
    upsertSubagent('s1', { goal: 'broken', status: 'failed', subagent_id: 'broken', task_index: 3 })
    upsertSubagent('s1', { goal: 'cancelled', status: 'interrupted', subagent_id: 'cancelled', task_index: 4 })

    pruneFinishedSessionSubagents('s1')

    const ids = listFor('s1')
      .map(item => item.id)
      .sort()

    expect(ids).toEqual(['live-a', 'live-b'])
    expect(activeSubagentCount(listFor('s1'))).toBe(2)
  })

  it('pruneFinishedSessionSubagents leaves other sessions untouched', () => {
    upsertSubagent('s1', { goal: 'live', status: 'running', subagent_id: 'a', task_index: 0 })
    upsertSubagent('s1', { goal: 'done', status: 'completed', subagent_id: 'b', task_index: 1 })
    upsertSubagent('s2', { goal: 'live', status: 'running', subagent_id: 'c', task_index: 0 })
    upsertSubagent('s2', { goal: 'done', status: 'completed', subagent_id: 'd', task_index: 1 })

    pruneFinishedSessionSubagents('s1')

    expect(listFor('s1').map(item => item.id)).toEqual(['a'])
    expect(
      listFor('s2')
        .map(item => item.id)
        .sort()
    ).toEqual(['c', 'd'])
  })

  // Regression test for #73728: backend terminal statuses like `timeout` and
  // `error` were normalised to `running`, making timed-out subagents immortal
  // in the active status stack. `cancelled`/`canceled` must also map to
  // `interrupted`.
  it('normalises backend terminal statuses to recognised SubagentStatus values', () => {
    upsertSubagent('s1', { goal: 'a', status: 'running', subagent_id: 'a', task_index: 0 })
    upsertSubagent('s1', { goal: 'b', status: 'running', subagent_id: 'b', task_index: 1 })
    upsertSubagent('s1', { goal: 'c', status: 'running', subagent_id: 'c', task_index: 2 })
    upsertSubagent('s1', { goal: 'd', status: 'running', subagent_id: 'd', task_index: 3 })

    // Emit terminal events with backend-native status strings
    upsertSubagent(
      's1',
      { status: 'timeout', subagent_id: 'a', task_index: 0, summary: 'timed out' },
      false,
      'subagent.complete'
    )
    upsertSubagent(
      's1',
      { status: 'error', subagent_id: 'b', task_index: 1, summary: 'errored' },
      false,
      'subagent.complete'
    )
    upsertSubagent('s1', { status: 'cancelled', subagent_id: 'c', task_index: 2 }, false, 'subagent.complete')
    upsertSubagent('s1', { status: 'canceled', subagent_id: 'd', task_index: 3 }, false, 'subagent.complete')

    const items = listFor('s1')
    const byId = Object.fromEntries(items.map(i => [i.id, i]))

    // timeout → failed
    expect(byId['a']?.status).toBe('failed')
    expect(byId['a']?.currentTool).toBeUndefined()

    // error → failed
    expect(byId['b']?.status).toBe('failed')

    // cancelled → interrupted
    expect(byId['c']?.status).toBe('interrupted')

    // canceled → interrupted
    expect(byId['d']?.status).toBe('interrupted')

    // All four are terminal — prune should remove them all
    pruneFinishedSessionSubagents('s1')
    expect(listFor('s1')).toHaveLength(0)
  })

  // The backend completes subagents with status "timeout" (hard child timeout,
  // delegation.child_timeout_seconds) and no summary — synthesize the reason
  // so the failed row explains itself instead of rendering as a bare failure.
  it('maps backend timeout status to a terminal failure with a synthesized reason', () => {
    upsertSubagent('s1', { goal: 'scan files', status: 'running', subagent_id: 't1', task_index: 0 })
    upsertSubagent(
      's1',
      { status: 'timeout', subagent_id: 't1', task_index: 0, duration_seconds: 612.3 },
      false,
      'subagent.complete'
    )

    const item = listFor('s1')[0]
    expect(item?.status).toBe('failed')
    expect(item?.durationSeconds).toBe(612.3)
    expect(item?.summary).toContain('612.3')

    // A timed-out row must be pruned at the next message.start boundary like
    // any other finished row — it must not linger as a live spinner.
    pruneFinishedSessionSubagents('s1')
    expect(listFor('s1')).toHaveLength(0)
  })

  // Fail-closed guard: subagent.complete is terminal by definition, so an
  // unrecognized status on it must not resurrect a row as 'running'. Live
  // events keep the lenient fallback (a status we don't know is still active).
  it('fails closed on unrecognized completion statuses but stays lenient for live events', () => {
    upsertSubagent('s1', { goal: 'scan files', status: 'running', subagent_id: 'u1', task_index: 0 })
    upsertSubagent(
      's1',
      { status: 'some_future_terminal_status', subagent_id: 'u1', task_index: 0 },
      false,
      'subagent.complete'
    )
    expect(listFor('s1')[0]?.status).toBe('failed')
    expect(activeSubagentCount(listFor('s1'))).toBe(0)

    upsertSubagent('s1', { goal: 'scan files', status: 'running', subagent_id: 'u2', task_index: 1 })
    upsertSubagent(
      's1',
      { status: 'some_future_live_status', subagent_id: 'u2', task_index: 1, text: 'still working' },
      false,
      'subagent.progress'
    )
    expect(listFor('s1')[1]?.status).toBe('running')
    expect(activeSubagentCount(listFor('s1'))).toBe(1)
  })

  // Folded in from PR #85995: a subagent.complete carrying a still-active
  // payload status ('running'/'queued') must also settle as failed — the
  // event itself is the source of truth that the child is done.
  it.each(['running', 'queued'] as const)(
    'treats a completion event with %s payload status as terminal failure',
    status => {
      upsertSubagent(
        's1',
        {
          goal: 'inconsistent completion',
          status: 'running',
          subagent_id: 'ic1',
          task_index: 0,
          tool_name: 'search_files'
        },
        true,
        'subagent.start'
      )
      upsertSubagent('s1', { status, subagent_id: 'ic1', task_index: 0 }, false, 'subagent.complete')

      const items = listFor('s1')
      expect(items[0]?.status).toBe('failed')
      expect(items[0]?.currentTool).toBeUndefined()
      expect(activeSubagentCount(items)).toBe(0)
    }
  )

  describe('continued runs', () => {
    const send = (type: string, p: SubagentPayload) =>
      upsertSubagent(
        'owner',
        { subagent_id: 'sa-1', ...p },
        type === 'subagent.start' || type === 'subagent.spawn_requested',
        type
      )
    const start = (delegation_id?: string, extra: SubagentPayload = {}) =>
      send('subagent.start', { status: 'running', ...(delegation_id ? { delegation_id } : {}), ...extra })
    const done = (delegation_id?: string, status = 'completed', extra: SubagentPayload = {}) =>
      send('subagent.complete', { status, ...(delegation_id ? { delegation_id } : {}), ...extra })
    const snap = (...rows: SubagentPayload[]) =>
      reconcileSubagentSnapshot(
        'owner',
        rows.map(r => ({ subagent_id: 'sa-1', status: 'running', ...r }))
      )
    const first = () => listFor('owner')[0]

    it.each([
      { prune: true, via: 'live' },
      { prune: true, via: 'list' },
      { prune: false, via: 'live' },
      { prune: false, via: 'list' }
    ] as const)('re-admits a continued run (prune=$prune, via=$via) and drops retired frames', ({ prune, via }) => {
      start('d1', { child_session_id: 'cs-1', goal: 'Pass 1' })
      done('d1', 'completed', { summary: 'Done 1' })
      if (prune) {
        pruneFinishedSessionSubagents('owner')
        start('d1')
        snap({ delegation_id: 'd1', started_at: 100 })
        expect(listFor('owner')).toEqual([])
      }

      if (via === 'live') {
        send('subagent.spawn_requested', { goal: 'Pass 1' })
        start('d2', { child_session_id: 'cs-1', goal: 'Pass 2' })
        send('subagent.tool', { delegation_id: 'd2', tool_name: 'read_file' })
      } else {
        snap({ delegation_id: 'd2', child_session_id: 'cs-1', goal: 'Pass 2', started_at: 200, last_tool: 'read_file' })
      }

      done('d1', 'completed', { summary: 'Old' })
      snap({ delegation_id: 'd1', started_at: 100 })
      expect(listFor('owner')).toHaveLength(1)
      expect(first()).toMatchObject({ delegationId: 'd2', sessionId: 'cs-1', status: 'running' })
      expect(first()?.stream.map(e => e.kind)).toEqual(['tool'])
      expect(first()?.summary).toBeUndefined()

      done('d2', 'completed', { summary: 'Done 2' })
      expect(first()).toMatchObject({ delegationId: 'd2', status: 'completed', summary: 'Done 2' })
    })

    it.each(['live', 'list'] as const)(
      'keeps the finished run outcome for its own card when a continued run (via=%s) reuses its id',
      via => {
        $settledSubagentsBySession.set({})
        start('d1', { goal: 'Pass 1', task_index: 0 })
        done('d1', 'completed', { summary: 'Done 1' })
        if (via === 'live') {
          start('d2', { goal: 'Pass 2', task_index: 0 })
        } else {
          snap({ delegation_id: 'd2', goal: 'Pass 2', started_at: 200, task_index: 0 })
        }
        expect(first()).toMatchObject({ delegationId: 'd2', status: 'running', taskIndex: 0 })
        expect($settledSubagentsBySession.get().owner).toMatchObject([
          { delegationId: 'd1', id: 'sa-1', status: 'completed' }
        ])

        done('d2', 'failed', { summary: 'Done 2' })
        pruneFinishedSessionSubagents('owner')
        expect(
          ($settledSubagentsBySession.get().owner ?? []).map(o => [o.delegationId, o.status])
        ).toEqual([
          ['d1', 'completed'],
          ['d2', 'failed']
        ])
      }
    )

    it('handles consecutive follow-ups, stop and failure outcomes, and rejects stale frames', () => {
      start('d1')
      done('d1')
      start('d2')
      done('d2', 'cancelled')
      expect(first()?.status).toBe('interrupted')

      start('d3')
      done('d1')
      done('d2', 'failed')
      expect(first()).toMatchObject({ delegationId: 'd3', status: 'running' })

      done('d3', 'failed', { summary: 'boom' })
      expect(first()).toMatchObject({ delegationId: 'd3', status: 'failed', summary: 'boom' })
    })

    it('resets per-run fields on supersede while keeping identity and monotonic heardAt', () => {
      const nowSpy = vi.spyOn(Date, 'now').mockReturnValue(10_000)
      start('d1', {
        parent_id: 'root',
        child_session_id: 'cs-1',
        model: 'm1',
        goal: 'G1',
        task_count: 4,
        task_index: 2
      })
      done('d1', 'completed', {
        duration_seconds: 12,
        input_tokens: 500,
        output_tokens: 200,
        tool_count: 3,
        files_read: ['a'],
        files_written: ['b'],
        summary: 'Old'
      })

      nowSpy.mockReturnValue(20_000)
      start('d2')
      expect(first()).toMatchObject({
        id: 'sa-1',
        parentId: 'root',
        sessionId: 'cs-1',
        delegationId: 'd2',
        model: 'm1',
        taskCount: 1,
        // Run-scoped: not d1's index 2. An unindexed frame gets the "no index" sentinel.
        taskIndex: -1,
        startedAt: 20_000,
        updatedAt: 20_000,
        filesRead: [],
        filesWritten: [],
        stream: []
      })
      for (const k of [
        'durationSeconds',
        'inputTokens',
        'outputTokens',
        'toolCount',
        'summary',
        'currentTool'
      ] as const) {
        expect(first()?.[k]).toBeUndefined()
      }

      done('d2', 'completed', { task_count: 3, task_index: 1 })
      snap({ delegation_id: 'd3', started_at: 5 })
      expect(first()).toMatchObject({
        delegationId: 'd3',
        taskCount: 1,
        taskIndex: -1,
        startedAt: 5_000,
        updatedAt: 5_000
      })
      expect(subagentListHeardAt(listFor('owner'))).toBe(20_000)
      nowSpy.mockRestore()
    })

    it.each([false, true])(
      'replaces an active run from a timed snapshot after a missed completion (timedPrev=%s)',
      timedPrev => {
        if (timedPrev) {
          snap({ delegation_id: 'd1', started_at: 100 })
        } else {
          start('d1')
        }
        send('subagent.tool', { delegation_id: 'd1', tool_name: 'read_file' })

        snap({ delegation_id: 'd2', started_at: 200 })
        expect(first()).toMatchObject({ delegationId: 'd2', status: 'running', startedAt: 200_000, stream: [] })
        expect(first()?.currentTool).toBeUndefined()

        send('subagent.tool', { delegation_id: 'd2', tool_name: 'terminal' })
        done('d1')
        expect(first()).toMatchObject({ delegationId: 'd2', status: 'running', currentTool: 'terminal' })

        done('d2', 'completed', { summary: 'Done 2' })
        expect(first()).toMatchObject({ delegationId: 'd2', status: 'completed', summary: 'Done 2' })
        expect(activeSubagentCount(listFor('owner'))).toBe(0)
      }
    )

    it('after a page reload, ignores late events and older or untimed snapshots from an earlier delegation', () => {
      $subagentsBySession.set({})
      snap({ delegation_id: 'd2', goal: 'Run 2', started_at: 200 })
      start('d1', { goal: 'Run 1' })
      send('subagent.tool', { delegation_id: 'd1', tool_name: 'read_file' })
      done('d1', 'completed', { summary: 'Old' })
      snap({ delegation_id: 'd1', started_at: 100 })
      snap({ delegation_id: 'd1' })
      expect(first()).toMatchObject({ delegationId: 'd2', goal: 'Run 2', status: 'running' })
      expect(first()?.summary).toBeUndefined()

      done('d2', 'completed', { summary: 'Done 2' })
      snap({ delegation_id: 'd1', started_at: 100 })
      snap({ delegation_id: 'd1', status: 'failed', started_at: 100 })
      expect(first()).toMatchObject({ delegationId: 'd2', status: 'completed', summary: 'Done 2' })

      $subagentsBySession.set({})
      start('d2')
      done('d1')
      snap({ delegation_id: 'd1' })
      expect(first()).toMatchObject({ delegationId: 'd2', status: 'running' })
    })

    it('preserves untagged legacy rows, fresh spawns, and nested grandchild spawn_requested', () => {
      start(undefined, { subagent_id: 'legacy' })
      done(undefined, 'completed', { subagent_id: 'legacy' })
      snap({ subagent_id: 'legacy' })
      expect(first()?.status).toBe('completed')
      pruneFinishedSessionSubagents('owner')
      snap({ subagent_id: 'legacy' })
      expect(listFor('owner')).toEqual([])

      start('d1', { subagent_id: 'old' })
      done('d1', 'completed', { subagent_id: 'old' })
      pruneFinishedSessionSubagents('owner')
      snap({ subagent_id: 'old' })
      expect(listFor('owner')).toEqual([])

      send('subagent.spawn_requested', { subagent_id: 'p' })
      start('dp', { subagent_id: 'p' })
      send('subagent.spawn_requested', { subagent_id: 'g', parent_id: 'p', delegation_id: 'dp' })
      start('dc', { subagent_id: 'g', parent_id: 'p' })
      done('dc', 'completed', { subagent_id: 'g' })
      expect(listFor('owner')).toMatchObject([
        { id: 'p', delegationId: 'dp', status: 'running' },
        { id: 'g', delegationId: 'dc', status: 'completed' }
      ])
    })

    it('lists and counts all 20 running subagents when 13 are continued and 7 are fresh', () => {
      const outcomes = ['completed', 'failed', 'interrupted'] as const
      for (let i = 0; i < 13; i++) {
        start(`d1-${i}`, { subagent_id: `c${i}` })
        done(`d1-${i}`, outcomes[i % 3], { subagent_id: `c${i}` })
        if (i === 6) {
          pruneFinishedSessionSubagents('owner')
        }
      }
      for (let i = 0; i < 7; i++) {
        start(`d2-${i}`, { subagent_id: `c${i}` })
      }
      snap(
        ...Array.from({ length: 13 }, (_, i) => ({
          subagent_id: `c${i}`,
          delegation_id: `d2-${i}`,
          started_at: 200 + i
        })),
        ...Array.from({ length: 7 }, (_, i) => ({
          subagent_id: `f${i}`,
          delegation_id: `df-${i}`,
          started_at: 300 + i
        }))
      )
      expect(listFor('owner')).toHaveLength(20)
      expect(activeSubagentCount(listFor('owner'))).toBe(20)
      expect(subagentsForPanel($subagentsBySession.get(), 'owner')).toHaveLength(20)
    })
  })
})
