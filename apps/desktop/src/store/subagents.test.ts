import { beforeEach, describe, expect, it, vi } from 'vitest'

import {
  $subagentsBySession,
  activeSubagentCount,
  buildSubagentTree,
  clearSessionSubagents,
  failedSubagentCount,
  isTerminalSubagentCompletion,
  pruneDelegateFallbackSubagents,
  pruneFinishedSessionSubagents,
  reconcileSubagentSnapshot,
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

  it('an inactive session keeps only its live rows in the panel scope', () => {
    upsertSubagent('past', { goal: 'history', status: 'completed', subagent_id: 'h', task_index: 0 })
    upsertSubagent('past', { goal: 'still running', status: 'running', subagent_id: 'live', task_index: 1 })

    expect(subagentsForPanel($subagentsBySession.get(), 'other').map(item => item.id)).toEqual(['live'])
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

  // Companion test: after prune, a late `subagent.complete` event for a
  // surviving live row must still be accepted by upsertSubagent (the wipe
  // path previously silently dropped these).
  it('surviving live subagents still accept createIfMissing=false completion', () => {
    upsertSubagent('s1', { goal: 'live', status: 'running', subagent_id: 'live', task_index: 0 })

    pruneFinishedSessionSubagents('s1')

    upsertSubagent(
      's1',
      { status: 'completed', subagent_id: 'live', task_index: 0, summary: 'finished later' },
      false,
      'subagent.complete'
    )

    const item = listFor('s1')[0]
    expect(item?.status).toBe('completed')
    expect(item?.summary).toBe('finished later')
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

  // Folded in from PR #80045 (#80018): a late progress event must not revive
  // the spinner after a terminal completion — the row stays settled.
  it('does not regress to running when a late running event arrives after timeout', () => {
    upsertSubagent('s1', { goal: 'task', status: 'running', subagent_id: 'late1', task_index: 0 })
    upsertSubagent(
      's1',
      { goal: 'task', status: 'timeout', subagent_id: 'late1', summary: 'Timed out', task_index: 0 },
      true,
      'subagent.complete'
    )
    upsertSubagent('s1', { goal: 'task', status: 'running', subagent_id: 'late1', task_index: 0, text: 'late' })

    expect(listFor('s1')[0]?.status).toBe('failed')
  })

  it('allows continued subagent runs reusing subagent_id with a new delegation_id after prune and drops stale frames from the retired batch', () => {
    upsertSubagent(
      'owner',
      {
        subagent_id: 'sa-1',
        delegation_id: 'd1',
        child_session_id: 'child-s1',
        goal: 'Implement feature',
        status: 'running',
        task_index: 0
      },
      true,
      'subagent.start'
    )
    upsertSubagent(
      'owner',
      {
        subagent_id: 'sa-1',
        delegation_id: 'd1',
        status: 'completed',
        summary: 'First pass complete',
        task_index: 0
      },
      false,
      'subagent.complete'
    )
    pruneFinishedSessionSubagents('owner')
    expect(listFor('owner')).toHaveLength(0)

    // Stale frame from retired delegation d1 must stay blocked.
    upsertSubagent(
      'owner',
      {
        subagent_id: 'sa-1',
        delegation_id: 'd1',
        status: 'running',
        tool_name: 'read_file'
      },
      true,
      'subagent.start'
    )
    expect(listFor('owner')).toHaveLength(0)

    // Continuation batch d2 on the same subagent_id must be accepted and stream live tools.
    upsertSubagent(
      'owner',
      {
        subagent_id: 'sa-1',
        delegation_id: 'd2',
        child_session_id: 'child-s1',
        goal: 'Follow-up pass',
        status: 'queued',
        task_index: 0
      },
      true,
      'subagent.spawn_requested'
    )
    upsertSubagent(
      'owner',
      {
        subagent_id: 'sa-1',
        delegation_id: 'd2',
        status: 'running',
        tool_name: 'read_file',
        tool_preview: 'src/store/subagents.ts'
      },
      false,
      'subagent.tool'
    )

    // Delayed completion from d1 must not corrupt live run d2.
    upsertSubagent(
      'owner',
      {
        subagent_id: 'sa-1',
        delegation_id: 'd1',
        status: 'completed',
        summary: 'Old summary'
      },
      false,
      'subagent.complete'
    )

    const items = listFor('owner')
    expect(items).toHaveLength(1)
    expect(items[0]?.delegationId).toBe('d2')
    expect(items[0]?.status).toBe('running')
    expect(items[0]?.currentTool).toBe('read_file')
    expect(items[0]?.summary).toBeUndefined()
  })

  it('supersedes an unpruned terminal row on upsertSubagent when the same subagent_id continues with a new delegation_id', () => {
    upsertSubagent(
      'owner',
      {
        subagent_id: 'sa-1',
        delegation_id: 'd1',
        child_session_id: 'child-s1',
        goal: 'First pass',
        status: 'running',
        tool_name: 'read_file',
        task_index: 0
      },
      true,
      'subagent.start'
    )
    upsertSubagent(
      'owner',
      {
        subagent_id: 'sa-1',
        delegation_id: 'd1',
        status: 'completed',
        summary: 'Done 1',
        task_index: 0
      },
      false,
      'subagent.complete'
    )

    // Continuation starts in the same parent turn before pruning.
    upsertSubagent(
      'owner',
      {
        subagent_id: 'sa-1',
        delegation_id: 'd2',
        child_session_id: 'child-s1',
        goal: 'Follow-up pass',
        status: 'running',
        task_index: 0
      },
      true,
      'subagent.start'
    )

    let items = listFor('owner')
    expect(items).toHaveLength(1)
    expect(items[0]?.status).toBe('running')
    expect(items[0]?.delegationId).toBe('d2')
    expect(items[0]?.summary).toBeUndefined()
    expect(items[0]?.stream).toEqual([])

    // Delayed completion from d1 must be ignored while d2 is active.
    upsertSubagent(
      'owner',
      {
        subagent_id: 'sa-1',
        delegation_id: 'd1',
        status: 'completed',
        summary: 'Stale summary',
        task_index: 0
      },
      false,
      'subagent.complete'
    )
    expect(listFor('owner')[0]?.status).toBe('running')
    expect(listFor('owner')[0]?.summary).toBeUndefined()

    // d2's own completion transitions the row cleanly.
    upsertSubagent(
      'owner',
      {
        subagent_id: 'sa-1',
        delegation_id: 'd2',
        status: 'completed',
        summary: 'Done 2',
        task_index: 0
      },
      false,
      'subagent.complete'
    )
    items = listFor('owner')
    expect(items[0]?.status).toBe('completed')
    expect(items[0]?.delegationId).toBe('d2')
    expect(items[0]?.summary).toBe('Done 2')
  })

  it('supersedes an unpruned terminal row on reconcileSubagentSnapshot when the same subagent_id continues with a new delegation_id', () => {
    upsertSubagent(
      'owner',
      {
        subagent_id: 'sa-1',
        delegation_id: 'd1',
        goal: 'First pass',
        status: 'completed',
        summary: 'Done 1',
        task_index: 0
      },
      true,
      'subagent.complete'
    )

    reconcileSubagentSnapshot('owner', [
      {
        subagent_id: 'sa-1',
        delegation_id: 'd2',
        child_session_id: 'child-s1',
        goal: 'Follow-up pass',
        status: 'running',
        started_at: 1_700_000_500,
        last_tool: 'read_file',
        task_index: 0
      }
    ])

    const items = listFor('owner')
    expect(items).toHaveLength(1)
    expect(items[0]?.status).toBe('running')
    expect(items[0]?.delegationId).toBe('d2')
    expect(items[0]?.summary).toBeUndefined()
    expect(items[0]?.startedAt).toBe(1_700_000_500_000)
    expect(items[0]?.stream.map(e => e.kind)).toEqual(['tool'])
  })

  it('does not reopen completed subagent rows from bare legacy snapshots without a new delegation_id', () => {
    upsertSubagent(
      'owner',
      {
        subagent_id: 'sa-legacy',
        delegation_id: 'd1',
        goal: 'Old task',
        status: 'completed',
        summary: 'Done'
      },
      true,
      'subagent.complete'
    )
    pruneFinishedSessionSubagents('owner')

    reconcileSubagentSnapshot('owner', [{ subagent_id: 'sa-legacy', goal: 'Old task', status: 'running' }])
    expect(listFor('owner')).toHaveLength(0)
  })
})
