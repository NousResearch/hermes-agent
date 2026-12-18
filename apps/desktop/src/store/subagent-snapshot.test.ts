import { afterEach, expect, it } from 'vitest'

import { $subagentsBySession, reconcileSubagentSnapshot, upsertSubagent } from './subagents'

afterEach(() => $subagentsBySession.set({}))
it('hydrates last tool activity without claiming it is active and preserves stream history on refresh', () => {
  const child = {
    subagent_id: 'worker',
    goal: 'Actual worker',
    status: 'running',
    started_at: 1001,
    last_tool: 'read_file'
  }

  reconcileSubagentSnapshot('owner', [child])
  const first = $subagentsBySession.get().owner
  expect(first[0].stream).toMatchObject([{ kind: 'tool', text: 'Read File' }])
  expect(first[0].currentTool).toBeUndefined()
  expect(first[0].startedAt).toBe(child.started_at * 1000)
  reconcileSubagentSnapshot('owner', [child])
  expect($subagentsBySession.get().owner).toBe(first)
  upsertSubagent('other', { subagent_id: 'worker', goal: 'Other owner' })
  const other = $subagentsBySession.get().other
  upsertSubagent('owner', { subagent_id: 'worker', text: 'New progress' }, false, 'subagent.progress')
  const stream = $subagentsBySession.get().owner[0].stream
  reconcileSubagentSnapshot('owner', [child])
  expect($subagentsBySession.get().owner[0].stream).toBe(stream)
  reconcileSubagentSnapshot('owner', [])
  expect($subagentsBySession.get().owner).toEqual([])
  expect($subagentsBySession.get().other).toBe(other)
})
it('restores a stopped child beside a running sibling of the same unit after a reload', () => {
  // The live roster row carries the unit id and its own child session but no task index (a fresh renderer
  // defaults it to 0); it must not claim the stopped child's durable task-0 slot.
  reconcileSubagentSnapshot(
    'owner',
    [
      {
        subagent_id: 'sa-b',
        goal: 'Index the archive',
        status: 'running',
        delegation_id: 'deleg_1',
        child_session_id: 'sess-b'
      }
    ],
    [
      {
        delegation_id: 'deleg_1',
        task_index: 0,
        goal: 'Write the reports',
        status: 'interrupted',
        child_session_id: 'sess-a',
        stop_receipt: { succeeded: 1, failed: 0, skipped: 1, unknown: 1, calls: [] }
      }
    ]
  )

  const rows = $subagentsBySession.get().owner
  expect(rows.map(row => [row.goal, row.status, row.sessionId])).toEqual([
    ['Index the archive', 'running', 'sess-b'],
    ['Write the reports', 'interrupted', 'sess-a']
  ])
  // The same durable row again (next poll) is not added twice.
  reconcileSubagentSnapshot(
    'owner',
    [
      {
        subagent_id: 'sa-b',
        goal: 'Index the archive',
        status: 'running',
        delegation_id: 'deleg_1',
        child_session_id: 'sess-b'
      }
    ],
    [
      {
        delegation_id: 'deleg_1',
        task_index: 0,
        goal: 'Write the reports',
        status: 'interrupted',
        child_session_id: 'sess-a'
      }
    ]
  )
  expect($subagentsBySession.get().owner).toHaveLength(2)
})
