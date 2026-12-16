import { afterEach, expect, it } from 'vitest'

import {
  $subagentsBySession,
  pruneFinishedSessionSubagents,
  reconcileSubagentSnapshot,
  upsertSubagent
} from './subagents'

afterEach(() => $subagentsBySession.set({}))

it.each(['roster', 'start'])('accepts a resumed child via %s without replaying its previous run', source => {
  const first = { subagent_id: 'worker', delegation_id: 'original', started_at: 10, last_tool: 'read_file' }
  const second = { subagent_id: 'worker', delegation_id: 'resumed' }
  const rows = () => $subagentsBySession.get().owner
  reconcileSubagentSnapshot('owner', [first])
  upsertSubagent('owner', { ...first, status: 'completed' }, false, 'subagent.complete', 20)
  if (source === 'roster') {
    pruneFinishedSessionSubagents('owner')
    reconcileSubagentSnapshot('owner', [{ ...second, started_at: 30, current_tool: 'terminal' }])
  } else {
    upsertSubagent('owner', second, true, 'subagent.start', 30)
    expect(rows()[0].stream).toEqual([])
    upsertSubagent('owner', { ...second, tool_name: 'terminal' }, false, 'subagent.tool', 31)
  }

  expect(rows()).toMatchObject([
    { delegationId: 'resumed', status: 'running', currentTool: 'terminal', startedAt: 30000 }
  ])
  expect(rows()[0].stream).not.toContainEqual(expect.objectContaining({ text: 'Read File' }))
  const resumed = rows()
  upsertSubagent('owner', first, true, 'subagent.start', 10)
  upsertSubagent('owner', { ...first, status: 'completed' }, false, 'subagent.complete', 20)
  reconcileSubagentSnapshot('owner', [first])
  expect(rows()).toBe(resumed)

  upsertSubagent('owner', { ...second, status: 'completed' }, false, 'subagent.complete', 40)
  pruneFinishedSessionSubagents('owner')
  reconcileSubagentSnapshot('owner', [second, first])
  expect(rows()).toEqual([])
})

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

it('restores a held call, clears it between calls and never counts the poll as activity', () => {
  const child = { subagent_id: 'a', started_at: 1000, last_tool: 'terminal', last_activity_at: 1015 }
  const worker = () => $subagentsBySession.get().owner[0]
  reconcileSubagentSnapshot('owner', [{ ...child, current_tool: 'terminal' }])
  expect(worker()).toMatchObject({ currentTool: 'terminal', updatedAt: 1015000 })
  reconcileSubagentSnapshot('owner', [{ ...child, current_tool: null }])
  expect(worker().currentTool).toBeUndefined()
  expect(worker().updatedAt).toBe(1015000)
  reconcileSubagentSnapshot('owner', [{ ...child, current_tool: 'terminal(unsafe args)' }])
  expect(worker().currentTool).toBeUndefined()
  upsertSubagent('owner', { subagent_id: 'a', tool_name: 'terminal' }, false, 'subagent.tool')
  upsertSubagent('owner', { subagent_id: 'a', text: 'private' }, false, 'subagent.thinking')
  expect(worker().currentTool).toBeUndefined()
})
