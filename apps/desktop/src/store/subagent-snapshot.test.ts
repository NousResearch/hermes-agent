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
