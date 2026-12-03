import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { createClientSessionState } from '@/lib/chat-runtime'

import { $liveWorkRoster } from './live-work-roster'
import { $sessions } from './session'
import { clearAllSessionStates, publishSessionState } from './session-states'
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
    $liveWorkRoster.set({})
    $sessions.set([])
    $subagentsBySession.set({})
  })

  afterEach(() => {
    clearAllSessionStates()
    $liveWorkRoster.set({})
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
})
