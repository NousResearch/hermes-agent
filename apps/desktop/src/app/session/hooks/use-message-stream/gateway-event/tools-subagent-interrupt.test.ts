// @vitest-environment jsdom
import { type GatewayEvent } from '@hermes/shared'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $subagentsBySession, clearSessionSubagents } from '@/store/subagents'

import { handleToolEvent } from './tools'
import type { GatewayEventContext } from './types'

// #75505 root cause 2: a Stop interrupts the parent TURN, not the children.
// A delegation finishing in the background fires `subagent.complete` after the
// interrupt; the SUBAGENT_EVENT_TYPES guard dropped it and the row spun
// 'running' forever. Terminal completions must land; live progress must not.
const sid = 'stopped-session'

function subagentEvent(type: string, payload: Record<string, unknown>, seq = 1): GatewayEvent {
  return { type, session_id: sid, seq, payload } as GatewayEvent
}

function deliver(event: GatewayEvent, interrupted: boolean) {
  const nativeSubagentSessionsRef = { current: new Set<string>([sid]) }

  return handleToolEvent({
    event,
    payload: event.payload,
    sessionId: sid,
    occurredAt: 1,
    isActiveEvent: false,
    deps: {
      flushQueuedDeltas: vi.fn(),
      nativeSubagentSessionsRef,
      sessionInterrupted: () => interrupted,
      updateSessionState: vi.fn(),
      upsertToolCall: vi.fn()
    }
  } as unknown as GatewayEventContext)
}

describe('subagent events across an interrupted session', () => {
  beforeEach(() => {
    deliver(
      subagentEvent('subagent.start', { status: 'running', subagent_id: 'sa-1', goal: 'audit files', task_index: 0 }),
      false
    )
  })

  afterEach(() => {
    clearSessionSubagents(sid)
    $subagentsBySession.set({})
  })

  it('keeps the fifth tool live through its batch summary without replaying it after a clear', () => {
    const child = {
      subagent_id: 'sa-1',
      child_session_id: 'child',
      goal: 'audit files',
      task_count: 1,
      task_index: 0,
      tool_count: 5
    }
    const worker = () => $subagentsBySession.get()[sid][0]
    const summary = subagentEvent(
      'subagent.progress',
      { ...child, text: '🔀 read_file, search_files, read_file, search_files, terminal' },
      7
    )

    const tool = { ...child, tool_name: 'terminal', text: 'input', tool_preview: 'input' }
    deliver(subagentEvent('subagent.tool', tool, 6), false)
    expect(worker().currentTool).toBe('terminal')
    deliver(summary, false)
    expect(worker().stream.at(-1)?.kind).toBe('progress')
    expect(worker().currentTool).toBe('terminal')

    deliver(subagentEvent('subagent.progress', { ...child, current_tool: null }, 8), false)
    expect(worker().currentTool).toBeUndefined()
    deliver({ ...summary, replayed: true }, false)
    expect(worker().currentTool).toBeUndefined()
  })

  it('a terminal subagent.complete still lands after Stop instead of leaving the row running forever', () => {
    deliver(
      subagentEvent('subagent.complete', { status: 'completed', subagent_id: 'sa-1', summary: 'done', task_index: 0 }),
      true
    )

    const row = $subagentsBySession.get()[sid]?.[0]
    expect(row?.status).toBe('completed')
    expect(row?.summary).toBe('done')
  })

  it('live progress and non-terminal completions stay suppressed after Stop', () => {
    deliver(
      subagentEvent('subagent.progress', {
        status: 'running',
        subagent_id: 'sa-1',
        text: 'still going',
        task_index: 0
      }),
      true
    )
    deliver(subagentEvent('subagent.complete', { status: 'running', subagent_id: 'sa-1', task_index: 0 }), true)

    const row = $subagentsBySession.get()[sid]?.[0]
    expect(row?.status).toBe('running')
    expect(row?.stream).toHaveLength(0)
  })

  it('a completion carrying no status stays behind the interrupted guard (fail closed, no zombie repaint)', () => {
    deliver(subagentEvent('subagent.complete', { subagent_id: 'sa-1', task_index: 0 }), true)

    // A payload without a recognized terminal status is not trusted past the
    // interrupt; the pane-gated subagent.list reconcile remains its fallback.
    expect($subagentsBySession.get()[sid]?.[0]?.status).toBe('running')
  })
})
