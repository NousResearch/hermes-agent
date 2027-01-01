import type { GatewayEvent } from '@hermes/shared'
import { act, cleanup } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { ClientSessionState } from '@/app/types'
import { toolDraftingLabel } from '@/components/assistant-ui/tool/run-summary'
import { createClientSessionState } from '@/lib/chat-runtime'
import { $draftingToolSessions } from '@/store/tool-drafting'

import { type MessageStreamHarness, renderMessageStream } from './test-harness'

const SID = 'session-1'
const OTHER_SID = 'session-2'

// Module-scoped so a test can seed session state (e.g. interrupted) before the
// handler reads it — `sessionInterrupted` resolves against this map.
const sessionStates = new Map<string, ClientSessionState>()
let stream: MessageStreamHarness

function mountStream() {
  stream = renderMessageStream(SID, { states: sessionStates })
}

function emit(type: GatewayEvent['type'], payload: GatewayEvent['payload'] = {}, sessionId = SID) {
  act(() => stream.handleEvent({ payload, session_id: sessionId, type }))
}

function draftedTool(sessionId = SID) {
  return $draftingToolSessions.get()[sessionId]?.name
}

describe('drafting-tool label lifecycle', () => {
  beforeEach(() => {
    sessionStates.clear()
    $draftingToolSessions.set({})
  })

  afterEach(() => {
    cleanup()
    sessionStates.clear()
    $draftingToolSessions.set({})
    vi.restoreAllMocks()
  })

  it('names the tool the model is drafting', () => {
    mountStream()

    emit('tool.generating', { name: 'write_file' })

    expect(draftedTool()).toBe('write_file')
  })

  it('adds what the call is about without restarting the wait, and drops it for the next call', () => {
    mountStream()
    emit('tool.generating', { name: 'write_file' })
    const { since } = $draftingToolSessions.get()[SID]!

    emit('tool.generating', { detail: 'report.md', name: 'write_file' })
    expect($draftingToolSessions.get()[SID]).toEqual({ detail: 'report.md', name: 'write_file', since })
    expect(toolDraftingLabel('write_file', 'report.md')).toBe('Preparing edit… report.md')

    emit('tool.generating', { name: 'write_file' })
    expect($draftingToolSessions.get()[SID]?.detail).toBeUndefined()
  })

  // The label used to be retired only by the events that mean "this tool ran".
  // A tool can be abandoned without ever reaching `tool.start` — a mid-stream
  // retry drops a partial call, a guardrail-blocked tool skips the lifecycle
  // callbacks — and the name then sat on screen for the rest of the turn.
  it.each([
    ['reasoning.delta', { text: 'reconsidering' }],
    ['thinking.delta', { text: 'pondering...' }],
    ['message.delta', { text: 'moving on' }],
    ['message.complete', { text: 'All done.' }],
    ['tool.start', { name: 'terminal', tool_id: 'tool-1' }],
    ['error', { message: 'boom' }]
  ] as const)('retires the label when %s proves the model moved on', (type, payload) => {
    mountStream()
    emit('tool.generating', { name: 'write_file' })

    emit(type, payload)

    expect(draftedTool()).toBeUndefined()
  })

  it('holds the label from the end of the arguments until the tool starts', () => {
    mountStream()
    emit('tool.generating', { name: 'terminal' })

    // When the reply ends, before the tool starts, the gateway clears its spinner and closes the text above the call.
    emit('thinking.delta', { text: '' })
    emit('message.delta', { text: null })
    expect(draftedTool()).toBe('terminal')

    emit('tool.start', { name: 'terminal', tool_id: 'tool-1' })
    expect(draftedTool()).toBeUndefined()
  })

  it('leaves another session’s label alone', () => {
    mountStream()
    emit('tool.generating', { name: 'patch' }, OTHER_SID)
    emit('tool.generating', { name: 'write_file' })

    emit('message.delta', { text: 'moving on' })

    expect(draftedTool()).toBeUndefined()
    expect(draftedTool(OTHER_SID)).toBe('patch')
  })

  // A stopped turn can still emit a frame or two before the backend notices.
  it('ignores a tool announced after the user hit stop', () => {
    sessionStates.set(SID, { ...createClientSessionState(), interrupted: true })
    mountStream()

    emit('tool.generating', { name: 'write_file' })

    expect(draftedTool()).toBeUndefined()
  })
})
