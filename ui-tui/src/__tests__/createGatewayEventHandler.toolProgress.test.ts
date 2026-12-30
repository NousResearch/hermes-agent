import { beforeEach, describe, expect, it, vi } from 'vitest'

import { createGatewayEventHandler } from '../app/createGatewayEventHandler.js'
import { turnController } from '../app/turnController.js'
import { getTurnState } from '../app/turnStore.js'

const ref = <T>(current: T) => ({ current })

const buildCtx = () =>
  ({
    composer: { dequeue: () => undefined, queueEditRef: ref(null), sendQueued: vi.fn(), setInput: vi.fn() },
    gateway: { gw: { request: vi.fn(async () => null) }, rpc: vi.fn(async () => null) },
    session: { STARTUP_RESUME_ID: '', colsRef: ref(80), newSession: vi.fn(), resetSession: vi.fn(), setCatalog: vi.fn() },
    submission: { submitRef: ref(vi.fn()) },
    system: { bellOnComplete: false, sys: vi.fn() },
    transcript: { appendMessage: vi.fn(), panel: vi.fn(), setHistoryItems: vi.fn() },
    voice: { setProcessing: vi.fn(), setRecording: vi.fn(), setVoiceEnabled: vi.fn() }
  }) as any

describe('createGatewayEventHandler tool.progress', () => {
  beforeEach(() => turnController.fullReset())

  it('shows the latest progress on the call that reported it, as one plain line, until it finishes', () => {
    const onEvent = createGatewayEventHandler(buildCtx())
    const emit = (type: string, payload: any) => onEvent({ payload, type } as any)
    const shown = () => getTurnState().tools.map(tool => tool.progress)

    emit('tool.start', { name: 'mcp__ci__deploy', tool_id: 'a' })
    emit('tool.start', { name: 'mcp__ci__test', tool_id: 'b' })
    emit('tool.progress', { message: 'queued', name: 'mcp__ci__deploy', progress: 1, tool_id: 'a' })
    emit('tool.progress', { message: '\u001b[31mstep 2\nof 3', name: 'mcp__ci__deploy', percent: 66.7, progress: 2, tool_id: 'a' })
    expect(shown()).toEqual(['67% · step 2 of 3', undefined])

    emit('tool.complete', { name: 'mcp__ci__deploy', tool_id: 'a' })
    emit('tool.progress', { message: 'late', name: 'mcp__ci__deploy', progress: 3, tool_id: 'a' })
    expect(shown()).toEqual([undefined])
  })

  it('stays responsive when a server sends a huge message full of unterminated escapes', () => {
    const onEvent = createGatewayEventHandler(buildCtx())

    onEvent({ payload: { name: 'mcp__ci__deploy', tool_id: 'a' }, type: 'tool.start' } as any)
    // Stripped uncut, this message takes far longer than the test timeout.
    onEvent({
      payload: { message: `step 1${'\u001b]'.repeat(100_000)}`, name: 'mcp__ci__deploy', progress: 1, tool_id: 'a' },
      type: 'tool.progress'
    } as any)
    expect(getTurnState().tools.map(tool => tool.progress)).toEqual(['step 1'])
  })
})
