import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { REASONING_BUFFER_KEEP_CHARS, REASONING_BUFFER_MAX_CHARS, turnController } from '../app/turnController.js'
import { $turnState, getTurnState, resetTurnState } from '../app/turnStore.js'
import { patchUiState, resetUiState } from '../app/uiStore.js'
import { REASONING_PULSE_MS, STREAM_BATCH_MS } from '../config/timing.js'

describe('turnController reasoning batching, capping, and pulse deduplication', () => {
  beforeEach(() => {
    vi.useFakeTimers()
    resetUiState()
    resetTurnState()
    turnController.fullReset()
    patchUiState({ showReasoning: true, streaming: true })
  })

  afterEach(() => {
    turnController.fullReset()
    resetUiState()
    vi.useRealTimers()
  })

  it('batches streamSegments and reasoning updates across rapid reasoning.delta calls', () => {
    const writes: number[] = []
    const unlisten = $turnState.listen(() => writes.push(writes.length + 1))

    try {
      turnController.recordReasoningDelta('step 0 ')

      // First delta sets reasoningActive + reasoningStreaming once; segment sync waits for the batch timer.
      expect(writes).toHaveLength(1)
      expect(getTurnState().reasoningActive).toBe(true)
      expect(getTurnState().reasoningStreaming).toBe(true)
      expect(getTurnState().reasoning).toBe('')
      expect(getTurnState().streamSegments).toEqual([])

      for (let i = 1; i < 50; i++) {
        turnController.recordReasoningDelta(`step ${i} `)
      }

      // Subsequent deltas inside the batch window trigger zero store writes.
      expect(writes).toHaveLength(1)
      expect(getTurnState().streamSegments).toEqual([])

      vi.advanceTimersByTime(STREAM_BATCH_MS)

      // One combined flush writes reasoning, reasoningTokens, and streamSegments together.
      expect(writes).toHaveLength(2)
      const state = getTurnState()
      expect(state.reasoning).toContain('step 0 ')
      expect(state.reasoning).toContain('step 49 ')
      expect(state.streamSegments).toHaveLength(1)
      expect(state.streamSegments[0]).toMatchObject({
        isLiveReasoning: true,
        kind: 'trail',
        role: 'system',
        thinking: state.reasoning.trim()
      })
    } finally {
      unlisten()
    }
  })

  it('flushes and seals pending reasoning before message.delta without leaving a stale timer', () => {
    turnController.recordReasoningDelta('unflushed reasoning')
    expect(getTurnState().streamSegments).toEqual([])

    turnController.recordMessageDelta({ text: 'Hello' })

    const afterDelta = getTurnState()
    expect(afterDelta.reasoning).toBe('unflushed reasoning')
    expect(afterDelta.reasoningActive).toBe(false)
    expect(afterDelta.reasoningStreaming).toBe(false)
    expect(afterDelta.streamSegments).toHaveLength(1)
    expect(afterDelta.streamSegments[0]?.thinking).toBe('unflushed reasoning')
    expect(afterDelta.streamSegments[0]?.isLiveReasoning).toBeUndefined()

    // Advancing past STREAM_BATCH_MS must not resurrect isLiveReasoning or clobber the sealed segment.
    vi.advanceTimersByTime(STREAM_BATCH_MS * 2)
    expect(getTurnState().streamSegments[0]?.isLiveReasoning).toBeUndefined()
    expect(getTurnState().reasoningActive).toBe(false)
  })

  it('flushes and seals pending reasoning before tool.start, interim messages, and message.complete', () => {
    turnController.recordReasoningDelta('plan before tool')
    turnController.recordToolStart('tool-1', 'search', 'query')

    expect(getTurnState().streamSegments).toHaveLength(1)
    expect(getTurnState().streamSegments[0]?.thinking).toBe('plan before tool')
    expect(getTurnState().streamSegments[0]?.isLiveReasoning).toBeUndefined()
    expect(getTurnState().reasoningActive).toBe(false)

    // Second reasoning block interrupted immediately by message.complete before batch timer fires.
    turnController.recordReasoningDelta('plan before answer')
    const { finalMessages } = turnController.recordMessageComplete({ text: 'Done.' })

    expect(finalMessages.map(msg => msg.thinking).filter(Boolean)).toEqual(['plan before tool', 'plan before answer'])
    expect(finalMessages.at(-1)).toMatchObject({ role: 'assistant', text: 'Done.' })

    // Pending reasoning before an interim message lands ahead of the interim text.
    turnController.startMessage()
    turnController.recordReasoningDelta('plan before interim')
    turnController.recordInterimMessage('Working on it.')

    expect(getTurnState().streamSegments).toHaveLength(2)
    expect(getTurnState().streamSegments[0]?.thinking).toBe('plan before interim')
    expect(getTurnState().streamSegments[0]?.isLiveReasoning).toBeUndefined()
    expect(getTurnState().streamSegments[1]).toMatchObject({ role: 'assistant', text: 'Working on it.' })
  })

  it('preserves unflushed reasoning when a turn is interrupted mid-batch', async () => {
    const appended: { thinking?: string }[] = []

    turnController.startMessage()
    turnController.recordReasoningDelta('interrupted reasoning')
    expect(getTurnState().streamSegments).toEqual([])

    await turnController.interruptTurn({
      appendMessage: msg => appended.push(msg),
      gw: { request: async <T = unknown>() => ({ status: 'interrupted' }) as T },
      sid: 'sess-1',
      sys: vi.fn()
    })

    expect(appended.map(msg => msg.thinking).filter(Boolean)).toEqual(['interrupted reasoning'])
    expect(getTurnState().streamSegments).toEqual([])
  })

  it('caps activeReasoningText consistently with reasoningText at 80k -> 60k chars', () => {
    const head = 'a'.repeat(50_000)
    const tail = 'b'.repeat(35_000)

    turnController.recordReasoningDelta(head)
    expect(turnController.reasoningText.length).toBe(50_000)

    turnController.recordReasoningDelta(tail)
    vi.advanceTimersByTime(STREAM_BATCH_MS)

    const expected = `${'a'.repeat(REASONING_BUFFER_KEEP_CHARS - tail.length)}${tail}`
    expect(expected.length).toBe(REASONING_BUFFER_KEEP_CHARS)
    expect(turnController.reasoningText.length).toBe(REASONING_BUFFER_KEEP_CHARS)
    expect(turnController.reasoningText).toBe(expected)

    const segmentThinking = getTurnState().streamSegments[0]?.thinking
    expect(segmentThinking?.length).toBe(REASONING_BUFFER_KEEP_CHARS)
    expect(segmentThinking).toBe(expected)

    // Additional deltas stay bounded below REASONING_BUFFER_MAX_CHARS.
    const extra = 'c'.repeat(25_000)
    turnController.recordReasoningDelta(extra)
    vi.advanceTimersByTime(STREAM_BATCH_MS)

    expect(turnController.reasoningText.length).toBeLessThanOrEqual(REASONING_BUFFER_MAX_CHARS)
    expect(turnController.reasoningText.length).toBe(REASONING_BUFFER_KEEP_CHARS)
    expect(getTurnState().streamSegments[0]?.thinking?.length).toBe(REASONING_BUFFER_KEEP_CHARS)
    expect(getTurnState().streamSegments[0]?.thinking?.endsWith(extra)).toBe(true)
  })

  it('skips redundant patchTurnState writes in pulseReasoningStreaming while refreshing the idle timer', () => {
    let writes = 0
    const unlisten = $turnState.listen(() => {
      writes += 1
    })

    try {
      turnController.pulseReasoningStreaming()
      expect(writes).toBe(1)
      expect(getTurnState().reasoningActive).toBe(true)
      expect(getTurnState().reasoningStreaming).toBe(true)

      // Halfway through the pulse window, re-pulsing skips store writes and resets the idle timer.
      vi.advanceTimersByTime(REASONING_PULSE_MS - 100)
      turnController.pulseReasoningStreaming()
      turnController.pulseReasoningStreaming()
      expect(writes).toBe(1)

      // Past the original deadline, streaming is still active because the timer was refreshed.
      vi.advanceTimersByTime(200)
      expect(getTurnState().reasoningStreaming).toBe(true)
      expect(writes).toBe(1)

      // Letting the refreshed timer expire drops reasoningStreaming once.
      vi.advanceTimersByTime(REASONING_PULSE_MS)
      expect(getTurnState().reasoningActive).toBe(true)
      expect(getTurnState().reasoningStreaming).toBe(false)
      expect(writes).toBe(2)

      // Next pulse after idle writes once to re-enable reasoningStreaming.
      turnController.pulseReasoningStreaming()
      expect(getTurnState().reasoningStreaming).toBe(true)
      expect(writes).toBe(3)
    } finally {
      unlisten()
    }
  })
})
