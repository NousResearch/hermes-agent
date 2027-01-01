import { beforeEach, describe, expect, it } from 'vitest'

import { turnController } from '../app/turnController.js'
import { getTurnState, resetTurnState } from '../app/turnStore.js'
import { patchUiState, resetUiState } from '../app/uiStore.js'
import type { Msg } from '../types.js'

describe('turnController reasoning visibility (#22894)', () => {
  beforeEach(() => {
    resetUiState()
    resetTurnState()
    turnController.fullReset()
  })

  describe('display.show_reasoning = false', () => {
    beforeEach(() => {
      patchUiState({ showReasoning: false, streaming: true })
    })

    it('does not store streamed <think> content into turn state on flush', () => {
      turnController.startMessage()
      turnController.recordMessageDelta({ text: '<think>secret plan</think>visible reply' })
      turnController.flushStreamingSegment()

      expect(getTurnState().reasoning).toBe('')
      expect(getTurnState().reasoningTokens).toBe(0)
      expect(turnController.reasoningText).toBe('')
    })

    it('does not emit thinking when payload.text carries <think> tags', () => {
      turnController.startMessage()
      const result = turnController.recordMessageComplete({ text: '<think>secret plan</think>visible reply' })

      expect(result.finalText).toBe('visible reply')
      expect(result.finalMessages).toHaveLength(1)
      expect(result.finalMessages[0]).toMatchObject({ role: 'assistant', text: 'visible reply' })
      expect(result.finalMessages[0]?.thinking).toBeUndefined()
      expect(result.finalMessages[0]?.thinkingTokens).toBeUndefined()
    })

    it('drops payload.reasoning on message.complete', () => {
      turnController.startMessage()

      const result = turnController.recordMessageComplete({
        reasoning: 'gateway sent reasoning anyway',
        text: 'visible reply'
      })

      expect(result.finalMessages).toHaveLength(1)
      expect(result.finalMessages[0]).toMatchObject({ role: 'assistant', text: 'visible reply' })
      expect(result.finalMessages[0]?.thinking).toBeUndefined()
    })

    it('does not emit thinking when payload.rendered carries <think> tags', () => {
      turnController.startMessage()
      const result = turnController.recordMessageComplete({ rendered: '<think>secret plan</think>visible reply' })

      expect(result.finalText).toBe('visible reply')
      expect(result.finalMessages).toHaveLength(1)
      expect(result.finalMessages[0]).toMatchObject({ role: 'assistant', text: 'visible reply' })
      expect(result.finalMessages[0]?.thinking).toBeUndefined()
      expect(result.finalMessages[0]?.thinkingTokens).toBeUndefined()
    })

    it('redacts reasoning trail segments committed before reasoning display is toggled off', () => {
      turnController.startMessage()
      patchUiState({ showReasoning: true })
      turnController.recordMessageDelta({ text: '<think>earlier visible reasoning</think>partial reply' })
      turnController.flushStreamingSegment()

      patchUiState({ showReasoning: false })
      const result = turnController.recordMessageComplete({ text: 'final visible reply' })

      expect(result.finalMessages.map(msg => msg.text)).toEqual(['partial reply', 'final visible reply'])
      expect(result.finalMessages.every(msg => msg.thinking === undefined)).toBe(true)
      expect(result.finalMessages.every(msg => msg.thinkingTokens === undefined)).toBe(true)
    })

    it('keeps interim dedupe aligned after a redacted segment is dropped', () => {
      turnController.startMessage()
      patchUiState({ showReasoning: true })
      turnController.recordReasoningDelta('live reasoning')

      turnController.recordMessageDelta({ text: 'interim reply' })
      turnController.recordInterimMessage('interim reply')

      turnController.recordMessageDelta({ text: 'post interim chunk' })
      turnController.flushStreamingSegment()

      patchUiState({ showReasoning: false })
      const result = turnController.recordMessageComplete({ text: 'post interim chunk\n\nfinal answer' })

      // The reasoning-only segment is dropped, so the interim boundary has to
      // shift with it — otherwise the post-interim segment escapes dedupe and
      // its text renders twice.
      expect(result.finalText).toBe('final answer')
      expect(result.finalMessages.map(msg => msg.text)).toEqual(['interim reply', 'post interim chunk', 'final answer'])
      expect(result.finalMessages.every(msg => msg.thinking === undefined)).toBe(true)
    })

    it('keeps MoA reference segments when reasoning is toggled off mid-turn', () => {
      turnController.startMessage()
      patchUiState({ showReasoning: true })
      turnController.recordReasoningDelta('live reasoning')
      turnController.recordMoaReference('model-a', 'reference output')

      patchUiState({ showReasoning: false })
      const result = turnController.recordMessageComplete({ text: 'final reply' })

      const thinkingSegments = result.finalMessages.filter(msg => msg.thinking)

      expect(thinkingSegments).toHaveLength(1)
      expect(thinkingSegments[0]?.thinking).toContain('Reference — model-a')
      expect(thinkingSegments[0]?.thinking).not.toContain('live reasoning')
    })

    it('keeps tool images when reasoning is toggled off mid-turn', () => {
      turnController.startMessage()
      patchUiState({ showReasoning: true })
      turnController.recordReasoningDelta('live reasoning')
      turnController.pushImageSegment('/tmp/shot.png', 'tool-1')

      patchUiState({ showReasoning: false })
      const result = turnController.recordMessageComplete({ text: 'final reply' })

      expect(result.finalMessages.map(msg => msg.kind)).toEqual(['image', undefined])
      expect(result.finalMessages[0]?.images).toEqual(['/tmp/shot.png'])
      expect(result.finalMessages.every(msg => msg.thinking === undefined)).toBe(true)
    })

    it('redacts committed and inline reasoning on interrupt, including the late reply', async () => {
      const appended: Msg[] = []

      turnController.startMessage()
      patchUiState({ showReasoning: true })
      turnController.recordReasoningDelta('live reasoning')
      patchUiState({ showReasoning: false })
      turnController.recordMessageDelta({ text: '<think>secret plan</think>partial reply' })

      await turnController.interruptTurn({
        appendMessage: msg => appended.push(msg),
        gw: { request: <T>() => Promise.resolve({} as T) },
        sid: 'sid',
        sys: () => {}
      })

      expect(appended.map(msg => msg.text)).toEqual(['partial reply\n\n*[interrupted]*'])
      expect(appended.every(msg => msg.thinking === undefined)).toBe(true)

      const result = turnController.recordMessageComplete({
        status: 'interrupted',
        text: '<think>secret plan</think>partial reply and more'
      })

      expect(result.interruptedReply?.to).toBe('partial reply and more\n\n*[interrupted]*')
    })

    it('does not carry a parked archive into the turn after a missing final', () => {
      turnController.startMessage()
      patchUiState({ showReasoning: true })
      turnController.recordReasoningDelta('lost reasoning')
      turnController.idle({ keepTurnArchive: true })

      turnController.startMessage()
      turnController.recordMessageDelta({ text: 'kept reply' })
      turnController.flushStreamingSegment()
      patchUiState({ showReasoning: false })
      const result = turnController.recordMessageComplete({ text: 'final reply' })

      expect(result.finalMessages.map(msg => msg.text)).toEqual(['kept reply', 'final reply'])
    })

    it('preserves visible response text untouched', () => {
      turnController.startMessage()
      turnController.recordMessageDelta({ text: '<think>x</think>plain answer' })
      turnController.flushStreamingSegment()

      expect(getTurnState().streamSegments[0]).toMatchObject({ role: 'assistant', text: 'plain answer' })
      expect(getTurnState().streamSegments[0]?.thinking).toBeUndefined()
    })
  })

  describe('display.show_reasoning = true', () => {
    beforeEach(() => {
      patchUiState({ showReasoning: true, streaming: true })
    })

    it('stores streamed <think> content into turn state on flush', () => {
      turnController.startMessage()
      turnController.recordMessageDelta({ text: '<think>secret plan</think>visible reply' })
      turnController.flushStreamingSegment()

      expect(getTurnState().reasoning).toBe('secret plan')
      expect(turnController.reasoningText).toBe('secret plan')
    })

    it('emits thinking as a system trail message when payload.text carries <think> tags', () => {
      turnController.startMessage()
      const result = turnController.recordMessageComplete({ text: '<think>secret plan</think>visible reply' })

      expect(result.finalText).toBe('visible reply')
      expect(result.finalMessages).toHaveLength(2)
      expect(result.finalMessages[0]).toMatchObject({
        kind: 'trail',
        role: 'system',
        thinking: 'secret plan'
      })
      expect(result.finalMessages[0]?.thinkingTokens).toBeGreaterThan(0)
      expect(result.finalMessages[1]).toMatchObject({ role: 'assistant', text: 'visible reply' })
      expect(result.finalMessages[1]?.thinking).toBeUndefined()
    })

    it('preserves payload.reasoning as a system trail message on message.complete', () => {
      turnController.startMessage()

      const result = turnController.recordMessageComplete({
        reasoning: 'thought process',
        text: 'visible reply'
      })

      expect(result.finalMessages).toHaveLength(2)
      expect(result.finalMessages[0]).toMatchObject({
        kind: 'trail',
        role: 'system',
        thinking: 'thought process'
      })
      expect(result.finalMessages[1]).toMatchObject({ role: 'assistant', text: 'visible reply' })
    })

    it('keeps the streamed reasoning trail segment in final messages', () => {
      turnController.startMessage()
      turnController.recordMessageDelta({ text: '<think>earlier visible reasoning</think>partial reply' })
      turnController.flushStreamingSegment()

      const result = turnController.recordMessageComplete({ text: 'final visible reply' })

      expect(result.finalMessages.map(msg => msg.text)).toEqual(['', 'partial reply', 'final visible reply'])
      expect(result.finalMessages[0]).toMatchObject({
        kind: 'trail',
        role: 'system',
        thinking: 'earlier visible reasoning'
      })
    })
  })
})
